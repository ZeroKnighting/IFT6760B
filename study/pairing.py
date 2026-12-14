from collections import deque

import torch
from torch import nn

from alpha_gfn.config import MAX_EXPR_LENGTH
from alpha_gfn.env.core import GFNEnvCore
from alphagen.data.tree import ExpressionBuilder, OutOfDataRangeError
from alphagen.utils.pytorch_utils import normalize_by_day
from .data import HORIZON


def expression(tokens, env):
    builder = ExpressionBuilder()
    for token in tokens[1:]:
        if token >= 0:
            builder.add_token(env.id_to_token_map[token])
    return builder.get_tree() if builder.is_valid() else None


def exposure(expr, data):
    if expr is None:
        return None
    try:
        raw = expr.evaluate(data)
    except OutOfDataRangeError:
        return None
    finite = raw.isfinite()
    varies = raw.masked_fill(~finite, -torch.inf).amax(1) > raw.masked_fill(~finite, torch.inf).amin(1)
    values = normalize_by_day(raw).nan_to_num(nan=0, posinf=0, neginf=0)
    values[~varies] = 0
    return values if values.any() else None


class PairEncoder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, states):
        first, second = states.split(MAX_EXPR_LENGTH, dim=-1)
        context = self.encoder(first)
        active = second[:, 0] >= 0
        if active.any():
            result = context.clone()
            result[active] = self.encoder(second[active]) + 0.5 * context[active]
            return result
        return context


class RidgeBlock:
    def __init__(self, target, days):
        self.days = days
        self.observed = target[days].isfinite()
        self.y = normalize_by_day(target[days])[self.observed]
        self.set_pool([])

    def columns(self, factors):
        return torch.stack([x[self.days][self.observed] for x in factors], dim=1)

    def set_pool(self, factors):
        self.x = self.columns(factors) if factors else self.y.new_empty((len(self.y), 0))
        self.gram = (self.x.T @ self.x / len(self.y)).double()
        self.cross = (self.x.T @ self.y / len(self.y)).double()

    def with_pair(self, values):
        pair = self.columns(values)
        links = (self.x.T @ pair / len(self.y)).double()
        gram = (pair.T @ pair / len(self.y)).double()
        top = torch.cat((self.gram, links), dim=1)
        bottom = torch.cat((links.T, gram), dim=1)
        cross = (pair.T @ self.y / len(self.y)).double()
        return torch.cat((top, bottom)), torch.cat((self.cross, cross))


def ridge(indices, fit, score):
    gram, cross = fit
    early = gram[indices[..., :, None], indices[..., None, :]]
    eye = torch.eye(early.shape[-1], device=gram.device, dtype=gram.dtype)
    weights = torch.linalg.solve(early + 1e-4 * eye, cross[indices].unsqueeze(-1)).squeeze(-1)
    gram, cross = score
    late = gram[indices[..., :, None], indices[..., None, :]]
    utility = 2 * (weights * cross[indices]).sum(-1) - torch.einsum("...i,...ij,...j->...", weights, late, weights)
    return utility, weights


class MiningEnv(GFNEnvCore):
    def log_reward(self, states):
        return torch.zeros(states.batch_shape, device=self.device)

    @torch.no_grad()
    def sample(self, sampler, count):
        trace = sampler.sample_trajectories(self, n_trajectories=count, save_logprobs=False)
        trace.log_rewards.copy_(self.reward(trace.last_states).log())
        return trace


class PairEnv(MiningEnv):
    floor = 1e-10

    def __init__(self, pool, encoder, target):
        super().__init__(pool, encoder, device=pool.device, mask_dropout_prob=1.0, pair=True)
        cutoff = 2 * len(target) // 3
        self.fit = RidgeBlock(target, slice(0, cutoff - HORIZON))
        self.score = RidgeBlock(target, slice(cutoff, None))
        self.groups = []
        self.weights = []
        self.history = []
        self.recent_first = deque(maxlen=128)

    def to_dict(self):
        return {
            "exprs": [name for names, _, _ in self.groups for name in names],
            "weights": self.weights,
            "groups": [dict(indices=[2 * i, 2 * i + 1], screen_weights=weights)
                       for i, (_, _, weights) in enumerate(self.groups)],
        }

    def members(self):
        return {name for pair, _, _ in self.groups for name in pair}

    def pair_reward(self, first, second, *, admit):
        names = [str(expr) if expr is not None else None for expr in (first, second)]
        if admit:
            row = dict(attempt=2 * (len(self.history) + 1), f=names[0], g=names[1],
                       delta_f=None, delta_g=None, joint=None, interaction=None, admitted=False)
            self.history.append(row)
        if None in names or names[0] == names[1] or self.members().intersection(names):
            return self.floor
        values = [exposure(expr, self.pool.data) for expr in (first, second)]
        if any(value is None for value in values):
            return self.floor

        fit, score = self.fit.with_pair(values), self.score.with_pair(values)
        n = 2 * len(self.groups)
        columns = torch.arange(n + 2, device=self.device)
        base, _ = ridge(columns[:n], fit, score)
        first_only, _ = ridge(columns[:-1], fit, score)
        second_only, _ = ridge(torch.cat((columns[:n], columns[-1:])), fit, score)
        both, weights = ridge(columns, fit, score)
        gain = (both - base).item()
        interaction = (both - first_only - second_only + base).item()
        if admit:
            row.update(delta_f=(first_only - base).item(), delta_g=(second_only - base).item(),
                       joint=gain, interaction=interaction)

        if admit and gain > 0:
            remove = None
            if n == self.pool.capacity:
                choices = torch.stack([torch.cat((columns[:i], columns[i + 2:])) for i in range(0, n, 2)])
                utilities, alternatives = ridge(choices, fit, score)
                remove = utilities.argmax().item()
                both, weights = utilities[remove], alternatives[remove]
            if both > base:
                row["admitted"] = True
                if remove is not None:
                    self.groups.pop(remove)
                _, screening = ridge(columns[-2:], fit, score)
                self.groups.append((names, values, screening.tolist()))
                self.weights = weights.tolist()
                retained = [v for _, pair, _ in self.groups for v in pair]
                self.fit.set_pool(retained)
                self.score.set_pool(retained)
        return self.floor + max(gain, 0) * max(interaction, 0)

    @torch.no_grad()
    def reward(self, final_states):
        rewards = []
        for row in final_states.tensor.tolist():
            first = expression(row[:MAX_EXPR_LENGTH], self)
            second = expression(row[MAX_EXPR_LENGTH:], self)
            if first is not None:
                self.recent_first.append(first)
            rewards.append(self.pair_reward(first, second, admit=True))
        return torch.tensor(rewards, device=self.device)
