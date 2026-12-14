import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gfn.modules import DiscretePolicyEstimator
from gfn.samplers import Sampler
from gfn.utils.modules import NeuralNet
from torch import nn

from alpha_gfn.alpha_pool import AlphaPoolGFN
from alpha_gfn.config import CONSTANTS, DELTA_TIMES, FEATURES, HIDDEN_DIM, LEARNING_RATE, OPERATORS
from alpha_gfn.gflownet import EntropyTBGFlowNet
from alpha_gfn.modules import SequenceEncoder
from alphagen.models.alpha_pool import AlphaPool
from alphagen.utils.correlation import batch_pearsonr
from .data import DATA, DEVICE, TARGET, TRAIN, load_data
from .pairing import MiningEnv, PairEncoder, PairEnv, expression, exposure
from .probes import ProbeEncoder, Probes

PAIRED = ("PairGFN", "PairGFN+Probe")


class SingleEnv(MiningEnv):
    floor = math.exp(-10)

    def __init__(self, pool, encoder, quality_gated=False):
        super().__init__(pool, encoder, device=pool.device, mask_dropout_prob=1.0)
        self.quality_gated = quality_gated
        self.usable = 0
        self.distinct = set()

    @torch.no_grad()
    def reward(self, final_states):
        pool = self.pool
        rewards = []
        for state in final_states.tensor:
            expr = expression(state.tolist(), self)
            value = exposure(expr, pool.data)
            reward = self.floor
            if value is not None:
                self.usable += 1
                self.distinct.add(str(expr))
                embedding = self.encoder(state.unsqueeze(0)).squeeze(0)
                quality = abs(batch_pearsonr(value, pool.target).mean().item())
                mutual = [abs(batch_pearsonr(value, v).mean().item()) for v in pool.values[:pool.size]]
                similarity = max(mutual, default=0.0)
                novelty = 1 - similarity
                if similarity > 0.99 or any(str(expr) == str(f) for f in pool.exprs[:pool.size]):
                    quality = novelty = 0.0
                elif similarity <= pool.ic_mut_threshold:
                    if pool.size < pool.capacity or quality > min(pool.single_ics[:pool.size]):
                        pool._add_factor(expr, value, quality, mutual, embedding)
                        pool._pop()
                structure = pool.compute_ssl_reward(expr, embedding)
                auxiliary = self.nov_weight * novelty + self.ssl_weight * structure
                if self.quality_gated:
                    reward = self.floor + quality * (1 + auxiliary)
                else:
                    reward = max(self.floor, quality + auxiliary)
            rewards.append(reward)
        return torch.tensor(rewards, dtype=torch.float32, device=pool.device)


def policy(env, encoder):
    def estimator(n, backward=False):
        head = NeuralNet(input_dim=HIDDEN_DIM, output_dim=n, n_hidden_layers=0)
        return DiscretePolicyEstimator(nn.Sequential(encoder, head), env.n_actions, env.preprocessor,
                                       is_backward=backward)

    return EntropyTBGFlowNet(pf=estimator(env.n_actions), pb=estimator(env.n_actions - 1, True),
                             entropy_coef=0.01).to(env.device)


def mine_gfn(data, method, attempts):
    pool = AlphaPoolGFN(50, data, TARGET)
    n_tokens = len(FEATURES) + len(OPERATORS) + len(DELTA_TIMES) + len(CONSTANTS)
    probes = Probes(data) if method == "PairGFN+Probe" else None
    encoder = ProbeEncoder(n_tokens, probes) if probes else SequenceEncoder(n_tokens, "gnn")
    paired = method in PAIRED
    frozen = method == "frozen"
    if paired:
        encoder = PairEncoder(encoder)
        env = PairEnv(pool, encoder, TARGET.evaluate(data))
    else:
        env = SingleEnv(pool, encoder, quality_gated=method == "quality-gated")
    model = policy(env, encoder)
    sampler = Sampler(estimator=model.pf)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    batch = None
    stride = 2 if paired else 1
    completed = 0
    while completed < attempts:
        count = 1
        if probes:
            count = min(64 - completed % 64, 100 - completed % 100, attempts - completed) // stride
        elif frozen:
            count = min(64, attempts - completed)
        if method in ("AlphaSAGE", "quality-gated"):
            decay = 1 - completed / attempts
            env.ssl_weight, env.nov_weight = decay, 0.3 * decay

        trace = env.sample(sampler, count)
        completed += stride * count
        if completed % 1000 == 0:
            print(f"{method}: {completed} formula attempts", flush=True)
        if frozen:
            continue
        if batch is None:
            batch = trace
        else:
            batch.extend(trace)
        if completed % 64 == 0:
            valid = ~batch.actions.is_dummy
            states = batch.states[:-1][valid]
            logits = model.pf(states).masked_fill(~states.forward_masks, -torch.inf)
            batch.estimator_outputs = logits.new_zeros((*valid.shape, env.n_actions))
            batch.estimator_outputs[valid] = logits
            optimizer.zero_grad()
            (model.loss(env, batch) * len(batch)).backward()
            optimizer.step()
            batch = None
        if probes and completed % 2000 == 0 and completed < attempts:
            probes.refresh(env, completed)
    if paired:
        return dict(env.to_dict(), pair_history=env.history)
    return dict(exprs=[str(e) for e in pool.exprs[:pool.size]], weights=pool.weights[:pool.size].tolist(),
                usable=env.usable, distinct=len(env.distinct))


def mine_alphagen(data, attempts, seed=None):
    from alphagen.config import MAX_EXPR_LENGTH
    from alphagen.rl.env.wrapper import AlphaEnv
    from alphagen.rl.policy import LSTMSharedNet
    from sb3_contrib import MaskablePPO

    pool = AlphaPool(50, data, TARGET)
    env = AlphaEnv(pool=pool, device=data.device)
    extractor = dict(n_layers=2, d_model=128, dropout=0.1, device=data.device)
    policy_kwargs = dict(features_extractor_class=LSTMSharedNet, features_extractor_kwargs=extractor)
    model = MaskablePPO("MlpPolicy", env, policy_kwargs=policy_kwargs, gamma=1.0, ent_coef=0.01,
                        batch_size=128, seed=seed, device=data.device)
    completed = 0

    def count_formulas(step, _):
        nonlocal completed
        completed += int(step["dones"][0])
        return completed < attempts

    model.learn(total_timesteps=attempts * (MAX_EXPR_LENGTH + 1), callback=count_formulas)
    return dict(exprs=[str(e) for e in pool.exprs[:pool.size]], weights=pool.weights[:pool.size].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["AlphaSAGE", *PAIRED, "quality-gated", "frozen", "AlphaGen"])
    parser.add_argument("--attempts", type=int, default=10000, help="Number of formulas (two per pair).")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=Path("out/pools"))
    parser.add_argument("--device", default=DEVICE)
    args = parser.parse_args()
    if args.attempts < 1 or (args.method in PAIRED and args.attempts % 2):
        parser.error("Choose a positive formula budget and an even budget for paired methods.")
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    data = load_data(args.data, *TRAIN, args.device, roster_end="2016-12-31")
    if args.method == "AlphaGen":
        pool = mine_alphagen(data, args.attempts, args.seed)
    else:
        pool = mine_gfn(data, args.method, args.attempts)
    args.output.mkdir(parents=True, exist_ok=True)
    dest = args.output / f"{args.method}.json"
    if "pair_history" in pool:
        pd.DataFrame(pool.pop("pair_history")).to_csv(dest.with_suffix(".csv"), index=False)
    elif "usable" in pool:
        row = dict(method=args.method, seed=args.seed, attempts=args.attempts,
                   usable=pool.pop("usable"), distinct=pool.pop("distinct"))
        pd.DataFrame([row]).to_csv(dest.with_suffix(".csv"), index=False)
    dest.write_text(json.dumps(pool, indent=2) + "\n")
    print(f"Saved {len(pool['exprs'])} formulas to {dest}")
