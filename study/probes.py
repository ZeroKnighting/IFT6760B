import random
from copy import copy
from functools import lru_cache

import numpy as np
import torch
from scipy.spatial.distance import jensenshannon
from torch import nn
from torch_geometric.data import Data

from alpha_gfn.config import DELTA_TIMES, FEATURES, HIDDEN_DIM, MAX_EXPR_LENGTH
from alpha_gfn.modules import PositionalEncoding, SequenceEncoder
from alphagen.data.expression import (
    Add, BinaryOperator, DeltaTime, Feature, Mul, OutOfDataRangeError, TsMean,
)
from alphagen.data.tokens import OperatorToken
from alphagen.data.tree import ExpressionBuilder
from alphagen.rl.env.wrapper import action2token
from alphagen_qlib.stock_data import FeatureType
from .pairing import exposure


class Probes:
    def __init__(self, data):
        self.days = []
        self.cache = {}
        for i in range(1, 5):
            day = i * data.n_days // 5
            view = copy(data)
            view.data = data.data[day:day + data.max_backtrack_days + 1]
            view.max_future_days = 0
            close = view.data[-1, FeatureType.CLOSE]
            valid = close.isfinite().nonzero().flatten().tolist()
            self.days.append((view, random.sample(valid, 8)))
        self.panel = sorted(random.sample(range(32), 8))

    def measure(self, expr, panel):
        values = np.full(32, np.nan, dtype=np.float32)
        for day, (view, stocks) in enumerate(self.days):
            slots = [i for i in panel if i // 8 == day]
            if not slots:
                continue
            if isinstance(expr, DeltaTime):
                values[slots] = expr._delta_time
                continue
            try:
                row = expr.evaluate(view)[0]
                values[slots] = row[[stocks[i % 8] for i in slots]].cpu().numpy()
            except OutOfDataRangeError:
                continue
        finite = np.isfinite(values)
        x = np.where(finite, values, 0)
        return np.stack([np.tanh(x), np.sign(x), np.tanh(np.log1p(abs(x)) / 4), finite], axis=1)

    def features(self, expr):
        key = (type(expr), str(expr))
        if key not in self.cache:
            self.cache[key] = self.measure(expr, self.panel).flatten()
        return self.cache[key]

    @torch.no_grad()
    def refresh(self, env, attempts):
        members = env.members()
        for first in reversed(env.recent_first):
            if str(first) not in members and exposure(first, env.pool.data) is not None:
                break
        else:
            return

        similarity, weights = self.compare(env, first)
        proposed = []
        for _ in range(8):
            gain = weights @ (1 - similarity)
            gain[proposed] = -np.inf
            best = int(gain.argmax())
            proposed.append(best)
            weights *= similarity[:, best]

        similarity, weights = self.compare(env, first)
        old = weights @ similarity[:, self.panel].prod(axis=1)
        new = weights @ similarity[:, proposed].prod(axis=1)
        accepted = new < old - 1e-15
        if accepted:
            self.panel = sorted(proposed)
            self.cache.clear()
        print(f"After {attempts} attempts, {'updated' if accepted else 'kept'} probes {self.panel}", flush=True)

    def compare(self, env, first):
        def average():
            return TsMean(Feature(random.choice(FEATURES)), random.choice(DELTA_TIMES[:3]))

        def root():
            return (average() - average()) * random.choice([-2., -1., -0.5, 0.5, 1., 2.])

        features, rewards = [], []
        for _ in range(16):
            builder = ExpressionBuilder()
            builder.stack = [root(), root()]
            features.append([self.measure(expr, range(32)) for expr in builder.stack])
            row = []
            for token in env.action_list[1:-1]:
                if not builder.validate(token):
                    continue
                if isinstance(token, OperatorToken) and issubclass(token.operator, BinaryOperator):
                    second = token.operator(*builder.stack)
                    row.append(env.pair_reward(first, second, admit=False))
                else:
                    row.append(env.floor)
            rewards.append(row)

        i, j = np.triu_indices(len(features), 1)
        x = np.asarray(features)
        distance = ((x[i] - x[j]) ** 2).mean(axis=(1, 3))
        rewards = np.asarray(rewards)
        mass = rewards.sum(axis=1)
        p = rewards / mass[:, None]
        divergence = jensenshannon(p[i], p[j], axis=1) ** 2
        weight = mass[i] * mass[j]
        return np.exp(-4 * distance), divergence * weight / weight.sum()


@lru_cache(maxsize=100000)
def prefix_graph(ids):
    builder = ExpressionBuilder()
    roots, edges, relations = [], [], []
    for node, token_id in enumerate(ids[1:], 1):
        token = action2token(token_id - 1)
        builder.add_token(token)
        if isinstance(token, OperatorToken):
            op = token.operator
            n = op.n_args()
            edges.extend((child, node) for child in roots[-n:])
            del roots[-n:]
            if n == 1:
                relations.append(0)
            elif op in (Add, Mul):
                relations.extend([1, 1])
            elif issubclass(op, BinaryOperator):
                relations.extend([2, 3])
            else:
                relations.extend([4, 5] if n == 2 else [2, 3, 5])
        roots.append(node)
    return edges, relations, list(zip(roots, builder.stack))


class ProbeEncoder(SequenceEncoder):
    def __init__(self, n_tokens, probes):
        super().__init__(n_tokens, "gnn")
        self.probes = probes
        self.projection = nn.Linear(32 * 4, HIDDEN_DIM, bias=False)
        self.register_buffer("positions", PositionalEncoding(HIDDEN_DIM, MAX_EXPR_LENGTH + 1)._pe[1:])

    def forward(self, tokens):
        nodes, batch, edges, relations = [], [], [], []
        roots, positions, values = [], [], []
        for i, row in enumerate(tokens.tolist()):
            ids = tuple(t for t in row if t >= 0)
            links, labels, stack = prefix_graph(ids)
            offset = len(nodes)
            nodes.extend(ids)
            batch.extend([i] * len(ids))
            edges.extend((offset + a, offset + b) for a, b in links)
            relations.extend(labels)
            for position, (node, expr) in enumerate(stack):
                roots.append(offset + node)
                positions.append(position)
                values.append(self.probes.features(expr))

        def index(items):
            return torch.tensor(items, device=tokens.device, dtype=torch.long)

        x = self.token_embedding(index(nodes))
        if roots:
            measurements = torch.as_tensor(np.stack(values), device=tokens.device)
            extra = self.positions[index(positions)] + self.projection(measurements)
            x = x.index_add(0, index(roots), extra)
        graph = Data(x=x, edge_index=index(edges).reshape(-1, 2).T,
                     edge_type=index(relations), batch=index(batch))
        return self.encoder(graph)
