import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from alphagen.utils.pytorch_utils import normalize_by_day
from run_adaptive_combination import load_alpha_pool
from . import tabular
from .data import DATA, DEVICE, HORIZON, SPLITS, STUDY, TARGET, load_data, rank_ic


def symbolic_predictions(pool, data, days, target):
    expressions, _ = load_alpha_pool(pool)
    if not expressions:
        return torch.zeros_like(target[days.start:days.stop])

    factors = target.new_empty((*target.shape, len(expressions)))
    for column, expr in enumerate(expressions):
        factors[:, :, column] = normalize_by_day(expr.evaluate(data))

    groups = pool.get("groups")
    columns = [g["indices"] for g in groups] if groups else [[i] for i in range(len(expressions))]
    daily = []
    for i, indices in enumerate(columns):
        if groups:
            weights = factors.new_tensor(groups[i]["screen_weights"])
            signal = torch.nan_to_num(factors[:, :, indices], nan=0, posinf=0, neginf=0) @ weights
        else:
            signal = factors[:, :, indices[0]]
        daily.append(rank_ic(signal, target))
    screen_ic = torch.stack(daily, dim=1).double()
    factors.nan_to_num_(nan=0, posinf=0, neginf=0)

    n = len(expressions)
    history = factors.new_empty((0, n + 2), dtype=torch.float64)
    previous_end = 0
    predictions = []
    for day in days:
        end = day - HORIZON - 1
        for start in range(previous_end, end, 40):
            stop = min(start + 40, end)
            y = target[start:stop]
            observed = y.isfinite()
            y = y[observed].unsqueeze(1)
            rows = torch.cat((factors[start:stop][observed], torch.ones_like(y), y), dim=1)
            history = torch.linalg.qr(torch.cat((history, rows.double())), mode="r").R
        previous_end = end

        mean = screen_ic[:end].mean(0)
        ir = (mean / screen_ic[:end].std(0)).abs()
        passing = torch.where((mean.abs() > 0.015) & (ir > 0.15))[0].tolist()
        selected = passing[:10 if groups else 20] or [ir.nan_to_num(nan=-1).argmax().item()]
        indices = [j for i in selected for j in columns[i]]
        design = history[:, indices + [n]]
        weights = torch.linalg.pinv(design, rtol=1e-10) @ history[:, -1]
        prediction = factors[day, :, indices].double() @ weights[:-1] + weights[-1]
        predictions.append(prediction.float())
    return torch.stack(predictions)


def evaluate(pools, models, root, device, splits=SPLITS):
    tables = []
    for split, (market, first, last) in splits.items():
        print(f"Scoring {split} ({market}, {first} to {last})", flush=True)
        start = "2015-03-31" if market == "csi1000" else "2010-01-01"
        roster_end = "2021-12-31" if split == "validation" else "2024-12-31"
        data = load_data(root, market, start, last, device, roster_end)
        dates = data._dates[data.max_backtrack_days:-data.max_future_days]
        days = range(dates.searchsorted(pd.Timestamp(first)), data.n_days)
        target = TARGET.evaluate(data)
        labels = target[days.start:days.stop]
        daily = tabular.evaluate(data, days, labels, models)
        for path in pools:
            pool = json.loads(path.read_text())
            predictions = symbolic_predictions(pool, data, days, target)
            daily[path.stem] = rank_ic(predictions, labels)
        results = []
        for method, scores in daily.items():
            results.append(dict(split=split, method=method, sessions=len(scores),
                                RankIC=scores.mean().item(), RankICIR=(scores.mean() / scores.std()).item()))
        tables.append(pd.DataFrame(results).sort_values("RankIC", ascending=False))
    return pd.concat(tables, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA)
    bundled = [STUDY / "pools" / f"{name}.json" for name in ("PairGFN", "AlphaSAGE", "AlphaGen")]
    parser.add_argument("--pools", type=Path, nargs="+", default=bundled, metavar="JSON")
    parser.add_argument("--models", type=Path, default=STUDY / "models")
    parser.add_argument("--output", type=Path, default=Path("out/scores.csv"))
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--full-test", action="store_true", help="Test CSI1000 on all of 2022–2024.")
    args = parser.parse_args()
    splits = SPLITS.copy()
    if args.full_test:
        splits["test"] = ("csi1000", "2022-01-04", "2024-12-31")
    table = evaluate(args.pools, args.models, args.data, args.device, splits)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"Saved scores to {args.output}")
