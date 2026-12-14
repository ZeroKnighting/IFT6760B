import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from torch import nn

from alphagen_qlib.stock_data import FeatureType
from .data import DATA, DEVICE, SPLITS, TARGET, TRAIN, load_data, rank_ic

FEATURES = ["ret1", "ret5", "ret10", "ret20", "ret60", "vol5", "vol20", "range", "relative_volume"]


def features(data, days):
    start = data.max_backtrack_days + days.start
    end = data.max_backtrack_days + days.stop
    bars = data.data[start - 60:end].cpu().numpy()
    close = pd.DataFrame(bars[:, FeatureType.CLOSE])
    volume = pd.DataFrame(bars[:, FeatureType.VOLUME])
    returns = [close / close.shift(lag) - 1 for lag in (1, 5, 10, 20, 60)]
    volatility = [returns[0].rolling(lag).std() for lag in (5, 20)]
    price_range = (bars[:, FeatureType.HIGH] - bars[:, FeatureType.LOW]) / close
    relative_volume = volume / volume.rolling(20).mean()
    present = np.isfinite(close.to_numpy()[60:])
    columns = [frame.to_numpy()[60:][present] for frame in (*returns, *volatility, price_range, relative_volume)]
    x = np.column_stack(columns).astype(np.float32)
    x[~np.isfinite(x)] = np.nan
    return x, present


def standardize(x, medians, mean, scale):
    return (np.where(np.isfinite(x), x, medians) - mean) / scale


def network():
    return nn.Sequential(
        nn.Linear(len(FEATURES), 64), nn.ReLU(),
        nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1),
    )


def scores(values, present, target):
    panel = np.full(present.shape, np.nan, dtype=np.float32)
    panel[present] = values
    return rank_ic(torch.from_numpy(panel).to(target.device), target)


@torch.no_grad()
def evaluate(data, days, target, models):
    x, present = features(data, days)
    predictions = {"Momentum": x[:, 3], "Mean reversion": -x[:, 1]}
    with np.load(models / "preprocess.npz") as prep:
        x = standardize(x, prep["medians"], prep["mean"], prep["scale"])
    mlp = network().to(target.device)
    mlp.load_state_dict(torch.load(models / "mlp.pt", map_location=target.device, weights_only=True))
    predictions["MLP"] = mlp(torch.from_numpy(x).to(target.device)).flatten().cpu().numpy()
    tree = xgb.Booster(model_file=models / "xgboost.ubj")
    predictions["XGBoost"] = tree.inplace_predict(x)
    tree = lgb.Booster(model_file=str(models / "lightgbm.txt"))
    predictions["LightGBM"] = tree.predict(x)
    return {name: scores(values, present, target) for name, values in predictions.items()}


def training_panel(root, window, device):
    data = load_data(root, *window, device)
    x, present = features(data, range(data.n_days))
    return x, present, TARGET.evaluate(data)


def fit(root, output, device, seed=None):
    output.mkdir(parents=True, exist_ok=True)
    if seed is not None:
        torch.manual_seed(seed)
    x, present, target = training_panel(root, TRAIN, device)
    y = target.cpu().numpy()[present]
    x, y = x[np.isfinite(y)], y[np.isfinite(y)]
    medians = np.nanmedian(x, axis=0)
    filled = np.where(np.isfinite(x), x, medians)
    mean = filled.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = filled.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale == 0] = 1
    np.savez(output / "preprocess.npz", features=FEATURES, medians=medians, mean=mean, scale=scale)
    x = standardize(x, medians, mean, scale)
    valid, present, target = training_panel(root, SPLITS["validation"], device)
    valid = standardize(valid, medians, mean, scale)

    def validation(predictions):
        return scores(predictions, present, target).mean().item()

    mlp = network().to(device)
    optimizer = torch.optim.Adam(mlp.parameters(), lr=0.001)
    train_x, train_y, valid_x = [torch.from_numpy(a).to(device) for a in (x, y, valid)]
    best = -float("inf")
    for epoch in range(1, 31):
        for idx in torch.randperm(len(x), device=device).split(2048):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(mlp(train_x[idx]).flatten(), train_y[idx])
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            score = validation(mlp(valid_x).flatten().cpu().numpy())
        if score > best:
            best = score
            torch.save(mlp.state_dict(), output / "mlp.pt")
    print(f"MLP validation RankIC {best:.5f}")

    stages = (50, 100, 200, 300)
    tree = xgb.train(dict(max_depth=4, eta=0.05, tree_method="hist", seed=seed),
                     xgb.DMatrix(x, label=y, feature_names=FEATURES), num_boost_round=300)
    rounds = max(stages, key=lambda n: validation(tree.inplace_predict(valid, iteration_range=(0, n))))
    tree[:rounds].save_model(output / "xgboost.ubj")
    tree = lgb.train(dict(num_leaves=15, max_depth=4, learning_rate=0.05, seed=seed, verbosity=-1),
                     lgb.Dataset(x, label=y, feature_name=FEATURES), num_boost_round=300)
    rounds = max(stages, key=lambda n: validation(tree.predict(valid, num_iteration=n)))
    tree.save_model(str(output / "lightgbm.txt"), num_iteration=rounds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit the MLP, XGBoost and LightGBM benchmarks on CSI1000.")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=Path("out/models"))
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    fit(args.data, args.output, args.device, args.seed)
