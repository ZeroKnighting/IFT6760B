# Symbolic feature engineering and ensembling for financial tabular data with GFlowNets

## Run the bundled models

We used Python 3.11.13, to set up:
```bash
uv sync
uv run python -m study.download_data
uv run python -m study.evaluate
```

The data goes to `../market-data/`. The evaluator writes to `out/scores.csv`.

## Baselines

```bash
uv run python -m study.train AlphaGen --seed 0 --output out/baselines
uv run python -m study.train quality-gated --seed 0 --output out/baselines
uv run python -m study.tabular --seed 0
```

## [AlphaSAGE](https://github.com/BerkinChen/AlphaSAGE), PairGFN and PairGFN+Probe

We used seeds **0, 1, 2, 3, and 4**.
```bash
seed=0
run="out/seed-$seed"
for method in AlphaSAGE PairGFN PairGFN+Probe frozen; do
    uv run python -m study.train "$method" --seed "$seed" --output "$run"
done
uv run python -m study.evaluate --full-test --models out/models \
    --pools "$run"/*.json out/baselines/*.json study/pools/hand-built.json \
    --output "$run/scores.csv"
```