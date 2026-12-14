from pathlib import Path

import torch

from alphagen.data.expression import Feature, Ref
from alphagen.utils.correlation import batch_pearsonr
from alphagen_qlib.stock_data import FeatureType, StockData

STUDY = Path(__file__).resolve().parent
DATA = Path("../market-data")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HORIZON = 20
CLOSE = Feature(FeatureType.CLOSE)
TARGET = Ref(CLOSE, -HORIZON) / CLOSE - 1
TRAIN = ("csi1000", "2015-03-31", "2016-12-02")
SPLITS = {
    "validation": ("csi1000", "2021-01-04", "2021-12-03"),
    "test": ("csi1000", "2023-01-03", "2023-12-29"),
    "transfer": ("csi500", "2023-01-03", "2023-12-29"),
}


def load_data(root, market, first, last, device, roster_end=None):
    instrument = "csi1000_historical" if market == "csi1000" else market
    data = StockData(instrument, first, roster_end or last, device=torch.device(device),
                     qlib_path=str((root / "cn").resolve()))
    data.df_bak = None
    if roster_end:
        stop = data._dates.searchsorted(last, side="right") + data.max_future_days
        data._dates = data._dates[:stop]
        data.data = data.data[:stop]
    return data


def rank_ic(predictions, target):
    missing = predictions.isnan() | target.isnan()

    def ranks(x):
        x = x.masked_fill(missing, torch.inf)
        ordered = x.sort(dim=1).values
        first = torch.searchsorted(ordered, x)
        last = torch.searchsorted(ordered, x, right=True) - 1
        return ((first + last) / 2).masked_fill(missing, torch.nan)

    return batch_pearsonr(ranks(predictions), ranks(target))
