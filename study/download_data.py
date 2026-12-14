import argparse
import subprocess
from pathlib import Path
from zipfile import ZipFile

PRICES = "https://github.com/chenditc/investment_data/releases/download/2026-12-02/qlib_bin.tar.gz"
MEMBERS = (
    "https://huggingface.co/datasets/joshuaxql/qlib_data/resolve/"
    "ee0fa6b2299cb5e927d2df491888c84f6c9c027a/cn_data.zip?download=true"
)


def download(url, path):
    if not path.exists():
        partial = path.with_suffix(".part")
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", partial, url], check=True)
        partial.replace(path)


def prepare(root):
    archives = root / "archives"
    prices = root / "cn"
    for directory in (archives, prices):
        directory.mkdir(parents=True, exist_ok=True)

    bars = archives / "qlib_bin_2026-12-02.tar.gz"
    members = archives / "tushare-qlib.zip"
    download(PRICES, bars)
    download(MEMBERS, members)
    subprocess.run(["tar", "-xzf", bars, "-C", prices, "--strip-components=1"], check=True)

    with ZipFile(members) as archive:
        lines = archive.read("cn_data/instruments/csi1000.txt").decode().splitlines()
    with (prices / "instruments" / "csi1000_historical.txt").open("w") as output:
        for line in lines:
            symbol, start, end = line.split()
            code, exchange = symbol.split(".")
            output.write(f"{exchange}{code}\t{start}\t{end}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("../market-data"))
    prepare(parser.parse_args().data)
