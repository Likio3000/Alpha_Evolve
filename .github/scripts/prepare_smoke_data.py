"""Supply deterministic OHLC fixtures for the CI smoke test in a fresh checkout."""

import csv
from pathlib import Path
from random import Random


def prepare_sample(directory: Path) -> None:
    if any(directory.glob("*.csv")):
        print("Using existing sample CSVs.")
        return

    print("No sample CSVs found. Using synthetic data for the smoke test.")
    directory.mkdir(parents=True, exist_ok=True)
    rng = Random(42)
    for symbol in range(30):
        path = directory / f"SYNTHETIC_{symbol:02}.csv"
        with path.open("x", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(["time", "open", "high", "low", "close"])
            close = 100.0
            for day in range(756):
                opening = close * rng.uniform(0.995, 1.005)
                close = opening * rng.uniform(0.98, 1.02)
                high = max(opening, close) * 1.005
                low = min(opening, close) * 0.995
                writer.writerow([1577836800 + 86400 * day, opening, high, low, close])


if __name__ == "__main__":
    prepare_sample(Path("data_sp500_small"))
