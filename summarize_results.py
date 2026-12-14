from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize three-seed results.")
    parser.add_argument("--output-dir", default="outputs/pencil_deq")
    args = parser.parse_args()

    values = []
    for seed in (0, 1, 2):
        path = Path(args.output_dir) / f"seed_{seed}" / "test_metrics.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing metrics file: {path}")
        data = json.loads(path.read_text())
        values.append(float(data["relative_l2"]))

    values = np.array(values, dtype=float)
    mean = float(np.mean(values))
    sample_sd = float(np.std(values, ddof=1))

    print("seed values:", values.tolist())
    print(f"mean +/- sample SD: {mean:.6f} +/- {sample_sd:.6f}")


if __name__ == "__main__":
    main()
