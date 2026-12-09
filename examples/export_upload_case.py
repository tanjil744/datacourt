"""Generate three example upload files using this installation's sklearn version."""

import argparse
import csv
from pathlib import Path

import numpy as np
import skops.io as sio
from sklearn.tree import DecisionTreeClassifier

from datacourt.cases import make_case


def main():
    parser = argparse.ArgumentParser(description="Export a synthetic model and train/test CSVs for the GUI")
    parser.add_argument("--output", type=Path, default=Path("data/upload-example"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    case = make_case("combined")
    estimator = DecisionTreeClassifier(random_state=42).fit(case.x_train, case.y_train)
    sio.dump(estimator, args.output / "my_model.skops")
    for split in ("train", "test"):
        with (args.output / f"{split}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([*case.features, "target"])
            writer.writerows(np.column_stack((getattr(case, f"x_{split}"), getattr(case, f"y_{split}"))))
    print(f"Example files saved to {args.output.resolve()}")
    print("Target column: target\nUnavailable feature: post_outcome_result")


if __name__ == "__main__":
    main()
