from __future__ import annotations
import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_loader import download_bank_marketing
from src.demo_data import save_demo_dataset
from src.experiment import run_all


def main():
    parser = argparse.ArgumentParser(description="Train and compare Week 2 supervised-learning models.")
    parser.add_argument("--classification-data-path", type=Path, default=None)
    parser.add_argument("--demo", action="store_true", help="Use synthetic offline data; not real bank records.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "full_dataset")
    args = parser.parse_args()
    if args.classification_data_path:
        csv_path = args.classification_data_path
    elif args.demo:
        csv_path = ROOT / "data" / "sample" / "bank_marketing_synthetic_demo.csv"
        if not csv_path.exists():
            save_demo_dataset(csv_path)
    else:
        csv_path = download_bank_marketing(ROOT / "data" / "raw")
    classification, regression, summary = run_all(csv_path, args.output_dir)
    print("CLASSIFICATION COMPARISON")
    print(classification.to_string(index=False))
    print("\nREGRESSION COMPARISON")
    print(regression.to_string(index=False))
    print("\nSummary:", summary)


if __name__ == "__main__":
    main()
