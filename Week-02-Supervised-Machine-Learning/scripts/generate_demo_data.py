from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.demo_data import save_demo_dataset

if __name__ == "__main__":
    path = save_demo_dataset(ROOT / "data" / "sample" / "bank_marketing_synthetic_demo.csv")
    print("Synthetic demo dataset created:", path)
