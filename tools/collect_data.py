import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.footnet import collect_dataset

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Trích xuất ảnh và nhãn tọa độ bàn chân VĐV từ video.")
    ap.add_argument("--video", default=str(ROOT / "data" / "match.mp4"))
    ap.add_argument("--output", default=str(ROOT / "data" / "dataset"))
    ap.add_argument("--samples", type=int, default=500)
    args = ap.parse_args()
    collect_dataset(args.video, args.output, max_samples=args.samples)
