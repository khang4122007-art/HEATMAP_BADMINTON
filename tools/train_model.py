import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.footnet import collect_dataset, train_footnet

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Huấn luyện mạng CNN FootNet từ đầu.")
    ap.add_argument("--video", default=str(ROOT / "data" / "match.mp4"))
    ap.add_argument("--data", default=str(ROOT / "data" / "dataset"))
    ap.add_argument("--output", default=str(ROOT / "weights" / "footnet.pth"))
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()

    if not (Path(args.data) / "labels.csv").is_file():
        collect_dataset(args.video, args.data)
    train_footnet(args.data, args.output, epochs=args.epochs)
