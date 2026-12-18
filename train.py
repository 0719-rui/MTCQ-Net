import argparse
from pathlib import Path

import yaml
from mtcq.training import build_model, train

SIZE = "s"  # n, s, l
BACKBONE = "r18"  # r18 (ResNet-18-VD) or hg (HGNetv2-L)

DATA = "data.yaml"  # Dataset YAML


def main():
    parser = argparse.ArgumentParser(description="Train one of the six MTCQ-Net configurations.")
    parser.add_argument("--size", default=SIZE, help="n, s or l")
    parser.add_argument("--backbone", default=BACKBONE, help="r18 or hg")
    parser.add_argument("--data", type=Path, help="Local dataset YAML")
    parser.add_argument("--profile", choices=["auto", "pvmd", "pvel", "solar"], default="auto")
    parser.add_argument("--weights", type=Path, help="Optional matching portable state file")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="", help="One device, e.g. 0 or cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", default="runs")
    parser.add_argument("--dry-run", action="store_true", help="Build the graph on CPU without training")
    args = parser.parse_args()

    if args.dry_run:
        path = args.data or Path(DATA)
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig")) if args.data or path.is_file() else {}
        build_model(data, size=args.size, backbone=args.backbone, profile=args.profile, weights=args.weights)
        return

    train(
        data=args.data or DATA,
        size=args.size,
        backbone=args.backbone,
        profile=args.profile,
        weights=args.weights,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        project=args.project,
    )


if __name__ == "__main__":
    main()
