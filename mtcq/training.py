import json
from pathlib import Path

import torch
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.utils import LOGGER

from .model import VOCABULARIES, MTCQNet, variant_name


def build_model(data, *, size, backbone, profile="auto", weights=None):
    if data.get("channels", 3) != 3:
        raise ValueError("MTCQ-Net expects three-channel input")
    names = data.get("names")
    if isinstance(names, dict):
        names = {int(k): v for k, v in names.items()}
        if set(names) != set(range(len(names))):
            raise ValueError("Dataset class IDs must start at zero and be consecutive")
    if names is None and "nc" in data:
        names = [str(i) for i in range(data["nc"])]
    net = MTCQNet(size=size, backbone=backbone, profile=profile, names=names, nc=data.get("nc"))
    if weights:
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        if checkpoint["config"] != net.config or checkpoint["names"] != net.names:
            raise ValueError("Weights must match size, backbone, rank profile and ordered class names")
        net.load_state_dict(checkpoint["state_dict"], strict=True)
    if tuple(net.names.values()) not in VOCABULARIES.values():
        LOGGER.info(f"Custom labels: using {net.config['profile']} ranks and treating all classes as defects.")
    LOGGER.info(
        f"{net.variant} | profile={net.config['profile']} | classes={net.nc} | "
        f"parameters={sum(p.numel() for p in net.parameters()):,}"
    )
    return net


def _save_best(trainer):
    if trainer.fitness == trainer.best_fitness:
        trainer.ema.ema.save_weights(trainer.wdir / "best_state.pt")


def make_trainer(
    data,
    *,
    size="s",
    backbone="r18",
    profile="auto",
    weights=None,
    epochs=150,
    batch=4,
    imgsz=640,
    device="",
    workers=4,
    project="runs",
):
    variant = variant_name(size, backbone)
    if not Path(data).is_file():
        raise FileNotFoundError(f"Specify an existing local detection YAML with --data. Received {data}")
    if "," in str(device) or isinstance(device, (tuple, list)):
        raise ValueError("Choose a single device, e.g. 0 or cpu")
    if imgsz < 128 or imgsz % 32:
        raise ValueError("Use imgsz >= 128 and a multiple of 32")
    if batch < 1 or epochs < 1:
        raise ValueError("batch and epochs must be positive")
    trainer = RTDETRTrainer(
        overrides={
            "task": "detect",
            "model": variant,
            "data": str(Path(data).resolve()),
            "project": str(Path(project).resolve()),
            "name": variant,
            "epochs": epochs,
            "batch": batch,
            "imgsz": imgsz,
            "device": device,
            "workers": workers,
            "pretrained": False,
            "amp": False,
            "compile": False,
            "optimizer": "AdamW",
            "lr0": 0.0001,
            "lrf": 0.01,
            "weight_decay": 0.0001,
            "cos_lr": True,
            "warmup_epochs": 3,
            "warmup_bias_lr": 0.0,
            "nbs": 32,
            "patience": 15,
            "mosaic": 0.0,
            "mixup": 0.0,
            "close_mosaic": 0,
            "conf": 0.001,
            "iou": 0.7,
            "max_det": 300,
            "plots": False,
        }
    )
    trainer.model = build_model(trainer.data, size=size, backbone=backbone, profile=profile, weights=weights)
    trainer.add_callback("on_model_save", _save_best)
    config = {
        **trainer.model.config,
        "names": trainer.model.names,
        "initialization": str(weights) if weights else "scratch",
    }
    (trainer.save_dir / "mtcq.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    return trainer


def train(data, *, size="s", backbone="r18", **kwargs):
    """Train one detector and return its run directory."""
    trainer = make_trainer(data, size=size, backbone=backbone, **kwargs)
    trainer.train()
    return trainer.save_dir
