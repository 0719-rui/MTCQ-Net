import json
from pathlib import Path

import torch
from ultralytics.nn.tasks import RTDETRDetectionModel, yaml_model_load
from ultralytics.utils.torch_utils import initialize_weights

from .backbones import apply_ranks, install_r18, route
from .head import MTCQHead
from .loss import GaussianDetectionLoss
from .neck import OUTPUT_STAGES, STAGES, DualRefiner, UnifiedNeckStage

SCALES = json.loads(Path(__file__).with_name("scales.json").read_text(encoding="utf-8"))
VOCABULARIES = {
    "pvmd": ("broken", "hot_spot", "black_border", "scratch", "no_electricity"),
    "solar": ("bird_drop", "cracked", "dusty", "panel"),
    "pvel": (
        "crack",
        "finger",
        "black_core",
        "thick_line",
        "star_crack",
        "corner",
        "fragment",
        "scratch",
        "horizontal_dislocation",
        "vertical_dislocation",
        "printing_error",
        "short_circuit",
    ),
}
BACKBONES = {"hg": "HGNetv2-L", "r18": "R18"}


def normalize(size, backbone):
    size = size.strip().lower()
    backbone = backbone.strip().lower()
    backbone = {"hgnetv2-l": "hg", "resnet-18-vd": "r18"}.get(backbone, backbone)
    if size not in ("n", "s", "l"):
        raise ValueError("size must be n, s or l")
    if backbone not in BACKBONES:
        raise ValueError("backbone must be hg (HGNetv2-L) or r18 (ResNet-18-VD)")
    return size, backbone


def variant_name(size, backbone):
    size, backbone = normalize(size, backbone)
    return f"MCTQ-{size}-{BACKBONES[backbone]}"


class MTCQNet(RTDETRDetectionModel):
    """Build one detector from a size, backbone and rank profile."""

    def __init__(self, size="s", backbone="r18", *, profile="auto", nc=None, names=None):
        size, backbone = normalize(size, backbone)
        if names is not None:
            names = tuple(str(names[i]) for i in range(len(names)))
        if profile == "auto":
            profile = next((key for key, labels in VOCABULARIES.items() if names == labels), "pvmd")
        if profile not in SCALES:
            raise ValueError(f"Unknown rank profile {profile!r}. Choose from {tuple(SCALES)}.")
        vocabulary = VOCABULARIES[profile]
        if nc is None:
            nc = len(vocabulary if names is None else names)
        if not isinstance(nc, int) or nc < 1 or (names is not None and nc != len(names)):
            raise ValueError("nc must be positive and match the number of class names")
        if names is None:
            names = vocabulary if nc == len(vocabulary) else tuple(map(str, range(nc)))
        panel_index = 3 if names == VOCABULARIES["solar"] else None

        cfg = yaml_model_load("rtdetr-l.yaml")
        cfg.update(nc=nc, scale="l")
        inputs, _, head_type, _ = cfg["head"].pop()
        if head_type != "RTDETRDecoder" or tuple(inputs) != OUTPUT_STAGES:
            raise RuntimeError("Incompatible RT-DETR graph. Install the pinned Ultralytics version.")
        super().__init__(cfg, verbose=False)
        self.nc = nc
        self.names = dict(enumerate(names))
        self.variant = variant_name(size, backbone)
        self.config = {"size": size, "backbone": backbone, "profile": profile, "nc": nc}
        self.yaml = {**self.config, "channels": 3, "yaml_file": self.variant}
        self.task = "detect"

        replaced = install_r18(self.model) if backbone == "r18" else set()
        maps = {}
        shared = DualRefiner(self.model[21].m)
        for i in STAGES:
            old = self.model[i]
            self.model[i] = route(UnifiedNeckStage(old, shared, maps, i), i, old.f)
        head = MTCQHead(nc, maps, panel_index)
        initialize_weights(head)
        self.model.append(route(head, len(self.model), inputs))
        self.save = sorted(set(self.save).union(inputs))
        apply_ranks(self, SCALES[profile][size], replaced)

    def save_weights(self, path):
        """Save unfused weights and inference settings."""
        if self.is_fused():
            raise ValueError("Save weights before fusing the model")
        head = self.model[-1]
        decoder = head.decoder
        torch.save(
            {
                "config": self.config,
                "names": self.names,
                "state_dict": self.state_dict(),
                "policy": decoder.exit_policy,
                "threshold": decoder.exit_threshold,
                # Keep the original FP32 grid for reproducible inference.
                "grid": (head.shapes, head.anchors, head.valid_mask),
            },
            path,
        )

    @classmethod
    def from_weights(cls, path):
        """Load a frozen detector for inference."""
        saved = torch.load(path, map_location="cpu", weights_only=True)
        net = cls(**saved["config"], names=saved["names"])
        net.load_state_dict(saved["state_dict"], strict=True)
        head = net.model[-1]
        head.shapes, head.anchors, head.valid_mask = saved["grid"]
        return net.set_policy(saved["policy"], saved["threshold"]).eval().requires_grad_(False)

    def set_policy(self, mode="full", threshold=None):
        """Select the inference depth or a calibrated exit policy."""
        if mode not in ("full", "prefix", "audit", "joint", "trajectory"):
            raise ValueError(f"Unknown exit policy {mode!r}")
        if mode in ("joint", "trajectory") and (threshold is None or not 0 <= threshold <= 1):
            raise ValueError("Provide a calibrated exit threshold between 0 and 1")
        decoder = self.model[-1].decoder
        decoder.exit_policy, decoder.exit_threshold = mode, threshold
        return self

    def init_criterion(self):
        return GaussianDetectionLoss(nc=self.nc, use_vfl=True)

    def predict(self, x, *args, **kwargs):
        if self.training and kwargs.get("batch") is not None:
            kwargs["batch"] = {**kwargs["batch"], "img": x.detach()}
        return super().predict(x, *args, **kwargs)

    def loss(self, batch, preds=None):
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        total, stats = super().loss(batch, preds)
        head = self.model[-1]
        if self.training:
            if head.aux_loss is None:
                raise RuntimeError("Training needs a labeled batch for reference and prefix supervision")
            total = total + head.aux_loss
            head.aux_loss = None
        return total, stats
