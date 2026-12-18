import torch
from torch import nn
from torch.nn import functional as F

STAGES = (16, 21, 24, 27)
OUTPUT_STAGES = (21, 24, 27)
REFERENCE_LOSS_WEIGHT = 0.2


class DualRefiner(nn.Module):
    def __init__(self, reference):
        super().__init__()
        prototype = reference[0].conv1.conv.weight
        options = {"device": prototype.device, "dtype": prototype.dtype}
        self.references = nn.Conv2d(256, 2, 1, groups=2, **options)
        nn.init.normal_(self.references.weight, std=0.015)
        nn.init.zeros_(self.references.bias)
        self.convs = nn.ModuleList()
        for rep in reference[1:]:
            with torch.no_grad():
                kernel, bias = rep.get_equivalent_kernel_bias()
                layer = nn.Conv2d(256, 256, 3, padding=1, groups=2, **options)
                layer.weight.copy_(torch.cat((kernel[:128, :128], kernel[128:, 128:]), 0))
                layer.bias.copy_(bias)
            self.convs.append(layer)

    @staticmethod
    def priority(evidence):
        defect, texture = evidence.sigmoid().split(1, dim=1)
        ambiguity = 1 - (defect - texture).abs()
        return defect * (0.25 + ambiguity) / 1.25

    def forward(self, base, evidence):
        batch, channels = base.shape[:2]
        # Refine one location per 2x2 window.
        selected, pixels = F.max_pool2d(self.priority(evidence), 2, stride=2, return_indices=True, ceil_mode=True)
        positions = pixels.flatten(2).expand(-1, channels, -1)
        packed = base.flatten(2).gather(2, positions).reshape(batch, channels, *pixels.shape[-2:])
        refined = packed
        for conv in self.convs:
            refined = F.silu(conv(refined))
        update = (refined - packed) * (0.75 + 0.5 * selected)
        return base.flatten(2).scatter_add(2, positions, update.flatten(2)).reshape_as(base)


class UnifiedNeckStage(nn.Module):
    def __init__(self, old, shared, evidence_maps, stage):
        super().__init__()
        self.cv1, self.cv2, self.cv3 = old.cv1, old.cv2, old.cv3
        self.first = old.m[0]
        if stage == STAGES[0]:
            self.shared_refiner = shared
        object.__setattr__(self, "_shared", shared)
        self.evidence_maps = evidence_maps

        self.stage = stage

    def forward(self, x):
        local = self.first(self.cv1(x))
        skip = self.cv2(x)
        evidence = self._shared.references(local + skip)
        self.evidence_maps[self.stage] = evidence
        return self.cv3(skip + self._shared(local, evidence))
