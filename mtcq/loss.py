import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F
from ultralytics.models.utils.loss import DETRLoss, RTDETRDetectionLoss


class GaussianDetectionLoss(RTDETRDetectionLoss):
    """Reuse fused matches across the six decoder layers."""

    raw_layers = 6

    def forward(self, preds, batch, dn_bboxes=None, dn_scores=None, dn_meta=None):
        boxes, scores = preds
        self.device = boxes.device
        if boxes.shape[0] not in (2, self.raw_layers + 2):
            raise ValueError(f"Unexpected number of output layers: {boxes.shape[0]}")
        gt_boxes, gt_cls, groups = batch["bboxes"], batch["cls"], batch["gt_groups"]
        matches = self.matcher(boxes[-1], scores[-1], gt_boxes, gt_cls, groups)
        losses = self._get_loss(boxes[-1], scores[-1], gt_boxes, gt_cls, groups, match_indices=matches)
        if boxes.shape[0] > 2:
            losses.update(self._get_loss_aux(boxes[1:-1], scores[1:-1], gt_boxes, gt_cls, groups, matches))
        losses.update(self._get_loss(boxes[0], scores[0], gt_boxes, gt_cls, groups, postfix="_enc"))
        if dn_meta is not None:
            if dn_bboxes.shape[0] != self.raw_layers + 1:
                raise ValueError("Expected six DN layers plus one unused fused-layer placeholder")
            dn_matches = self.get_dn_match_indices(dn_meta["dn_pos_idx"], dn_meta["dn_num_group"], groups)
            losses.update(
                DETRLoss.forward(
                    self, dn_bboxes[:-1], dn_scores[:-1], batch, postfix="_dn", match_indices=dn_matches
                )
            )
        return losses


def reference_targets(batch, batch_size, height, width, device, panel_index):
    boxes = batch["bboxes"].to(device).float().reshape(-1, 4)
    ids = batch["batch_idx"].to(device).long().flatten()
    gx = (torch.arange(width, device=device) + 0.5) / width
    gy = (torch.arange(height, device=device) + 0.5) / height
    dx = (gx[None] - boxes[:, 0:1]).abs()
    dy = (gy[None] - boxes[:, 1:2]).abs()
    inner = (dx[:, None, :] <= 0.35 * boxes[:, 2, None, None]) & (dy[:, :, None] <= 0.35 * boxes[:, 3, None, None])
    nearest = (dx == dx.amin(1, keepdim=True))[:, None, :] & (dy == dy.amin(1, keepdim=True))[:, :, None]

    def mask(value):
        return boxes.new_zeros((batch_size, height, width)).index_add_(0, ids, value.float()) > 0

    if panel_index is not None:
        defect = (batch["cls"].reshape(-1) != panel_index)[:, None, None]
        outer = (dx[:, None, :] <= 0.5 * boxes[:, 2, None, None]) & (
            dy[:, :, None] <= 0.5 * boxes[:, 3, None, None]
        )
        return mask((inner | nearest) & defect), mask(inner & ~defect) & ~mask((outer | nearest) & defect)

    outer = (dx[:, None, :] <= 0.5 * boxes[:, 2, None, None] + 0.5 / width) & (
        dy[:, :, None] <= 0.5 * boxes[:, 3, None, None] + 0.5 / height
    )
    luminance = batch["img"].detach().float().mean(1, keepdim=True)
    # Ignore constant padding when selecting background texture.
    span = F.adaptive_max_pool2d(luminance, (height, width)) + F.adaptive_max_pool2d(-luminance, (height, width))
    normal = (span[:, 0] > 1e-6) & ~mask(outer | nearest)
    return mask(inner | nearest), normal


def reference_loss(maps, batch, panel_index):
    masks, losses = {}, []
    for scores in maps.values():
        shape = scores.shape[-2:]
        if shape not in masks:
            masks[shape] = reference_targets(batch, len(scores), *shape, scores.device, panel_index)
        positive, background = masks[shape]
        defect, texture = scores.float().unbind(1)
        pos = ((F.softplus(-defect) + F.softplus(texture)) * positive).sum()
        neg = ((F.softplus(defect) + F.softplus(-texture)) * background).sum()
        p, n = positive.sum(), background.sum()
        present = ((p > 0).float() + (n > 0).float()).clamp_min(1)
        losses.append((pos / p.clamp_min(1) + neg / n.clamp_min(1)) / (2 * present))
    return torch.stack(losses).mean()


def aligned_outcomes(boxes, logits, gt_boxes, gt_cls):
    b = boxes.detach().float()
    xy1, xy2 = b[:, None, :2] - b[:, None, 2:] / 2, b[:, None, :2] + b[:, None, 2:] / 2
    t1, t2 = gt_boxes[:, :2] - gt_boxes[:, 2:] / 2, gt_boxes[:, :2] + gt_boxes[:, 2:] / 2
    inter = (xy2.minimum(t2) - xy1.maximum(t1)).clamp_min(0).prod(-1)
    ov = inter / (b[:, 2:].prod(-1)[:, None] + gt_boxes[:, 2:].prod(-1) - inter).clamp_min(1e-8)
    probs = logits.detach().float().sigmoid()
    conf, cat = probs.max(-1)
    hit = (ov >= 0.5) & (conf[:, None] >= 0.1) & (cat[:, None] == gt_cls)
    cost = (len(gt_cls) + 1) * hit.float() + 0.8 * ov + 0.2 * probs[:, gt_cls]
    q, g = linear_sum_assignment(-cost.cpu().numpy())
    q, g = (torch.as_tensor(index, device=b.device) for index in (q, g))
    gt_hit = torch.zeros(len(gt_cls), device=b.device, dtype=torch.bool)
    gt_overlap = torch.zeros(len(gt_cls), device=b.device)
    gt_hit[g], gt_overlap[g] = hit[q, g], ov[q, g]
    return q, g, gt_hit, gt_overlap, (conf >= 0.1).sum() - gt_hit.sum()


def prefix_training_loss(decoder, batch):
    cache, decoder.prefix_cache = decoder.prefix_cache, None
    if cache is None:
        raise RuntimeError("Expected a training forward immediately before prefix supervision")
    pb, pl, fb, fl, risk = cache
    classes = batch["cls"].reshape(-1).to(pb.device).long()
    gt = batch["bboxes"].to(pb.device).float()
    ids = batch["batch_idx"].reshape(-1).to(pb.device).long()
    risk_labels, positives, prediction, truth = [], [], [], []
    for i in range(len(pb)):
        mask = ids == i
        gb, gc = gt[mask], classes[mask]
        q, g, hit3, overlap3, fp3 = aligned_outcomes(pb[i], pl[i], gb, gc)
        _, _, hit6, overlap6, fp6 = aligned_outcomes(fb[i], fl[i], gb, gc)
        harm = (hit6 & ~hit3).any() | (hit6 & ((overlap6 - overlap3) > 0.1)).any() | (fp3 > fp6)
        risk_labels.append(harm.float())
        positives.append(pl[i, q, gc[g]])
        prediction.append(pb[i, q])
        truth.append(gb[g])
    r = torch.stack(risk_labels)
    risk_loss = sum(F.binary_cross_entropy_with_logits(logit.float(), r) for logit in risk.values()) * 0.5
    tprob = fl.float().sigmoid()
    weight = 0.05 + tprob.amax(-1)
    cls_distill = (
        F.binary_cross_entropy_with_logits(pl.float(), tprob, reduction="none").mean(-1) * weight
    ).mean() / weight.mean()
    box_distill = (
        F.smooth_l1_loss(pb.float(), fb.float(), beta=0.02, reduction="none").mean(-1) * weight
    ).mean() / weight.mean()
    pos = torch.cat(positives)
    supervised = pb.sum() * 0
    if pos.numel():
        supervised = F.softplus(-pos.float()).mean() + 4 * F.smooth_l1_loss(
            torch.cat(prediction).float(), torch.cat(truth), beta=0.02
        )
    return 0.25 * supervised + 0.25 * (cls_distill + 4 * box_distill) + 0.15 * risk_loss
