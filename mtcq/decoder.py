import math

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules.utils import inverse_sigmoid


class GaussianTrajectoryFusion(nn.Module):
    """Estimate per-query weights over decoder layers."""

    def __init__(
        self, hidden_dim: int, num_classes: int, num_layers: int, latent_dim: int = 32, bandwidth: float = 1.0
    ):
        super().__init__()
        if bandwidth <= 0 or num_layers < 1:
            raise ValueError("Gaussian bandwidth and number of layers must be positive")
        self.num_layers = int(num_layers)
        self.feature_projection = nn.Sequential(nn.Linear(3 * hidden_dim, 64), nn.LayerNorm(64), nn.SiLU())
        self.box_projection = nn.Sequential(nn.Linear(8, 16), nn.SiLU())
        self.class_projection = nn.Sequential(nn.Linear(2 * num_classes, 16), nn.SiLU())
        self.layer_projection = nn.Sequential(nn.Linear(96, 64), nn.SiLU())
        self.trajectory_encoder = nn.Sequential(
            nn.Linear(num_layers * 64, 128), nn.SiLU(), nn.Linear(128, latent_dim), nn.LayerNorm(latent_dim)
        )
        self.prototypes = nn.Parameter(torch.empty(num_layers, latent_dim))
        nn.init.normal_(self.prototypes, std=0.1)
        self.prior_logits = nn.Parameter(torch.zeros(num_layers))
        self.register_buffer("bandwidth", torch.tensor(float(bandwidth)))

    def encode(self, states, boxes, probabilities, initial_state, initial_box, initial_probabilities):
        if states.shape[0] != self.num_layers:
            raise ValueError(f"Expected {self.num_layers} decoder layers, received {states.shape[0]}")
        velocity = states - torch.cat((initial_state.unsqueeze(0), states[:-1]), dim=0)
        acceleration = torch.cat((torch.zeros_like(velocity[:1]), velocity[1:] - velocity[:-1]), dim=0)
        box_delta = boxes - torch.cat((initial_box.unsqueeze(0), boxes[:-1]), dim=0)
        class_delta = probabilities - torch.cat((initial_probabilities.unsqueeze(0), probabilities[:-1]), dim=0)
        dtype = self.feature_projection[0].weight.dtype
        feature_block = self.feature_projection(torch.cat((states, velocity, acceleration), dim=-1).to(dtype))
        box_block = self.box_projection(torch.cat((boxes, box_delta), dim=-1).to(dtype))
        class_block = self.class_projection(torch.cat((probabilities, class_delta), dim=-1).to(dtype))
        per_layer = self.layer_projection(torch.cat((feature_block, box_block, class_block), dim=-1))
        ordered = per_layer.permute(1, 2, 0, 3).flatten(2)
        return self.trajectory_encoder(ordered)

    def posterior(self, embedding):
        squared_distance = (embedding.float().unsqueeze(-2) - self.prototypes.float()).square().sum(-1)
        log_evidence = -squared_distance / (2 * self.bandwidth.float().square())
        log_prior = self.prior_logits.float().log_softmax(dim=0)
        return (log_evidence + log_prior).softmax(dim=-1)

    def forward(self, states, boxes, logits, initial_state, initial_box, initial_logits):
        probabilities = logits.float().sigmoid()
        embedding = self.encode(
            states, boxes, probabilities, initial_state, initial_box, initial_logits.float().sigmoid()
        )
        posterior = self.posterior(embedding)
        layer_weights = posterior.permute(2, 0, 1).unsqueeze(-1)
        fused_probabilities = (layer_weights * probabilities).sum(dim=0)
        fused_boxes = (layer_weights * boxes.float()).sum(dim=0)
        # Fuse probabilities before converting back to logits.
        fused_logits = torch.logit(fused_probabilities.clamp(1e-7, 1 - 1e-7))
        return fused_boxes, fused_logits, posterior


class PrefixPosterior(nn.Module):
    def __init__(self, nc, panel_index):
        super().__init__()
        self.defect_ids = [i for i in range(nc) if i != panel_index]
        self.embed = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 8))
        self.prototypes = nn.Parameter(torch.randn(3, 8) * 0.1)
        self.prior = nn.Parameter(torch.tensor([-2.0, -1.0, 1.0]))
        self.trajectory = nn.Sequential(nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1))
        self.joint = nn.Sequential(nn.Linear(28, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, states, boxes, logits, initial, initial_box, initial_cls, evidence, mode):
        dtype = self.prior.dtype
        states, boxes, probabilities = states.float(), boxes.float(), logits.float().sigmoid()
        prev = torch.cat((initial[None].float(), states[:-1]))
        prev_box = torch.cat((initial_box[None].float(), boxes[:-1]))
        prev_prob = torch.cat((initial_cls[None].float().sigmoid(), probabilities[:-1]))
        velocity = states - prev
        acceleration = velocity - torch.cat((torch.zeros_like(velocity[:1]), velocity[:-1]))
        delta = (boxes - prev_box).abs() / torch.cat((prev_box[..., 2:], prev_box[..., 2:]), -1).clamp_min(0.025)
        top = probabilities.topk(2, dim=-1).values if probabilities.size(-1) > 1 else F.pad(probabilities, (0, 1))
        local = torch.stack(
            (
                velocity.square().mean(-1).sqrt(),
                acceleration.square().mean(-1).sqrt(),
                delta[..., :2].mean(-1).clamp_max(3),
                delta[..., 2:].mean(-1).clamp_max(3),
                (probabilities - prev_prob).abs().amax(-1),
                top[..., 0],
                top[..., 0] - top[..., 1],
                (probabilities.argmax(-1) != prev_prob.argmax(-1)).float(),
            ),
            -1,
        )
        update = self.embed(local.to(dtype))
        latent = 0.125 * update[0] + 0.25 * update[1] + 0.625 * update[2]
        log_evidence = -0.5 * (latent.float().unsqueeze(-2) - self.prototypes.float()).square().sum(-1)
        weights = (log_evidence + self.prior.float().log_softmax(-1)).softmax(-1)
        mixture = weights.permute(2, 0, 1).unsqueeze(-1)
        fused_boxes = (mixture * boxes).sum(0)
        fused_prob = (mixture * probabilities).sum(0)
        fused_logits = torch.logit(fused_prob.clamp(1e-7, 1 - 1e-7)).to(logits.dtype)
        if mode == "prefix":
            return fused_boxes.to(logits.dtype), fused_logits, {}

        def summarize(q):
            return torch.cat((q.mean(dim=1), q.topk(min(8, q.shape[1]), dim=1).values.mean(dim=1)), dim=-1)

        trajectory = summarize((0.25 * local[1] + 0.75 * local[2]).detach())
        risk = {}
        if mode in ("audit", "trajectory"):
            risk["trajectory"] = self.trajectory(trajectory.to(dtype)).squeeze(-1)
        if mode in ("audit", "joint"):
            paired = evidence.float().sigmoid()
            defect, background = paired.unbind(-1)
            predicted_defect = fused_prob.detach()[..., self.defect_ids].amax(-1)
            conflict = torch.stack(
                (
                    defect,
                    background,
                    (defect - background).abs(),
                    defect * (1 - predicted_defect),
                    background * predicted_defect,
                    torch.minimum(defect, background),
                ),
                dim=-1,
            )
            joint = torch.cat((trajectory, summarize(conflict)), dim=-1)
            risk["joint"] = self.joint(joint.to(dtype)).squeeze(-1)
        return fused_boxes.to(logits.dtype), fused_logits, risk


def _residual(inputs, width, outputs):
    layers = nn.Sequential(nn.Linear(inputs, width), nn.ReLU(inplace=True), nn.Linear(width, outputs))
    nn.init.zeros_(layers[-1].weight)
    nn.init.zeros_(layers[-1].bias)
    return layers


class MTCQDecoder(nn.Module):
    def __init__(self, layers, nc, panel_index):
        super().__init__()
        self.layers = layers
        self.num_layers = len(layers)
        self.box_refine = _residual(263, 256, 4)
        self.score_refine = _residual(263, 256, nc)
        self.quality_refine = _residual(263, 256, 1)
        self.desc_w = nn.Parameter(torch.zeros(7))
        self.cls_delta_scale = nn.Parameter(torch.zeros(1))
        self.glid_scale = nn.Parameter(torch.zeros(1))
        self.register_buffer("tbqf_enable", torch.ones(1))
        self.lid_scale = nn.Parameter(torch.zeros(1))
        self.lid_mlp = _residual(257, 256, 1)
        self.feat_mlp = _residual(257, 256, 256)
        self.refine_scale = self.score_scale = self.lid_mlp_scale = 0.25
        self.gaussian_fusion = GaussianTrajectoryFusion(256, nc, self.num_layers)
        self.prefix_head = PrefixPosterior(nc, panel_index)
        self.exit_policy, self.exit_threshold = "full", None
        self.last_depth, self.last_risk, self.prefix_cache = None, {}, None

    @staticmethod
    def _norm_desc(desc):
        out = desc.clone()
        out[..., :2] = torch.tanh(desc[..., :2] / 10.0)
        out[..., 5:6] = torch.tanh(desc[..., 5:6] * 5.0)
        return out

    @staticmethod
    def _add_query_quality(logits, quality):
        return logits.scatter_add(-1, logits.argmax(dim=-1, keepdim=True), quality.to(logits.dtype))

    def _descriptor(self, out, cls, box, prev_out, prev_v, prev_box, i):
        v = out.detach().float() - prev_out
        vn = v.norm(dim=-1, keepdim=True)
        an = (v - prev_v).norm(dim=-1, keepdim=True)
        turn = F.cosine_similarity(v, prev_v, dim=-1).unsqueeze(-1)
        p = cls.detach().float().sigmoid()
        pmax = p.amax(-1, keepdim=True)
        pn = p / p.sum(-1, keepdim=True).clamp_min(1e-6)
        ent = -(pn * (pn + 1e-9).log()).sum(-1, keepdim=True) / math.log(max(p.shape[-1], 2))
        db = (box.detach().float() - prev_box).norm(dim=-1, keepdim=True)
        lvl = torch.full_like(vn, i / (self.num_layers - 1))
        return torch.cat([vn, an, turn, pmax, ent, db, lvl], dim=-1)

    def finish_layer(self, state, reference, i, boxes, logits, states, lid, bbox_head, score_head):
        e = lid.unsqueeze(-1)
        state = state + self.lid_mlp_scale * torch.tanh(self.feat_mlp(torch.cat((state, e.to(state.dtype)), -1)))
        cls, box = score_head[i](state), bbox_head[i](state)
        raw_box = torch.sigmoid(box + inverse_sigmoid(reference))
        prev_v = states[-1].detach().float() - states[-2].detach().float()
        desc = self._descriptor(
            state, cls, raw_box, states[-1].detach().float(), prev_v, boxes[-1].detach().float(), i
        )
        cond = torch.cat((state, desc.to(state.dtype)), -1)
        box = box + self.refine_scale * self.box_refine(cond).tanh()
        cls = cls + self.score_scale * self.score_refine(cond).tanh()
        cls = self._add_query_quality(cls, self.score_scale * self.quality_refine(cond).tanh())
        cls = self._add_query_quality(cls, (self._norm_desc(desc) * self.desc_w.flatten()).sum(-1, keepdim=True))
        cls = self._add_query_quality(cls, self.glid_scale * desc[..., 4:5])
        cls = cls + self.cls_delta_scale * (cls - logits[-1].detach())
        q = (
            self.lid_scale * e
            + self.lid_mlp_scale * self.lid_mlp(torch.cat((state, e.to(state.dtype)), -1)).tanh()
        )
        cls = self._add_query_quality(cls, q.to(cls.dtype))
        return state, box, cls

    def forward(
        self,
        embed,
        refer_bbox,
        feats,
        shapes,
        bbox_head,
        score_head,
        pos_mlp,
        attn_mask=None,
        padding_mask=None,
        *,
        initial_boxes,
        initial_scores,
        evidence,
    ):
        nd = embed.shape[1] - initial_boxes.shape[1]
        b = embed.shape[0]
        regular = slice(nd, None)
        mode = self.exit_policy
        self.last_risk, self.prefix_cache = {}, None
        self.last_depth = torch.full((b,), 6, dtype=torch.int64, device=embed.device)
        state, reference, prev = embed, refer_bbox.sigmoid(), None
        initial = embed[:, regular]
        lid = (evidence[..., 0] - evidence[..., 1]).tanh()
        states, boxes, logits = [], [], []
        keep = None
        for i, layer in enumerate(self.layers):
            state = layer(state, reference, feats, shapes, padding_mask, attn_mask, pos_mlp(reference))
            if i == 5:
                state, delta, cls = self.finish_layer(
                    state, reference, i, boxes, logits, states, lid, bbox_head, score_head
                )
            else:
                delta, cls = bbox_head[i](state), score_head[i](state)
            refined = torch.sigmoid(delta + inverse_sigmoid(reference))
            boxes.append(torch.sigmoid(delta + inverse_sigmoid(prev)) if self.training and i else refined)
            logits.append(cls)
            states.append(state)
            prev, reference = refined, refined.detach() if self.training else refined
            if i != 2 or (not self.training and mode == "full"):
                continue
            if evidence is None or evidence.shape != (*embed.shape[:2], 2):
                raise ValueError("Expected real paired per-query evidence including DN padding")
            pb, pl, risk = self.prefix_head(
                torch.stack(states)[:, :, regular],
                torch.stack(boxes)[:, :, regular],
                torch.stack(logits)[:, :, regular],
                initial,
                initial_boxes,
                initial_scores,
                evidence[:, regular],
                "audit" if self.training else mode,
            )
            self.last_risk = {name: value.detach().float().sigmoid() for name, value in risk.items()}
            if self.training or mode == "audit":
                continue
            if mode == "prefix":
                self.last_depth.fill_(3)
                return pb[None], pl[None]
            keep_mask = self.last_risk[mode] > self.exit_threshold
            self.last_depth = torch.where(keep_mask, 6, 3)
            keep = keep_mask.nonzero().flatten()
            if not len(keep):
                return pb[None], pl[None]
            if len(keep) == b:
                keep = None
                continue
            # Only images that need more layers continue.
            state, reference, prev, feats, initial, initial_boxes, initial_scores = (
                t.index_select(0, keep)
                for t in (state, reference, prev, feats, initial, initial_boxes, initial_scores)
            )
            states, boxes, logits = [[x.index_select(0, keep) for x in seq] for seq in (states, boxes, logits)]
            lid = lid.index_select(0, keep)
            if padding_mask is not None:
                padding_mask = padding_mask.index_select(0, keep)
        raw_states, raw_boxes, raw_cls = (torch.stack(x) for x in (states, boxes, logits))
        fb, fl, _ = self.gaussian_fusion(
            raw_states[:, :, regular],
            raw_boxes[:, :, regular],
            raw_cls[:, :, regular],
            initial,
            initial_boxes,
            initial_scores,
        )
        if self.training:
            self.prefix_cache = (pb, pl, fb.detach(), fl.detach(), risk)
            return (
                torch.cat((raw_boxes, torch.cat((boxes[-1][:, :nd], fb), 1)[None])),
                torch.cat((raw_cls, torch.cat((logits[-1][:, :nd], fl), 1)[None])),
            )
        if keep is not None:
            fb = pb.index_copy(0, keep, fb)
            fl = pl.index_copy(0, keep, fl)
        return fb[None], fl[None]
