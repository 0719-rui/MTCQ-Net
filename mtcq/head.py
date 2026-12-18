import torch
from ultralytics.models.utils.ops import get_cdn_group
from ultralytics.nn.modules.head import RTDETRDecoder

from .decoder import MTCQDecoder
from .loss import prefix_training_loss, reference_loss
from .neck import OUTPUT_STAGES, REFERENCE_LOSS_WEIGHT


class MTCQHead(RTDETRDecoder):
    def __init__(self, nc, evidence_maps, panel_index):
        super().__init__(nc=nc, ch=(256, 256, 256))
        self.decoder = MTCQDecoder(self.decoder.layers, nc, panel_index)
        self.evidence_maps = evidence_maps
        self.panel_index = panel_index
        self.aux_loss = None

    def _get_decoder_input(self, feats, shapes, dn_embed=None, dn_bbox=None):
        bs = feats.shape[0]
        if feats.shape[1] < self.num_queries:
            raise ValueError("Too few feature cells for 300 queries. Use imgsz >= 128 and a multiple of 32.")
        if self.dynamic or self.shapes != shapes:
            self.anchors, self.valid_mask = self._generate_anchors(shapes, dtype=feats.dtype, device=feats.device)
            self.shapes = shapes
        encoded = self.enc_output(self.valid_mask * feats)
        scores = self.enc_score_head(encoded)
        indices = scores.amax(-1).topk(self.num_queries, dim=1).indices
        img = torch.arange(bs, device=feats.device)[:, None]
        selected = encoded[img, indices]
        reference = self.enc_bbox_head(selected) + self.anchors[0, indices]
        enc_boxes = reference.sigmoid()
        embeddings = self.tgt_embed.weight.unsqueeze(0).expand(bs, -1, -1) if self.learnt_init_query else selected

        # Match the encoder's P3, P4, P5 order.
        maps = [self.evidence_maps[s] for s in OUTPUT_STAGES]
        if any(tuple(m.shape[-2:]) != tuple(size) for m, size in zip(maps, shapes)):
            raise ValueError("Evidence grid does not match encoder level")
        all_evidence = torch.cat([m.flatten(2).transpose(1, 2) for m in maps], 1)
        dual = all_evidence[img, indices]
        if self.training:
            reference = reference.detach()
            if not self.learnt_init_query:
                embeddings = embeddings.detach()
        if dn_embed is not None:
            embeddings = torch.cat((dn_embed, embeddings), 1)
            dual = torch.cat((dual.new_zeros((bs, dn_embed.shape[1], 2)), dual), 1)
        if dn_bbox is not None:
            reference = torch.cat((dn_bbox, reference), 1)

        return embeddings, reference, enc_boxes, scores[img, indices], dual

    def forward(self, x, batch=None):
        self.aux_loss = None
        try:
            feats, shapes = self._get_encoder_input(x)
            dn_embed, dn_box, mask, meta = get_cdn_group(
                batch,
                self.nc,
                self.num_queries,
                self.denoising_class_embed.weight,
                self.num_denoising,
                self.label_noise_ratio,
                self.box_noise_scale,
                self.training,
            )
            embed, ref, enc_boxes, enc_scores, dual = self._get_decoder_input(feats, shapes, dn_embed, dn_box)
            boxes, scores = self.decoder(
                embed,
                ref,
                feats,
                shapes,
                self.dec_bbox_head,
                self.dec_score_head,
                self.query_pos_head,
                attn_mask=mask,
                initial_boxes=enc_boxes,
                initial_scores=enc_scores,
                evidence=dual,
            )
            if self.training and meta is None:
                boxes = boxes + 0 * self.denoising_class_embed.weight.sum()
            raw = boxes, scores, enc_boxes, enc_scores, meta
            if self.training:
                if batch is not None:
                    self.aux_loss = REFERENCE_LOSS_WEIGHT * reference_loss(
                        self.evidence_maps, batch, self.panel_index
                    )
                    self.aux_loss = self.aux_loss + prefix_training_loss(self.decoder, batch)
                return raw
            predictions = self.postprocess(boxes[0], scores[0].sigmoid())
            return predictions if self.export else (predictions, raw)
        finally:
            self.decoder.prefix_cache = None
            self.evidence_maps.clear()
