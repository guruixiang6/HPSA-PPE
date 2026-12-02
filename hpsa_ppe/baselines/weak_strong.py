"""DDT, DiffAlign, and MGPL core mechanisms adapted to the shared weak-to-strong protocol."""
from copy import deepcopy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import batched_nms
from ultralytics.utils.loss import make_anchors

from hpsa_ppe._yolo import CommonLoss, padded


class SharedCommonLoss(CommonLoss):
    """Unified 17-class-head YOLOv8 detection loss activating only shared source_ids,
    supporting per-box soft quality weights q in gt[..., 5]."""

    def __init__(self, model, source_ids):
        super().__init__(model, eta=0.0)
        self.source_ids = tuple(source_ids)
        self.nc_active = len(self.source_ids)
        self.common = torch.tensor(self.source_ids, dtype=torch.long, device=self.device)

    def forward(self, preds, positive, uncertain=None):
        distributions = preds["boxes"].permute(0, 2, 1).contiguous()
        scores = preds["scores"].permute(0, 2, 1).contiguous()
        anchors, strides = make_anchors(preds["feats"], self.stride, 0.5)
        gt, mask = padded(positive, self.device)
        gt_classes = self.common[gt[..., 0].long()].unsqueeze(-1)
        pred_boxes = self.bbox_decode(anchors, distributions)
        labels, boxes, target_scores, fg_mask, matched = self.assigner(
            scores.detach().sigmoid(), (pred_boxes.detach() * strides).float(),
            anchors * strides, gt_classes, gt[..., 1:5], mask.unsqueeze(-1),
        )
        denominator = target_scores.sum().clamp(min=1.0)
        if gt.shape[1]:
            qualities = torch.where(fg_mask, gt[..., 5].gather(1, matched.long()), 1.0)
        else:
            qualities = torch.ones_like(fg_mask, dtype=torch.float32)

        active_scores = target_scores.index_select(-1, self.common)
        classification = self.bce(scores.index_select(-1, self.common), active_scores.to(scores.dtype))

        # Apply per-positive quality weight only on matched foreground class channels
        weights = torch.ones_like(classification)
        for idx, raw_id in enumerate(self.source_ids):
            pos_mask = fg_mask & (labels == raw_id)
            weights[:, :, idx] = torch.where(pos_mask, qualities.to(weights.dtype), weights[:, :, idx])
        cls = (classification * weights).sum() / denominator

        imgsz = torch.tensor(preds["feats"][0].shape[-2:], device=self.device) * self.stride[0]
        box, dfl = self.bbox_loss(
            distributions, pred_boxes, anchors, boxes / strides,
            target_scores * qualities.unsqueeze(-1), denominator, fg_mask, imgsz, strides,
        )
        terms = torch.stack((box * self.hyp.box, cls * self.hyp.cls, dfl * self.hyp.dfl))
        return terms.sum(), terms.detach()


def strong_photometric_aug(x, gen):
    """Geometry-preserving strong photometric augmentation on [0, 1] BCHW GPU tensors.
    Used for weak-strong Teacher-Student consistency in DiffAlign, DDT, and MGPL."""
    b, _, h, w = x.shape
    device = x.device
    out = x.clone()
    # Brightness & contrast jitter per image
    alpha = torch.empty((b, 1, 1, 1), device=device).uniform_(0.75, 1.25, generator=gen)
    beta = torch.empty((b, 1, 1, 1), device=device).uniform_(-0.10, 0.10, generator=gen)
    out = (out * alpha + beta).clamp(0.0, 1.0)
    # Saturation / grayscale blend
    sat = torch.empty((b, 1, 1, 1), device=device).uniform_(0.60, 1.40, generator=gen)
    gray = out.mean(dim=1, keepdim=True)
    out = (gray + sat * (out - gray)).clamp(0.0, 1.0)
    # Mild Gaussian noise (50% per image)
    noise_mask = (torch.rand((b, 1, 1, 1), device=device, generator=gen) < 0.5).float()
    noise = torch.empty_like(out).normal_(0.0, 0.02, generator=gen)
    out = (out + noise_mask * noise).clamp(0.0, 1.0)
    return out


@torch.no_grad()
def decode_teacher_boxes(pred_decoded, source_ids, thresholds, iou_thres=0.70, max_det=100,
                         soft_mode="const", img_presence=None, fallback_thres=0.50):
    """Extract online pseudo-boxes (cls_idx, x1, y1, x2, y2, q) from YOLOv8 eval output (B, 4+17, 8400).
    Strictly restricted to active shared source_ids."""
    bsz = pred_decoded.shape[0]
    device = pred_decoded.device
    src_idx = torch.tensor(source_ids, dtype=torch.long, device=device)
    thr_t = torch.tensor(thresholds, dtype=torch.float32, device=device)
    results = []

    for b in range(bsz):
        p = pred_decoded[b]  # (21, 8400)
        xywh = p[:4]  # (4, 8400)
        cls_probs = p[4:].index_select(0, src_idx)  # (C_active, 8400)

        # Effective per-class threshold (MGPL gates lower adaptive threshold by image-level presence)
        eff_thr = thr_t.clone()
        if img_presence is not None:
            for c_i in range(len(source_ids)):
                if img_presence[b, c_i].item() < 0.45:
                    eff_thr[c_i] = max(eff_thr[c_i].item(), fallback_thres)

        # Anchor-class pairs passing threshold
        mask = cls_probs >= eff_thr[:, None]
        if not mask.any():
            results.append(torch.empty((0, 6), dtype=torch.float32))
            continue

        c_ids, a_ids = mask.nonzero(as_tuple=True)
        scores = cls_probs[c_ids, a_ids].float()
        bx = xywh[:, a_ids].float()
        x1 = (bx[0] - bx[2] * 0.5).clamp(0.0, 640.0)
        y1 = (bx[1] - bx[3] * 0.5).clamp(0.0, 640.0)
        x2 = (bx[0] + bx[2] * 0.5).clamp(0.0, 640.0)
        y2 = (bx[1] + bx[3] * 0.5).clamp(0.0, 640.0)
        valid = (x2 - x1 >= 2.0) & (y2 - y1 >= 2.0)
        if not valid.any():
            results.append(torch.empty((0, 6), dtype=torch.float32))
            continue

        boxes = torch.stack((x1[valid], y1[valid], x2[valid], y2[valid]), dim=1)
        scores = scores[valid]
        c_ids = c_ids[valid]

        keep = batched_nms(boxes, scores, c_ids, iou_thres)[:max_det]
        boxes = boxes[keep]
        scores = scores[keep]
        c_ids = c_ids[keep].float()

        if soft_mode == "score":
            q = (0.75 + 0.25 * scores).clamp(0.75, 1.0)
        elif soft_mode == "mgpl":
            q = (scores / 0.50).clamp(0.50, 1.0)
        else:
            q = torch.ones_like(scores)

        rows = torch.cat((c_ids[:, None], boxes, q[:, None]), dim=1).cpu()
        results.append(rows)
    return results


# ---------------------------------------------------------------------------
# 1. DiffAlign (AAAI 2025): UFOA + PDFA Multi-Scale Adversarial Alignment
# ---------------------------------------------------------------------------
class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x, lambd):
    return _GradReverseFn.apply(x, lambd)


class PatchDomainDiscriminator(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(self, x):
        return self.net(x)


class DiffAlignModule(nn.Module):
    """Multi-scale (P3/P4/P5) UFOA + PDFA differential alignment head for YOLOv8n."""

    def __init__(self, channels=(64, 128, 256), source_ids=(10, 8, 16)):
        super().__init__()
        self.discriminators = nn.ModuleList([PatchDomainDiscriminator(c) for c in channels])
        self.register_buffer("common", torch.tensor(source_ids, dtype=torch.long))
        self.grid_shapes = ((80, 80), (40, 40), (20, 20))
        self.splits = (6400, 1600, 400)

    def _split_scores(self, scores_17):
        # scores_17: (B, 17, 8400) -> list of (B, C_active, H, W)
        act = scores_17.index_select(1, self.common)
        chunks = torch.split(act, self.splits, dim=2)
        return [c.view(c.shape[0], c.shape[1], h, w) for c, (h, w) in zip(chunks, self.grid_shapes)]

    def forward(self, src_pred, tgt_pred, teacher_tgt_scores, progress):
        # Standard DANN GRL schedule
        grl_lambda = float(2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0)
        src_s_maps = self._split_scores(src_pred["scores"].detach().float())
        tgt_s_maps = self._split_scores(tgt_pred["scores"].detach().float())
        tea_t_maps = self._split_scores(teacher_tgt_scores.detach().float())

        total = 0.0
        for disc, sf, tf, ss, ts, tts in zip(
            self.discriminators, src_pred["feats"], tgt_pred["feats"],
            src_s_maps, tgt_s_maps, tea_t_maps, strict=True,
        ):
            # UFOA: foreground-oriented uncertainty map (B, 1, H, W)
            p_src = ss.sigmoid().amax(dim=1, keepdim=True).clamp(1e-4, 1.0 - 1e-4)
            h_src = -(p_src * p_src.log() + (1.0 - p_src) * (1.0 - p_src).log()) / math.log(2.0)
            w_src = 1.0 + 0.5 * h_src + 0.5 * p_src
            w_src = w_src / w_src.mean(dim=(2, 3), keepdim=True).clamp(min=1e-4)

            p_tgt = ts.sigmoid().amax(dim=1, keepdim=True).clamp(1e-4, 1.0 - 1e-4)
            h_tgt = -(p_tgt * p_tgt.log() + (1.0 - p_tgt) * (1.0 - p_tgt).log()) / math.log(2.0)
            w_ufoa_tgt = 1.0 + 0.5 * h_tgt + 0.5 * p_tgt

            # PDFA: teacher-student prediction discrepancy feedback map (B, 1, H, W)
            discrepancy = (tts.sigmoid() - ts.sigmoid()).abs().mean(dim=1, keepdim=True)
            d_norm = discrepancy / discrepancy.mean(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            w_tgt = w_ufoa_tgt * (1.0 + 0.5 * d_norm.clamp(max=4.0))
            w_tgt = w_tgt / w_tgt.mean(dim=(2, 3), keepdim=True).clamp(min=1e-4)

            d_src = disc(grad_reverse(sf.float(), grl_lambda))
            d_tgt = disc(grad_reverse(tf.float(), grl_lambda))
            l_src = (F.binary_cross_entropy_with_logits(d_src, torch.zeros_like(d_src), reduction="none") * w_src).mean()
            l_tgt = (F.binary_cross_entropy_with_logits(d_tgt, torch.ones_like(d_tgt), reduction="none") * w_tgt).mean()
            total = total + 0.5 * (l_src + l_tgt)
        return total / len(self.discriminators)


# ---------------------------------------------------------------------------
# 2. DDT (ICCV 2025): Dual-Rate Dynamic Teacher with Asynchronous EMA (AEMA)
# ---------------------------------------------------------------------------
class OnlineEma:
    """Constant high-decay EMA for online Teacher-Student adaptation from a converged source checkpoint.
    Smoothly updates floating-point BN running buffers to prevent strong-aug BN shock."""

    def __init__(self, model, decay=0.996):
        self.model = deepcopy(model).eval().requires_grad_(False)
        self.decay = float(decay)
        self.pairs = list(zip(self.model.parameters(), model.parameters(), strict=True))
        self.buffers = list(zip(self.model.buffers(), model.buffers(), strict=True))

    @torch.no_grad()
    def update(self, step):
        d = self.decay
        for shadow, live in self.pairs:
            shadow.mul_(d).add_(live.detach(), alpha=1.0 - d)
        for shadow, live in self.buffers:
            if shadow.is_floating_point():
                shadow.mul_(d).add_(live.detach(), alpha=1.0 - d)
            else:
                shadow.copy_(live)


class DualRateEma:
    """Asynchronous Dual-Rate EMA (DDT, ICCV 2025) partitioning YOLOv8n into:
    - Fast domain-sensitive group: early backbone stages (0..5) conv + BN (d_fast=0.990).
    - Slow semantic-stable group: deep backbone (6..9), PANet neck (10..21), Detect head (22) conv + BN (d_slow=0.999).
    Every layer's BN running buffers strictly share the same EMA decay rate as its conv weights.
    """

    def __init__(self, model, fast_decay=0.990, slow_decay=0.999):
        self.model = deepcopy(model).eval().requires_grad_(False)
        self.fast_decay = float(fast_decay)
        self.slow_decay = float(slow_decay)
        self.fast_pairs = []
        self.slow_pairs = []
        self.fast_buffers = []
        self.slow_buffers = []

        def is_fast_layer(name):
            parts = name.split(".")
            layer_idx = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else -1
            return 0 <= layer_idx <= 5

        for (name, shadow), (_, live) in zip(
            self.model.named_parameters(), model.named_parameters(), strict=True
        ):
            if is_fast_layer(name):
                self.fast_pairs.append((shadow, live))
            else:
                self.slow_pairs.append((shadow, live))

        for (name, shadow), (_, live) in zip(
            self.model.named_buffers(), model.named_buffers(), strict=True
        ):
            if is_fast_layer(name):
                self.fast_buffers.append((shadow, live))
            else:
                self.slow_buffers.append((shadow, live))

        assert len(self.fast_pairs) > 0 and len(self.slow_pairs) > 0

    @torch.no_grad()
    def update(self, step):
        d_fast = self.fast_decay
        d_slow = self.slow_decay
        for shadow, live in self.fast_pairs:
            shadow.mul_(d_fast).add_(live.detach(), alpha=1.0 - d_fast)
        for shadow, live in self.slow_pairs:
            shadow.mul_(d_slow).add_(live.detach(), alpha=1.0 - d_slow)
        for shadow, live in self.fast_buffers:
            if shadow.is_floating_point():
                shadow.mul_(d_fast).add_(live.detach(), alpha=1.0 - d_fast)
            else:
                shadow.copy_(live)
        for shadow, live in self.slow_buffers:
            if shadow.is_floating_point():
                shadow.mul_(d_slow).add_(live.detach(), alpha=1.0 - d_slow)
            else:
                shadow.copy_(live)


# ---------------------------------------------------------------------------
# 3. MGPL (ECCV 2026): Multi-Granularity Image-Level Supervision & Class-Adaptive Thresholds
# ---------------------------------------------------------------------------
class MGPLTracker:
    """Tracks per-class EMA teacher confidence distributions for class-adaptive thresholding
    and computes multi-granularity image-level supervision loss L_img."""

    def __init__(self, source_ids, base_thr=0.50, min_thr=0.35, max_thr=0.55, momentum=0.98):
        self.source_ids = tuple(source_ids)
        self.nc = len(self.source_ids)
        self.base_thr = base_thr
        self.min_thr = min_thr
        self.max_thr = max_thr
        self.momentum = momentum
        self.mu = [base_thr for _ in range(self.nc)]

    @torch.no_grad()
    def update_and_thresholds(self, teacher_decoded):
        src_idx = torch.tensor(self.source_ids, dtype=torch.long, device=teacher_decoded.device)
        cls_probs = teacher_decoded[:, 4:, :].index_select(1, src_idx)  # (B, C, 8400)
        # Image-level soft presence probability per class
        img_presence = cls_probs.amax(dim=2).float()  # (B, C)
        for c in range(self.nc):
            vals = cls_probs[:, c, :]
            active = vals[vals >= 0.20]
            if active.numel() > 0:
                batch_mu = float(active.mean().item())
                self.mu[c] = self.momentum * self.mu[c] + (1.0 - self.momentum) * batch_mu
        top_mu = max(max(self.mu), 1e-4)
        thrs = [
            float(min(self.max_thr, max(self.min_thr, self.base_thr * math.sqrt(m / top_mu))))
            for m in self.mu
        ]
        return thrs, img_presence

    def image_level_loss(self, student_scores_17, img_presence):
        # Smooth top-5 anchor logit pooling per shared class for image-level multi-granularity supervision
        src_idx = torch.tensor(self.source_ids, dtype=torch.long, device=student_scores_17.device)
        s_act = student_scores_17.index_select(1, src_idx).float()  # (B, C, 8400)
        topk_logits = s_act.topk(k=5, dim=2).values.mean(dim=2)  # (B, C)
        targets = img_presence.detach().clamp(0.0, 1.0).to(topk_logits.dtype)
        return F.binary_cross_entropy_with_logits(topk_logits, targets)
