"""Detector contract, CT tiling, optional test-time augmentation and cross-slice filtering."""
from dataclasses import dataclass
import math
from typing import Protocol

import cv2
import numpy as np


@dataclass(frozen=True)
class Profile:
    layout: str
    channels: str
    window: list[float]
    class_id: int
    image_size: int
    tile: int
    stride: int
    batch: int
    confidence: float
    nms_iou: float
    merge_iou: float
    max_det: int
    tta_gate: float
    tta_size: int
    filter_tracks: bool
    link_iou: float
    max_gap: int
    min_track: int
    small_side: int
    refine_mm: float
    label_id: int

    def __post_init__(self):
        if self.layout not in ("native", "ras_xy") or self.channels not in ("neighbors", "repeat"):
            raise ValueError("Unsupported image layout or channel encoding")
        low, high = self.window
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            raise ValueError("Expected a finite increasing HU window")
        for name, value in vars(self).items():
            if self.__annotations__[name] is int and (type(value) is not int or value < 0):
                raise ValueError(name)
        if type(self.filter_tracks) is not bool or not math.isfinite(self.refine_mm) or self.refine_mm < 0:
            raise ValueError("Invalid track or refinement options")
        if not all(0 <= p <= 1 for p in (self.nms_iou, self.merge_iou, self.tta_gate,
                                         self.confidence, self.link_iou)):
            raise ValueError("Thresholds must be in [0,1]")
        if not self.confidence or not self.link_iou or not self.merge_iou:
            raise ValueError("Positive score and overlap thresholds required")
        if not min(self.batch, self.min_track, self.max_det, self.label_id):
            raise ValueError("Positive batch, track length, max_det and label_id required")
        if any(n < 32 or n % 32 for n in (self.image_size, self.tta_size)):
            raise ValueError("Model sizes must be positive multiples of 32")
        if (self.tile, self.stride) != (0, 0) and not 0 < self.stride <= self.tile:
            raise ValueError("Use 0/0 for full slices or 0 < stride <= tile")


class Detector(Protocol):
    def predict(self, batch: np.ndarray) -> list[list[list[float]]]:
        """Float32 NCHW, channel order per profile, in [0,1]. Return x1,y1,x2,y2,score per target."""
        ...


class UltralyticsDetector:
    def __init__(self, weights, profile, device):
        from ultralytics import YOLO
        if weights.suffix.lower() != ".pt" or not weights.is_file():
            raise ValueError("Provide an existing trusted Ultralytics detection .pt file")
        self.model = YOLO(str(weights))
        self.cfg, self.device = profile, device
        if self.model.task != "detect":
            raise ValueError("Expected a box detection checkpoint")
        if profile.class_id not in self.model.names:
            raise ValueError(f"Unknown target class. Available classes: {self.model.names}")
        self.target = self.model.names[profile.class_id]
        first = next(m for m in self.model.model.modules() if hasattr(m, "in_channels"))
        if first.in_channels != 3:
            raise ValueError("This adapter expects a three-channel detection model")

    def predict(self, batch):
        import torch
        c = self.cfg
        results = self.model.predict(source=torch.from_numpy(batch), imgsz=batch.shape[-1],
                                     device=self.device, conf=c.confidence, iou=c.nms_iou,
                                     max_det=c.max_det, classes=[c.class_id], verbose=False,
                                     save=False, augment=False)
        return [r.boxes.data[:, :5].detach().cpu().tolist() for r in results]


def starts(length, tile, step):
    end = max(length - tile, 0)
    return sorted(set(range(0, end + 1, step)) | {end})


def windows(shape, cfg, extra=False):
    h, w = shape[:2]
    if not cfg.tile:
        return [] if extra else [(0, 0, max(h, w))]
    def grid(step):
        return [(x, y, cfg.tile) for y in starts(h, cfg.tile, step)
                for x in starts(w, cfg.tile, step)]
    base = grid(cfg.stride)
    if not extra:
        return base
    existing = set(base)
    return [p for p in grid(max(1, cfg.stride // 2)) if p not in existing]


def iou(a, b):
    x1, y1, x2, y2 = a[:4]
    u1, v1, u2, v2 = b[:4]
    area = max(0, min(x2, u2)-max(x1, u1)) * max(0, min(y2, v2)-max(y1, v1))
    return area / ((x2-x1)*(y2-y1) + (u2-u1)*(v2-v1) - area)


def merge(boxes, threshold):
    kept = []
    for b in sorted(boxes, key=lambda item: -item[4]):
        if all(iou(b, prev) <= threshold for prev in kept):
            kept.append(b)
    return kept


def scan(image, grid, size, flip, detector, cfg):
    h, w = image.shape[:2]
    candidates = []
    for offset in range(0, len(grid), cfg.batch):
        transforms, tiles = [], []
        for x, y, edge in grid[offset:offset+cfg.batch]:
            part = image[y:y+edge, x:x+edge]
            dh, dw = edge - part.shape[0], edge - part.shape[1]
            top, left = dh//2, dw//2
            padded = cv2.copyMakeBorder(part, top, dh-top, left, dw-left, cv2.BORDER_CONSTANT,
                                        value=(114, 114, 114))
            tile = cv2.resize(padded, (cfg.image_size, cfg.image_size),
                              interpolation=cv2.INTER_NEAREST if cfg.tile else cv2.INTER_LINEAR)
            if size != cfg.image_size:
                tile = cv2.resize(tile, (size, size), interpolation=cv2.INTER_LINEAR)
            tiles.append(tile[:, ::-1] if flip else tile)
            transforms.append((x-left, y-top, edge/size))
        batch = np.ascontiguousarray(np.stack(tiles).transpose(0, 3, 1, 2), dtype=np.float32) / 255
        for (x, y, scale), boxes in zip(transforms, detector.predict(batch), strict=True):
            for row in boxes:
                a, b, u, v, score = map(float, row)
                if not all(map(math.isfinite, (a, b, u, v, score))) or not 0 <= score <= 1:
                    raise ValueError("Invalid detector output")
                if score < cfg.confidence:
                    continue
                if flip:
                    a, u = size-u, size-a
                a, u = [max(0, min(w, x + scale * min(size, max(0, q)))) for q in (a, u)]
                b, v = [max(0, min(h, y + scale * min(size, max(0, q)))) for q in (b, v)]
                if a < u and b < v:
                    candidates.append([a, b, u, v, score])
    return candidates


def track_ids(slices, cfg, final):
    """One-to-one links, preferring nearby slices and then highest overlap."""
    nodes = {(z, j): b for z, items in enumerate(slices) for j, b in enumerate(items)}
    previous, following = {}, {}
    for distance in range(1, cfg.max_gap+2):
        pairs = []
        for k, a in nodes.items():
            dest_z = k[0]+distance
            if k in following or dest_z >= len(slices):
                continue
            for j, b in enumerate(slices[dest_z]):
                target = (dest_z, j)
                overlap = iou(a, b)
                if target not in previous and overlap >= cfg.link_iou:
                    pairs.append((-overlap, k, target))
        for _, k, target in sorted(pairs):
            if k not in following and target not in previous:
                following[k], previous[target] = target, k
    keep = set()
    for start in nodes:
        if start in previous:
            continue
        chain = [start]
        while chain[-1] in following:
            chain.append(following[chain[-1]])
        small = [(b[2]-b[0])*(b[3]-b[1]) < cfg.small_side**2 for b in (nodes[k] for k in chain)]
        if final:
            accepted = len(chain) >= cfg.min_track or (len(chain) >= 2 and all(small))
        else:
            accepted = len(chain) >= 3 or any(small)
        if accepted:
            keep.update(chain)
    return keep


def filter_slices(base, enhanced, cfg):
    if not cfg.filter_tracks:
        return enhanced, enhanced
    stable = track_ids(base, cfg, False)
    first = []
    for z, items in enumerate(enhanced):
        near = [b for i in (z-1, z+1) if 0 <= i < len(base) for b in base[i]]
        chosen = [b for j, b in enumerate(items) if (z, j) in stable or
                  (j >= len(base[z]) and any(iou(b, other) >= cfg.link_iou for other in near))]
        first.append(sorted(chosen, key=lambda b: -b[4]))
    keep = track_ids(first, cfg, True)
    return first, [[b for j, b in enumerate(items) if (z, j) in keep] for z, items in enumerate(first)]


def detect(volume, detector, cfg):
    lo, hi = cfg.window
    grid = windows(volume.shape[:2], cfg)
    extra = windows(volume.shape[:2], cfg, extra=True)
    base, augmented, checked = [], [], []
    for z in range(volume.shape[2]):
        indices = ([max(0, z-1), z, min(volume.shape[2]-1, z+1)]
                   if cfg.channels == "neighbors" else [z]*3)
        planes = np.stack([volume[:, :, k] for k in indices], axis=-1).astype("f")
        image = np.rint(np.clip((planes-lo)/(hi-lo), 0, 1)*255).astype("uint8")
        first = merge(scan(image, grid, cfg.image_size, False, detector, cfg), cfg.merge_iou)
        base.append(first)
        second = first.copy()
        if max((b[4] for b in first), default=0) < cfg.tta_gate:
            checked.append(z)
            more = scan(image, grid+extra, cfg.image_size, True, detector, cfg)
            more += scan(image, grid, cfg.tta_size, False, detector, cfg)
            for b in merge(more, cfg.merge_iou):
                if all(iou(b, p) <= cfg.merge_iou for p in first):
                    second.append(b)
                    break
        augmented.append(second)
    supported, final = filter_slices(base, augmented, cfg)
    return {"first": base, "tta": augmented, "supported": supported, "final": final}, checked
