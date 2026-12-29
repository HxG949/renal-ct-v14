"""Box or box + PointUNet prompts on one SAM image encoding per detected slice."""
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .point import PointUNet, foreground


class Segmenter:
    def __init__(self, weights, point_weights, device):
        from ultralytics.models.sam.build import build_sam_vit_b
        self.device = device
        self.model = build_sam_vit_b()
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.to(device).eval()
        self.point = None
        if point_weights:
            self.point = PointUNet()
            self.point.load_state_dict(torch.load(point_weights, map_location="cpu", weights_only=True))
            self.point.to(device).eval()

    @torch.inference_mode()
    def __call__(self, volume, detections):
        masks = np.zeros(volume.shape, dtype=bool)
        prompts = []
        h, w, depth = volume.shape
        if len(detections) != depth:
            raise ValueError("Slice count mismatch")
        # Match SAM's longest-side resize and bottom/right padding for rectangular slices.
        side = 1024
        scale = side / max(h, w)
        rh, rw = max(1, round(h*scale)), max(1, round(w*scale))
        xy = torch.tensor([rw/w, rh/h], device=self.device, dtype=torch.float32)
        for z, boxes in enumerate(detections):
            if not boxes:
                continue
            hu = volume[:, :, z].astype("f")
            gray = np.rint(np.clip((hu+200)/500, 0, 1)*255).astype("uint8")
            scan = Image.fromarray(gray).resize((rw, rh), Image.Resampling.BILINEAR)
            frame = torch.tensor(np.array(scan), device=self.device, dtype=torch.float32)[None]
            frame = (frame-self.model.pixel_mean)/self.model.pixel_std
            features = self.model.image_encoder(F.pad(frame[None], (0, side-rw, 0, side-rh)))
            prompt_ct = np.rint(np.clip((hu+160)/400, 0, 1)*255).astype("uint8")
            for row in boxes:
                box = row[:4]
                p = foreground(self.point, prompt_ct, box, self.device) if self.point is not None else None
                bbox = torch.tensor([box], device=self.device, dtype=torch.float32) * xy.repeat(2)
                points = None
                if p is not None:
                    points = (torch.tensor([[p]], device=self.device, dtype=torch.float32)*xy,
                              torch.ones((1, 1), device=self.device, dtype=torch.int64))
                sparse, dense = self.model.prompt_encoder(points=points, boxes=bbox, masks=None)
                logits, quality = self.model.mask_decoder(
                    image_embeddings=features, image_pe=self.model.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense, multimask_output=False)
                up = F.interpolate(logits, (side, side), mode="bilinear", align_corners=False)
                native = F.interpolate(up[:, :, :rh, :rw], (h, w), mode="bilinear", align_corners=False)
                if not torch.isfinite(native).all():
                    raise ValueError("Non-finite SAM mask")
                masks[:, :, z] |= (native[0, 0] > 0).cpu().numpy()
                prompts.append(dict(z=z, xyxy=box, point=p, score=row[4], sam_quality=quality.item()))
        return masks, prompts
