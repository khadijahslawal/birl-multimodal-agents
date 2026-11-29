from dataclasses import dataclass

from PIL import Image 
import math


from birl_multimodal_agents.envs.config import EvidenceConfig
# envs/evidence.py
from birl_multimodal_agents.data.schema import (
    EvidenceObservation,
    VStarExample,
)
from birl_multimodal_agents.envs.config import EvidenceConfig

BBoxXYXY = tuple[int, int, int, int]

class EvidenceProvider:
    def __init__(self, config: EvidenceConfig) -> None:
        self.config = config

    def make_observation(self, example: VStarExample, level: int) -> EvidenceObservation:
        image = Image.open(example.image_path).convert("RGB")

        if level == 0:
            return self._make_level0(example, image)

        if level == 1:
            return self._make_target_observation(
                example=example,
                image=image,
                level=1,
                context_scale=self.config.level1.context_scale,
                max_side=self.config.level1.max_side,
            )

        if level == 2:
            return self._make_target_observation(
                example=example,
                image=image,
                level=2,
                context_scale=self.config.level2.context_scale,
                max_side=self.config.level2.max_side,
            )

        raise ValueError(f"Unknown evidence level: {level}")

    def _make_level0(self, example: VStarExample, image: Image.Image) -> EvidenceObservation:

        img_w, img_h = image.size
        max_side = self.config.level0.max_side

        # Keep the original image if no limit is configured.
        if max_side is None:
            downsampled = image.copy()

        # Downsample only; not enlarging small images
        elif max(image.size) > max_side:
            scale = max_side / max(image.size)

            new_size = (
                max(1, round(img_w * scale)),
                max(1, round(img_h * scale))
            )

            downsampled = image.resize(
                new_size, 
                Image.Resampling.BICUBIC, #starting point; we should make this passable
            )
        else:
            downsampled = image.copy()

        return EvidenceObservation(
            sample_id=example.sample_id,
            level=0,
            image=downsampled,
            crop_xyxy=(
                0,
                0,
                img_w,
                img_h,
            ),
            original_size=image.size,
            transform_version=self.config.version
        )
        

    def _make_target_observation(self, example: VStarExample, image: Image.Image, level: int, context_scale: float, max_side: int| None) -> EvidenceObservation:
        if not example.bboxes_xy_wh:
            raise ValueError("example.bboxes_xy_wh cannot be empty")

        img_w, img_h = image.size

        # 1. Compute the union of example.bboxes_xywh -> (x1, y1, x2, y2)
        x1 = min(x for x, y, w, h in example.bboxes_xy_wh)
        y1 = min(y for x, y, w, h in example.bboxes_xy_wh)
        x2 = max(x + w for x, y, w, h in example.bboxes_xy_wh)
        y2 = max(y + h for x, y, w, h in example.bboxes_xy_wh)

        # 2. Expand the union by context_scale around its center
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        new_w = (x2 - x1) * context_scale
        new_h = (y2 - y1) * context_scale

        exp_x1 = cx - new_w / 2.0
        exp_y1 = cy - new_h / 2.0
        exp_x2 = cx + new_w / 2.0
        exp_y2 = cy + new_h / 2.0

        # 3. Clamp the crop to the image boundaries (and ensure valid non-zero box)
        crop_x1 = max(0, min(img_w - 1, int(math.floor(exp_x1))))
        crop_y1 = max(0, min(img_h - 1, int(math.floor(exp_y1))))
        crop_x2 = max(crop_x1 + 1, min(img_w, int(math.ceil(exp_x2))))
        crop_y2 = max(crop_y1 + 1, min(img_h, int(math.ceil(exp_y2))))

        crop_xyxy: BBoxXYXY = (crop_x1, crop_y1, crop_x2, crop_y2)

        # 4. Crop and optionally resize the image
        cropped = image.crop(crop_xyxy)
        if max_side is not None and max(cropped.size) > max_side:
            scale = max_side / max(cropped.size)
            new_size = (
                max(1, round(cropped.width * scale)),
                max(1, round(cropped.height * scale)),
            )
            cropped = cropped.resize(new_size, Image.Resampling.BICUBIC)

        return EvidenceObservation(
            sample_id=example.sample_id,
            level=level,
            image=cropped,
            crop_xyxy=crop_xyxy,
            original_size=image.size,
            transform_version=self.config.version,
        )