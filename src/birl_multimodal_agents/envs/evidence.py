import math

from PIL import Image

from birl_multimodal_agents.data.schema import (
    EvidenceObservation,
    VStarExample,
)
from birl_multimodal_agents.envs.config import EvidenceConfig

BBoxXYXY = tuple[int, int, int, int]

RESAMPLING_METHODS: dict[str, Image.Resampling] = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}


def resize_to_max_side(
    image: Image.Image,
    max_side: int | None,
    resampling: Image.Resampling,
) -> Image.Image:
    """Downsample an image while preserving its aspect ratio.

    The image is copied unchanged when no maximum is configured or when it is
    already within the requested size. Small images are never upscaled.
    """
    if max_side is not None and max_side <= 0:
        raise ValueError("max_side must be positive or None")

    if max_side is None or max(image.size) <= max_side:
        return image.copy()

    scale = max_side / max(image.size)
    new_size = (
        max(1, round(image.width * scale)),
        max(1, round(image.height * scale)),
    )

    return image.resize(new_size, resampling)


def shift_box_inside_image(
    box: tuple[float, float, float, float],
    image_size: tuple[int, int],
) -> BBoxXYXY:
    """Shift a crop inside an image while preserving its requested size."""
    image_width, image_height = image_size
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")

    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        raise ValueError("box must have positive width and height")

    def shift_interval(start: float, end: float, limit: int) -> tuple[int, int]:
        integer_start = math.floor(start)
        integer_end = math.ceil(end)
        requested_size = max(1, integer_end - integer_start)

        if requested_size >= limit:
            return 0, limit

        shifted_start = min(max(integer_start, 0), limit - requested_size)
        return shifted_start, shifted_start + requested_size

    crop_x1, crop_x2 = shift_interval(x1, x2, image_width)
    crop_y1, crop_y2 = shift_interval(y1, y2, image_height)
    return crop_x1, crop_y1, crop_x2, crop_y2


class EvidenceProvider:
    def __init__(self, config: EvidenceConfig) -> None:
        self.config = config

        try:
            self.resampling = RESAMPLING_METHODS[config.interpolation]
        except KeyError as error:
            raise ValueError(
                f"Unsupported interpolation method: {config.interpolation!r}"
            ) from error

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
        downsampled = resize_to_max_side(
            image=image,
            max_side=self.config.level0.max_side,
            resampling=self.resampling,
        )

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
            transform_version=self.config.version,
        )

    def _make_target_observation(
        self,
        example: VStarExample,
        image: Image.Image,
        level: int,
        context_scale: float,
        max_side: int | None,
    ) -> EvidenceObservation:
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

        # 3. Shift the crop inside the image without discarding edge context.
        crop_xyxy = shift_box_inside_image(
            box=(exp_x1, exp_y1, exp_x2, exp_y2),
            image_size=(img_w, img_h),
        )

        # 4. Crop and optionally resize the image
        cropped = resize_to_max_side(
            image=image.crop(crop_xyxy),
            max_side=max_side,
            resampling=self.resampling,
        )

        return EvidenceObservation(
            sample_id=example.sample_id,
            level=level,
            image=cropped,
            crop_xyxy=crop_xyxy,
            original_size=image.size,
            transform_version=self.config.version,
        )
