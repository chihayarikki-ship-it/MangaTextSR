"""图片边界与透明背景转换，供容器解码和直接推理共同使用。"""
from __future__ import annotations
import io
import zlib

from PIL import Image, ImageChops

from . import config


def fast_png(image: Image.Image) -> bytes:
    options = {"compress_level": config.CACHE_PNG_COMPRESS_LEVEL}
    if image.mode == "L":
        options["compress_type"] = zlib.Z_RLE
    with io.BytesIO() as buffer:
        image.save(buffer, format="PNG", optimize=False, **options)
        return buffer.getvalue()


def is_gray(image: Image.Image) -> bool:
    if image.mode == "L":
        return True
    if image.mode != "RGB":
        return False
    red, green, blue = image.split()
    return (ImageChops.difference(red, green).getbbox() is None
            and ImageChops.difference(green, blue).getbbox() is None)


def check_decode_size(size: tuple[int, int]) -> None:
    width, height = size
    if width < 1 or height < 1:
        raise ValueError(f"图片尺寸无效：{width}×{height}")
    if width * height > config.MAX_DECODE_PIXELS or max(size) > config.MAX_DECODE_SIDE:
        raise ValueError(
            f"图片尺寸 {width}×{height} 超出解码内存预算"
            f"（最多 {config.MAX_DECODE_PIXELS:,} 像素，单边 {config.MAX_DECODE_SIDE}）"
        )


def check_enhance_size(size: tuple[int, int], text_enable: bool = True) -> None:
    check_decode_size(size)
    width, height = size
    if width * height > config.MAX_ENHANCE_PIXELS or max(size) > config.MAX_ENHANCE_SIDE:
        raise ValueError(
            f"原图尺寸 {width}×{height} 超出增强内存预算"
            f"（最多 {config.MAX_ENHANCE_PIXELS:,} 像素，单边 {config.MAX_ENHANCE_SIDE}）；"
            "请先缩小页面或将长图分页"
        )
    if text_enable:
        # 与检测器的 min-side + 32 像素对齐相同；极窄页不能无限上采样。
        ratio = max(1.0, config.DET_MIN_SIDE / min(size))
        det_width = max(32, round(int(width * ratio) / 32) * 32)
        det_height = max(32, round(int(height * ratio) / 32) * 32)
        if det_width * det_height > config.MAX_DETECT_PIXELS or max(det_width, det_height) > config.MAX_DETECT_SIDE:
            raise ValueError(
                f"原图尺寸 {width}×{height} 会使文字检测放大到 {det_width}×{det_height}，"
                "超出检测内存预算；请先将长图分页"
            )


def check_output_size(size: tuple[int, int], scale: int) -> None:
    if scale not in (2, 4):
        raise ValueError("输出尺度只支持 2 倍或 4 倍")
    check_decode_size((size[0] * scale, size[1] * scale))


def flatten_alpha(image: Image.Image) -> Image.Image:
    """将 alpha/透明色键合成到白色纸张背景，其他灰阶和 RGB 像素保持不变。"""
    if "A" in image.getbands() or "transparency" in image.info or image.mode in ("RGBa", "La"):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    if image.mode in ("L", "RGB"):
        return image
    return image.convert("RGB")
