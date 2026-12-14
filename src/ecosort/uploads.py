"""Decode user-uploaded images before they reach the model."""

from PIL import Image, ImageOps

MAX_PIXELS = 20_000_000


def load_uploaded_image(upload) -> Image.Image:
    """Return an RGB image, or raise ValueError for an unsuitable upload."""
    try:
        upload.seek(0)
        with Image.open(upload, formats=["JPEG", "PNG", "WEBP"]) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Image is too large. Please upload a smaller photo.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except Image.DecompressionBombError as exc:
        raise ValueError("Image is too large. Please upload a smaller photo.") from exc
    except (OSError, SyntaxError) as exc:
        raise ValueError("Could not read this image. Try a valid JPEG, PNG, or WebP photo.") from exc
