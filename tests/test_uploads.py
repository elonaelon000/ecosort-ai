from io import BytesIO

import pytest
from PIL import Image

from src.ecosort import uploads


@pytest.mark.parametrize("format_name", ["JPEG", "PNG", "WEBP"])
def test_supported_uploads(format_name):
    data = BytesIO()
    Image.new("RGB", (16, 12), "green").save(data, format=format_name)
    result = uploads.load_uploaded_image(data)
    assert result.mode == "RGB"
    assert result.size == (16, 12)


def test_corrupt_upload():
    with pytest.raises(ValueError, match="Could not read"):
        uploads.load_uploaded_image(BytesIO(b"not an image"))


def test_unsupported_format():
    data = BytesIO()
    Image.new("RGB", (8, 8)).save(data, format="GIF")
    with pytest.raises(ValueError, match="Could not read"):
        uploads.load_uploaded_image(data)


def test_oversized_upload(monkeypatch):
    monkeypatch.setattr(uploads, "MAX_PIXELS", 100)
    data = BytesIO()
    Image.new("RGB", (11, 10)).save(data, format="PNG")
    with pytest.raises(ValueError, match="too large"):
        uploads.load_uploaded_image(data)


def test_exif_orientation():
    data = BytesIO()
    image = Image.new("RGB", (8, 12))
    exif = image.getexif()
    exif[274] = 6
    image.save(data, format="JPEG", exif=exif)
    assert uploads.load_uploaded_image(data).size == (12, 8)
