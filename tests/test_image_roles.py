import numpy as np
from PIL import Image, ImageDraw

from surgir_kb.image_processing.roles import classify_role


def _photo_like(w=600, h=300):
    x = np.linspace(80, 200, w)[None, :].repeat(h, 0)
    a = np.full((h, w, 3), 255, np.float32)
    a[100:200, 50:550] = np.stack([x[100:200, 50:550]] * 3, -1)
    a[100:200, 50:550] += np.random.default_rng(0).normal(0, 3, (100, 500, 1))   # sensor noise of a real photo
    return Image.fromarray(np.clip(a, 0, 255).astype("uint8"))


def _line_art(w=600, h=300):
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    d.line([(50, 150), (550, 150)], fill="black", width=2)
    d.ellipse([60, 120, 120, 180], outline="black", width=2)
    return im


def test_photo_vs_illustration():
    assert classify_role(_photo_like(), {})[0] == "global_photo"
    assert classify_role(_line_art(), {})[0] == "global_illustration"


def test_kls_hints_and_banner():
    assert classify_role(_line_art(), {"hint": "_n_100"})[0] == "part_illustration"
    banner = Image.new("RGB", (400, 400), (40, 120, 230))
    assert classify_role(banner, {})[0] == "unrelated"


def test_cropped_object_is_part():
    im = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(im).rectangle([0, 100, 399, 200], fill=(120, 120, 120))
    assert classify_role(im, {})[0].startswith("part_")
