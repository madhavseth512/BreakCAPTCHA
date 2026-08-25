"""
Cross-generator CAPTCHA renderers for out-of-distribution evaluation.

The training set comes from exactly one renderer (`captcha.image.ImageCaptcha`
with its bundled DroidSansMono.ttf). That makes the headline 97% an
*in-distribution* number: it says how well the model learned this one library,
not how well it reads CAPTCHAs. These generators exist to put a number on that
gap by rendering the same kind of label through progressively less familiar
software.

Ordered by expected distance from the training distribution:

    captcha_baseline    identical to training — the control. Anything other than
                        ~97% here means the harness itself is wrong.
    captcha_fonts       same library, different typefaces and sizes. Isolates
                        *font* shift from *renderer* shift.
    securimage_style    a reimplementation of the distortion model used by
                        Securimage (PHP), which real sites deploy: sine-wave
                        warp, a line struck through the glyphs, coloured
                        background. Different renderer, familiar geometry.
    claptcha            a different real PyPI package (PIL-based, arc noise).
    svg_captcha         a different real *npm* package, widely deployed in
                        Express backends. Vector glyphs rasterised by Chrome —
                        about as far from the training renderer as this gets.

Every renderer emits a 200x80 RGB PNG. Holding geometry fixed is deliberate:
preprocessing resizes to 200x32 regardless, and fixing the source size keeps the
experiment about *rendering style* rather than aspect-ratio handling.

svg_captcha is produced by `render_svg_captcha.mjs` (Node + headless Chrome) and
is handled as a batch, not per-image; see build_sets.py.
"""

import os
import math
import random
import string

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

CHARACTER_SET = string.ascii_uppercase + string.digits
IMAGE_WIDTH = 200
IMAGE_HEIGHT = 80

# System fonts used for the font-shift generator. Chosen to be visually distinct
# from the bundled DroidSansMono the model trained on.
_FONT_CANDIDATES = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/times.ttf",
    "C:/Windows/Fonts/verdana.ttf",
    "C:/Windows/Fonts/georgia.ttf",
    "C:/Windows/Fonts/trebuc.ttf",
    "C:/Windows/Fonts/cour.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
    "C:/Windows/Fonts/calibri.ttf",
]


def available_fonts():
    """The subset of _FONT_CANDIDATES actually present on this machine."""
    return [f for f in _FONT_CANDIDATES if os.path.exists(f)]


def random_text(rng, length=4):
    return "".join(rng.choice(CHARACTER_SET) for _ in range(length))


# Pixels of canvas per character. 4 chars * 50 = 200, so a 4-character CAPTCHA
# renders at exactly the original 200x80 and the OOD control stays comparable.
PIXELS_PER_CHAR = IMAGE_WIDTH // 4


def width_for(text):
    """Canvas width for a label of this length.

    A fixed 200px canvas fits four glyphs. At seven or eight the glyphs run off
    the right edge and are silently clipped — the file still claims an 8-char
    label while the image only shows five, which would train the model to
    predict characters that are not there. (Caught by gate 1, the preprocessed
    sample check.) Real CAPTCHA software widens the image with the code length;
    so does this. Preprocessing resizes everything to 200x32 afterwards, so the
    model input is unchanged either way.
    """
    return max(IMAGE_WIDTH, PIXELS_PER_CHAR * len(text))


# --------------------------------------------------------------------------
# 1. captcha_baseline — the control. Same call the training data used.
# --------------------------------------------------------------------------
class CaptchaBaseline:
    name = "captcha_baseline"
    description = "captcha.ImageCaptcha, bundled font (identical to training data)"
    is_control = True

    def __init__(self):
        from captcha.image import ImageCaptcha
        self._ImageCaptcha = ImageCaptcha
        self._by_width = {}

    def _gen_for(self, text):
        w = width_for(text)
        if w not in self._by_width:
            self._by_width[w] = self._ImageCaptcha(width=w, height=IMAGE_HEIGHT)
        return self._by_width[w]

    def render(self, text, path, rng):
        self._gen_for(text).write(text, path)


# --------------------------------------------------------------------------
# 2. captcha_fonts — same renderer, unfamiliar typefaces.
# --------------------------------------------------------------------------
class CaptchaFonts:
    name = "captcha_fonts"
    description = "captcha.ImageCaptcha with system fonts (font shift, same renderer)"
    is_control = False

    def __init__(self):
        from captcha.image import ImageCaptcha
        fonts = available_fonts()
        if not fonts:
            raise RuntimeError("No system fonts found for captcha_fonts generator.")
        self._ImageCaptcha = ImageCaptcha
        self._fonts = fonts
        self._by_width = {}

    def _gen_for(self, text):
        w = width_for(text)
        if w not in self._by_width:
            self._by_width[w] = self._ImageCaptcha(
                width=w, height=IMAGE_HEIGHT,
                fonts=self._fonts, font_sizes=(42, 50, 56),
            )
        return self._by_width[w]

    def render(self, text, path, rng):
        self._gen_for(text).write(text, path)


# --------------------------------------------------------------------------
# 3. securimage_style — Securimage's distortion model, reimplemented.
# --------------------------------------------------------------------------
class SecurimageStyle:
    """Securimage (PHP) is one of the most widely deployed self-hosted CAPTCHAs.

    Its visual signature is a sine-wave warp of the whole canvas, a stroke drawn
    through the text, and per-character rotation on a light coloured ground.
    PHP is not available here, so the *distortion model* is reproduced with PIL
    rather than the library itself. Labelled a "style" for that reason: it is a
    faithful imitation of the geometry, not the original renderer's rasteriser.
    """

    name = "securimage_style"
    description = "Securimage-style sine warp + strike-through line + per-char rotation"
    is_control = False

    def __init__(self):
        fonts = available_fonts()
        if not fonts:
            raise RuntimeError("No system fonts found for securimage_style generator.")
        self._fonts = fonts

    def render(self, text, path, rng):
        # Oversample horizontally, warp, then downsample: keeps the warp smooth.
        w, h = width_for(text), IMAGE_HEIGHT
        bg = (rng.randint(230, 255), rng.randint(230, 255), rng.randint(230, 255))
        img = Image.new("RGB", (w, h), bg)

        font_path = rng.choice(self._fonts)
        font = ImageFont.truetype(font_path, rng.randint(40, 52))

        # Draw each glyph on its own layer so it can be rotated independently.
        x = rng.randint(8, 20)
        for ch in text:
            layer = Image.new("RGBA", (70, 70), (0, 0, 0, 0))
            ImageDraw.Draw(layer).text(
                (10, 5), ch, font=font,
                fill=(rng.randint(0, 90), rng.randint(0, 90), rng.randint(0, 90), 255),
            )
            layer = layer.rotate(rng.uniform(-28, 28), resample=Image.BICUBIC, expand=False)
            img.paste(layer, (x, rng.randint(2, 16)), layer)
            x += rng.randint(36, 46)

        # Securimage's signature line through the text.
        draw = ImageDraw.Draw(img)
        line_col = (rng.randint(0, 120), rng.randint(0, 120), rng.randint(0, 120))
        y0, y1 = rng.randint(25, 55), rng.randint(25, 55)
        draw.line([(0, y0), (w, y1)], fill=line_col, width=rng.randint(1, 3))

        # Sine-wave warp: each column is shifted vertically by a sine of its x.
        # Vectorised with numpy rather than a per-pixel Python loop — at
        # 200x80 that loop was 16,000 interpreter round-trips per image and
        # dominated dataset generation time.
        amp = rng.uniform(2.5, 6.0)
        period = rng.uniform(45, 90)
        phase = rng.uniform(0, math.pi * 2)

        arr = np.asarray(img)                                   # (h, w, 3)
        cols = np.arange(w)
        shift = (amp * np.sin(2 * np.pi * cols / period + phase)).astype(int)  # (w,)

        rows = np.arange(h)[:, None]                            # (h, 1)
        src_rows = rows + shift[None, :]                        # (h, w)
        valid = (src_rows >= 0) & (src_rows < h)

        out = np.empty_like(arr)
        out[:] = np.array(bg, dtype=arr.dtype)
        clipped = np.clip(src_rows, 0, h - 1)
        gathered = arr[clipped, cols[None, :]]                  # (h, w, 3)
        out[valid] = gathered[valid]

        warped = Image.fromarray(out).filter(ImageFilter.SMOOTH)
        warped.save(path)


# --------------------------------------------------------------------------
# 4. claptcha — a different real PyPI package.
# --------------------------------------------------------------------------
def _patch_pillow_getsize():
    """claptcha calls ImageFont.getsize(), removed in Pillow 10.

    Pillow's own migration note maps `font.getsize(t)` to `font.getbbox(t)[2:]`
    — the old call measured from the origin, so (right, bottom) is the
    equivalent pair. Shimmed here rather than pinning Pillow back below 10,
    which the rest of the project has no reason to do.
    """
    if hasattr(ImageFont.FreeTypeFont, "getsize"):
        return

    def getsize(self, text, *args, **kwargs):
        return self.getbbox(text, *args, **kwargs)[2:]

    ImageFont.FreeTypeFont.getsize = getsize


class ClaptchaGen:
    name = "claptcha"
    description = "claptcha PyPI package (PIL renderer, arc/line noise, resample warp)"
    is_control = False

    def __init__(self):
        _patch_pillow_getsize()
        from claptcha import Claptcha  # noqa: F401  (import check)
        fonts = available_fonts()
        if not fonts:
            raise RuntimeError("No system fonts found for claptcha generator.")
        self._fonts = fonts

    def render(self, text, path, rng):
        from claptcha import Claptcha
        c = Claptcha(
            text, rng.choice(self._fonts),
            (width_for(text), IMAGE_HEIGHT),
            resample=Image.BICUBIC, noise=rng.uniform(0.25, 0.55),
        )
        c.write(path)


# --------------------------------------------------------------------------
# Registry. svg_captcha is intentionally absent: it is a Node batch job.
# --------------------------------------------------------------------------
_PY_GENERATORS = [CaptchaBaseline, CaptchaFonts, SecurimageStyle, ClaptchaGen]

PY_GENERATOR_NAMES = [g.name for g in _PY_GENERATORS]
NODE_GENERATOR_NAMES = ["svg_captcha"]
ALL_GENERATOR_NAMES = PY_GENERATOR_NAMES + NODE_GENERATOR_NAMES

GENERATOR_DESCRIPTIONS = {
    **{g.name: g.description for g in _PY_GENERATORS},
    "svg_captcha": "svg-captcha npm package (vector glyphs, rasterised by Chrome)",
}


def build_generator(name):
    for g in _PY_GENERATORS:
        if g.name == name:
            return g()
    raise KeyError(f"Unknown Python generator: {name!r}. Known: {PY_GENERATOR_NAMES}")
