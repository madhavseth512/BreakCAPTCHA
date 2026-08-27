"""
CAPTCHA renderers, shared by training and by out-of-distribution evaluation.

This registry is the single catalogue of renderers in the project. `data/
generate_captchas.py` draws training images from it and `benchmark/
evaluate_ood.py` scores against it, so the two can never disagree about what a
given generator is.

Which renderers are trained on and which are held out is NOT decided here -- it
is a flag on generate_captchas.py, and the resulting split is recorded in
data/processed/dataset_info.json so the benchmark reports it from fact rather
than from memory. See benchmark/results/ood_results.md for the current split.

The renderers, roughly by distance from a conventional CAPTCHA library:

    captcha_baseline    captcha.ImageCaptcha with its bundled DroidSansMono.
                        This is what the project originally trained on, and the
                        cross-generator benchmark showed a model trained on it
                        alone scored 95.67% here and 0-28% on everything else --
                        it had learned the font, not character shapes.
    captcha_fonts       same library, system typefaces, library-default sizes.
                        Differs in TYPEFACE ONLY, which is what made it the
                        sharpest measurement of the original failure.
    securimage_style    the distortion model of Securimage (PHP), which real
                        sites deploy: sine warp, a line struck through the
                        glyphs, per-character rotation. PHP is unavailable here,
                        so this imitates the geometry, not the rasteriser --
                        hence "style".
    claptcha            a different real PyPI package (PIL, arc/line noise).
    domain_random       not an imitation of any product. Randomizes font (313
                        validated system fonts), size, rotation, spacing,
                        colour, warp, noise and blur on EVERY image, so no two
                        samples share a style. Exists to make style unlearnable
                        rather than to add one more style to memorise.
    svg_captcha         a real npm package used in Express backends. Vector
                        glyphs rasterised by Chrome, so stroke weight and
                        anti-aliasing are unlike anything PIL produces.

Canvas width scales at 50px per character (PIXELS_PER_CHAR), so a 4-character
label still renders at exactly 200x80 and older comparisons stay valid, while
longer labels are not clipped. Preprocessing resizes everything to 200x32
afterwards, so the model input is the same either way.

svg_captcha is produced by `render_svg_captcha.mjs` (Node + headless Chrome) and
is handled as a batch, not per-image; see build_sets.py.
"""

import os
import glob
import math
import random
import string

import cv2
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
# 5. domain_random — the anti-memorisation generator.
# --------------------------------------------------------------------------
_VALID_FONT_CACHE = None


def _font_renders_alphanumerics(path):
    """True if this font draws distinct, reasonably-sized Latin alphanumerics.

    Windows ships symbol fonts (Wingdings, Marlett) and fonts with no Latin
    coverage, which render either nothing or the same 'tofu' box for every
    character. Training on those would mean labels that do not match the
    pixels -- the same class of silent corruption gate 1 caught with clipping,
    so it is checked here rather than discovered later.
    """
    # Rendering can fail well after the font loads cleanly (PIL raises
    # "invalid reference" on some malformed Windows fonts), so the draw calls
    # are inside the guard too, not just the truetype() call.
    try:
        font = ImageFont.truetype(path, 40)

        bitmaps = []
        for ch in ("A", "B", "7"):
            img = Image.new("L", (80, 70), 255)
            ImageDraw.Draw(img).text((5, 5), ch, font=font, fill=0)
            arr = np.asarray(img)
            ink = (arr < 128).mean()
            if not (0.01 < ink < 0.55):    # blank, or a solid blob
                return False
            bitmaps.append(arr)
    except Exception:
        return False

    # Distinct characters must produce distinct glyphs; identical bitmaps mean
    # the font is substituting one fallback glyph for everything.
    for i in range(len(bitmaps)):
        for j in range(i + 1, len(bitmaps)):
            if np.array_equal(bitmaps[i], bitmaps[j]):
                return False
    return True


def valid_fonts():
    """All system fonts that pass _font_renders_alphanumerics, cached."""
    global _VALID_FONT_CACHE
    if _VALID_FONT_CACHE is None:
        candidates = sorted(glob.glob("C:/Windows/Fonts/*.ttf"))
        if not candidates:  # non-Windows fallback
            for pat in ("/usr/share/fonts/**/*.ttf", "/Library/Fonts/*.ttf"):
                candidates.extend(sorted(glob.glob(pat, recursive=True)))
        _VALID_FONT_CACHE = [f for f in candidates if _font_renders_alphanumerics(f)]
        if not _VALID_FONT_CACHE:
            raise RuntimeError("No usable fonts found for domain randomization.")
    return _VALID_FONT_CACHE


def _luminance(rgb):
    """Match cv2.COLOR_BGR2GRAY, which is what preprocessing applies."""
    r, g, b = rgb
    return 0.299 * r + 0.587 * g + 0.114 * b


def _colour_at_luminance(rng, target):
    """A random RGB scaled to land near `target` grayscale luminance.

    Preprocessing converts to grayscale, so only luminance survives -- two
    colours that look very different can become identical grey. Contrast has to
    be enforced in luminance space or the generator will happily emit images
    whose glyphs vanish the moment they are preprocessed.
    """
    base = [rng.randint(0, 255) for _ in range(3)]
    lum = _luminance(base)
    if lum < 1:
        base = [1, 1, 1]
        lum = _luminance(base)
    scale = target / lum
    return tuple(int(max(0, min(255, round(c * scale)))) for c in base)


def _contrasting_pair(rng, min_delta=115):
    """(background, foreground) colours guaranteed to differ in luminance."""
    if rng.random() < 0.75:
        bg_lum = rng.uniform(185, 255)                       # light background
        fg_lum = rng.uniform(0, max(0, bg_lum - min_delta))
    else:
        bg_lum = rng.uniform(0, 70)                          # dark background
        fg_lum = rng.uniform(min(255, bg_lum + min_delta), 255)
    return _colour_at_luminance(rng, bg_lum), _colour_at_luminance(rng, fg_lum)


def _elastic(arr, rng, alpha, sigma):
    """Elastic distortion: smooth random displacement fields, then remap."""
    h, w = arr.shape[:2]
    dx = rng_normal(rng, (h, w))
    dy = rng_normal(rng, (h, w))
    k = int(sigma) * 2 + 1
    dx = cv2.GaussianBlur(dx, (k, k), sigma) * alpha
    dy = cv2.GaussianBlur(dy, (k, k), sigma) * alpha
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (xs + dx).astype(np.float32)
    map_y = (ys + dy).astype(np.float32)
    return cv2.remap(arr, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def rng_normal(rng, shape):
    """Gaussian noise field driven by the caller's seeded Random."""
    n = int(np.prod(shape))
    return np.array([rng.gauss(0.0, 1.0) for _ in range(n)],
                    dtype=np.float32).reshape(shape)


class DomainRandomized:
    """One generator that randomizes everything, so there is no style to learn.

    The cross-generator benchmark showed the previous model had memorised a
    single font rather than learning character shapes. Adding a few more fixed
    renderers only gives it a few more styles to memorise. This instead varies
    font, size, colour, spacing, rotation, warp, noise and blur independently
    on EVERY image, so no two samples share a style and the only signal that
    stays constant across the dataset is glyph shape itself.

    This is standard domain randomization (the sim-to-real technique from
    robotics and vision), applied to the failure the benchmark actually
    measured. The network is deliberately unchanged -- only the data
    distribution moves.
    """

    name = "domain_random"
    description = ("Domain randomization: per-image random font (~330), colour, "
                   "spacing, rotation, warp, noise and blur")
    is_control = False

    def __init__(self):
        self._fonts = valid_fonts()

    def render(self, text, path, rng):
        w, h = width_for(text), IMAGE_HEIGHT
        bg, fg_base = _contrasting_pair(rng)

        img = Image.new("RGB", (w, h), bg)

        # Optional background gradient or texture.
        style = rng.random()
        if style < 0.25:
            grad = Image.new("RGB", (w, h), _colour_at_luminance(
                rng, min(255, max(0, _luminance(bg) + rng.uniform(-22, 22)))))
            mask = Image.linear_gradient("L").resize((w, h))
            if rng.random() < 0.5:
                mask = mask.rotate(90, expand=False)
            img = Image.composite(img, grad, mask)

        # Glyphs: each with its own font, size, rotation, baseline and colour.
        #
        # Layout uses the ACTUAL rendered ink, not font metrics. Two earlier
        # attempts clipped the final character off the right edge (both caught
        # by gate 1): font.getbbox() reports metric width, and pasting a layer
        # places its top-left corner, not the glyph's -- so every character
        # landed roughly half a font-size further right than planned, and the
        # error showed up on the last one. Rendering each glyph, cropping to its
        # alpha bounding box, and laying out with those true widths removes both
        # sources of drift.
        margin = max(4, int(0.03 * w))
        available = w - 2 * margin

        glyphs = []
        for ch in text:
            size = rng.randint(int(h * 0.50), int(h * 0.80))
            font = ImageFont.truetype(rng.choice(self._fonts), size)
            fg = tuple(int(max(0, min(255, v + rng.randint(-18, 18)))) for v in fg_base)

            pad = size * 3
            layer = Image.new("RGBA", (pad, pad), (0, 0, 0, 0))
            ImageDraw.Draw(layer).text((pad // 3, pad // 3), ch, font=font, fill=fg + (255,))
            layer = layer.rotate(rng.uniform(-30, 30), resample=Image.BICUBIC, expand=False)

            box = layer.getbbox()          # tight box around actual ink
            if box is None:
                continue
            glyphs.append(layer.crop(box))

        if not glyphs:
            img.save(path)
            return

        # Shrink proportionally if the sampled sizes cannot fit this label.
        total = sum(g.width for g in glyphs)
        if total > available:
            k = available / total
            glyphs = [g.resize((max(3, int(g.width * k)), max(3, int(g.height * k))),
                               Image.LANCZOS) for g in glyphs]
            total = sum(g.width for g in glyphs)

        slack = max(0, available - total)
        gap = slack / (len(glyphs) + 1)

        x = margin + gap * rng.uniform(0.4, 1.0)
        for g in glyphs:
            y = (h - g.height) * 0.5 + rng.uniform(-0.12 * h, 0.12 * h)
            y = max(-2, min(h - g.height + 2, y))
            img.paste(g, (int(x), int(y)), g)
            x += g.width + gap * rng.uniform(0.7, 1.3)

        arr = np.asarray(img).copy()

        # Geometric distortion: sine, elastic, or both.
        if rng.random() < 0.75:
            amp = rng.uniform(1.5, 6.5)
            period = rng.uniform(35, 110)
            phase = rng.uniform(0, 2 * math.pi)
            cols = np.arange(w)
            shift = (amp * np.sin(2 * math.pi * cols / period + phase)).astype(int)
            rows = np.arange(h)[:, None]
            src_rows = np.clip(rows + shift[None, :], 0, h - 1)
            arr = arr[src_rows, cols[None, :]]
        if rng.random() < 0.45:
            arr = _elastic(arr, rng, alpha=rng.uniform(4, 11), sigma=rng.uniform(3, 6))

        # Structured noise: strike-through lines and arcs, drawn in fg-ish ink.
        img = Image.fromarray(arr)
        draw = ImageDraw.Draw(img)
        for _ in range(rng.randint(0, 3)):
            col = _colour_at_luminance(rng, _luminance(fg_base) + rng.uniform(-30, 30))
            if rng.random() < 0.5:
                draw.line([(0, rng.randint(0, h)), (w, rng.randint(0, h))],
                          fill=col, width=rng.randint(1, 3))
            else:
                box = [rng.randint(-w // 3, w // 3), rng.randint(-h, h // 2),
                       rng.randint(2 * w // 3, w + w // 3), rng.randint(h // 2, 2 * h)]
                draw.arc(box, rng.randint(0, 180), rng.randint(180, 360),
                         fill=col, width=rng.randint(1, 3))

        # Speckle.
        if rng.random() < 0.6:
            for _ in range(rng.randint(20, 220)):
                px, py = rng.randint(0, w - 1), rng.randint(0, h - 1)
                draw.point((px, py), fill=_colour_at_luminance(rng, rng.uniform(0, 255)))

        # Blur and sensor noise.
        if rng.random() < 0.35:
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.8)))
        if rng.random() < 0.4:
            arr = np.asarray(img).astype(np.int16)
            arr += rng_normal(rng, arr.shape[:2])[:, :, None].astype(np.int16) * rng.randint(3, 12)
            img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

        img.save(path)


# --------------------------------------------------------------------------
# Registry. svg_captcha is intentionally absent: it is a Node batch job.
# --------------------------------------------------------------------------
_PY_GENERATORS = [CaptchaBaseline, CaptchaFonts, SecurimageStyle, ClaptchaGen,
                  DomainRandomized]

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
