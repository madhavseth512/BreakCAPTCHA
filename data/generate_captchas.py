"""
Synthetic CAPTCHA data generator.

Generates labeled CAPTCHA images. Labels and provenance are embedded in the
filename:
    {LABEL}_{GENERATOR}_{INDEX:06d}.png

Shaped by what the cross-generator benchmark measured (see benchmark/results/):

1. Domain randomization, not just more renderers.
   A model trained on one renderer scored 95.67% on it and 0-28% on every other
   one -- it had learned the font. Training on four fixed renderers only gives
   it four fonts to memorise. The fix is domain_random, which varies font,
   size, rotation, spacing, colour, warp, noise and blur on every image, so
   style is unlearnable and glyph shape is the only constant. It is weighted 3x
   the others by default, because extra images from a varied generator add new
   styles while extra images from a fixed one mostly repeat.

2. Variable length.
   Length is sampled per image in [--min-len, --max-len]. CTC handles this
   natively; only the surrounding bookkeeping needed to stop assuming 4.

HELD-OUT GENERATORS
    --holdout defaults to three renderers, never generated for training, graded
    by how far each sits from the training distribution:

        captcha_fonts   same renderer as a trained one, different typeface
        claptcha        a different real package
        svg_captcha     different package, language and rasteriser

    Holding out three rather than one is what lets the benchmark say WHERE
    transfer breaks down instead of only that it does. Training on every
    available renderer would leave nothing to measure generalization with, and
    the resulting number would mean exactly as little as the original 97% did.

    The split is recorded in data/processed/dataset_info.json by preprocess.py,
    so evaluate_ood.py marks each row trained/held-out from fact.

Usage:
    python -m data.generate_captchas
    python -m data.generate_captchas --count 60000 --min-len 4 --max-len 8
    python -m data.generate_captchas --generators captcha_baseline --count 5000
    python -m data.generate_captchas --holdout claptcha,svg_captcha
"""

import os
import sys
import random
import zlib
import shutil
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.generators import (  # noqa: E402
    build_generator, random_text, PY_GENERATOR_NAMES, GENERATOR_DESCRIPTIONS,
)
from model.model_architecture import MIN_CHARS, MAX_CHARS  # noqa: E402

# Three renderers reserved for evaluation, in increasing order of difficulty:
#   captcha_fonts  same renderer as a trained one, different typeface (font shift)
#   claptcha       a different real package (renderer shift)
#   svg_captcha    a different real package, different language and rasteriser
DEFAULT_HOLDOUT = "captcha_fonts,claptcha,svg_captcha"


def resolve_weights(generators, weights_arg):
    """Per-generator share of the dataset.

    domain_random deserves more than an equal slice: it is the only generator
    whose purpose is variety, so every extra image from it adds new styles,
    while extra images from a fixed renderer mostly repeat one style.
    """
    if weights_arg:
        parts = [float(x) for x in weights_arg.split(",")]
        if len(parts) != len(generators):
            raise SystemExit("ERROR: --weights count does not match --generators")
    else:
        parts = [3.0 if g == "domain_random" else 1.0 for g in generators]
    total = sum(parts)
    return [x / total for x in parts]


def generate_dataset(count, seed, output_dir, generators, min_len, max_len, fresh,
                     weights=None):
    if fresh and os.path.exists(output_dir):
        # Deleting tens of thousands of small files takes minutes on Windows and
        # is completely silent, which twice looked like a hung generator. Say so.
        existing = len([f for f in os.listdir(output_dir) if f.endswith(".png")])
        if existing:
            print(f"Clearing {existing} existing images from '{output_dir}' "
                  f"(this can take a few minutes)... ", end="", flush=True)
        shutil.rmtree(output_dir)
        if existing:
            print("done.")
    os.makedirs(output_dir, exist_ok=True)

    weights = weights or [1.0 / len(generators)] * len(generators)
    quotas = [int(count * f) for f in weights]
    quotas[-1] = count - sum(quotas[:-1])   # last absorbs rounding
    print(f"Generating {count} images, lengths {min_len}-{max_len}")
    for _g, _q in zip(generators, quotas):
        print(f"  {_g:20s} {_q:6d}  ({_q / count * 100:.0f}%)")

    index = 0
    for name, quota in zip(generators, quotas):
        print(f"[{name}] {GENERATOR_DESCRIPTIONS.get(name, '')}")
        gen = build_generator(name)
        # crc32, not hash(): Python randomises string hashing per process, which
        # would make the dataset irreproducible from the seed.
        rng = random.Random(seed + zlib.crc32(name.encode()) % 10_000)

        n = quota

        for _ in range(n):
            length = rng.randint(min_len, max_len)
            text = random_text(rng, length)
            path = os.path.join(output_dir, f"{text}_{name}_{index:06d}.png")
            gen.render(text, path, rng)
            index += 1
            if index % 2000 == 0:
                print(f"  {index}/{count}...")

    print(f"\nDone. {index} images saved to '{output_dir}'.")


def parse_args():
    p = argparse.ArgumentParser(description="Generate synthetic CAPTCHA images.")
    p.add_argument("--count", type=int, default=60_000, help="Total images across all generators")
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    p.add_argument("--output", type=str, default="data/dataset", help="Output directory")
    p.add_argument("--min-len", type=int, default=MIN_CHARS, dest="min_len")
    p.add_argument("--max-len", type=int, default=MAX_CHARS, dest="max_len")
    p.add_argument("--generators", type=str, default="",
                   help=f"Comma-separated subset of {PY_GENERATOR_NAMES}. "
                        f"Default: all except --holdout.")
    p.add_argument("--holdout", type=str, default=DEFAULT_HOLDOUT,
                   help="Comma-separated generators reserved for OOD evaluation.")
    p.add_argument("--weights", type=str, default="",
                   help="Comma-separated share per selected generator "
                        "(default: domain_random gets 3x the others).")
    p.add_argument("--keep", action="store_true",
                   help="Add to an existing dataset dir instead of clearing it.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    holdouts = {h.strip() for h in args.holdout.split(",") if h.strip()}

    if args.generators:
        gens = [g.strip() for g in args.generators.split(",") if g.strip()]
    else:
        gens = [g for g in PY_GENERATOR_NAMES if g not in holdouts]

    # svg_captcha is Node-only and never appears in PY_GENERATOR_NAMES, so the
    # default --holdout filter above is a no-op for it: it is held out because
    # this script cannot produce it at all, not because it was excluded. That is
    # still a genuine holdout, but say so plainly rather than implying the flag
    # did the work -- and warn when a holdout name has no effect for any other
    # reason, which would silently train on a renderer meant to be reserved.
    for h in sorted(holdouts):
        if h not in PY_GENERATOR_NAMES:
            print(f"NOTE: '{h}' is not a Python generator, so it is held out by "
                  f"construction (only benchmark/render_svg_captcha.mjs makes it).")
        elif h in gens:
            print(f"WARNING: holdout '{h}' is still in the training set.")

    unknown = [g for g in gens if g not in PY_GENERATOR_NAMES]
    if unknown:
        print(f"ERROR: unknown generator(s) {unknown}. Known: {PY_GENERATOR_NAMES}")
        sys.exit(1)
    if not gens:
        print("ERROR: no generators selected.")
        sys.exit(1)
    if not (1 <= args.min_len <= args.max_len <= MAX_CHARS):
        print(f"ERROR: need 1 <= min-len <= max-len <= {MAX_CHARS} "
              f"(MAX_CHARS in model_architecture.py); got {args.min_len}-{args.max_len}")
        sys.exit(1)

    weights = resolve_weights(gens, args.weights)
    print(f"Training generators: {gens}")
    print(f"Held out (never trained on): {sorted(holdouts)}")

    generate_dataset(
        count=args.count, seed=args.seed, output_dir=args.output,
        generators=gens, min_len=args.min_len, max_len=args.max_len,
        fresh=not args.keep, weights=weights,
    )
