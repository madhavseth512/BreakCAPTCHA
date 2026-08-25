"""
Synthetic CAPTCHA data generator.

Generates labeled CAPTCHA images. Labels are embedded in filenames:
    {LABEL}_{GENERATOR}_{INDEX:06d}.png

Two things changed here after the cross-generator benchmark showed the model had
learned one font rather than character shapes (see benchmark/results/):

1. Multiple renderers, not one.
   Training on a single generator produced 95.67% on that generator and 0-28%
   on every other one. The generator registry in benchmark/generators.py is
   shared between training and evaluation so both draw from the same catalogue.

2. Variable length.
   Length is sampled per image in [--min-len, --max-len]. CTC handles this
   natively; only the surrounding bookkeeping needed to stop assuming 4.

HELD-OUT GENERATOR
    --holdout defaults to svg_captcha, which is therefore never generated for
    training. It is the honest out-of-distribution test: a renderer the model
    has provably never seen. Training on every available generator would leave
    nothing to measure generalization with, and the resulting number would mean
    exactly as little as the original 97% did.

Usage:
    python -m data.generate_captchas
    python -m data.generate_captchas --count 60000 --min-len 4 --max-len 8
    python -m data.generate_captchas --generators captcha_baseline --count 5000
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

DEFAULT_HOLDOUT = "svg_captcha"


def generate_dataset(count, seed, output_dir, generators, min_len, max_len, fresh):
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

    per_gen = count // len(generators)
    print(f"Generating {count} images across {len(generators)} generator(s) "
          f"(~{per_gen} each), lengths {min_len}-{max_len}")

    index = 0
    for name in generators:
        print(f"\n[{name}] {GENERATOR_DESCRIPTIONS.get(name, '')}")
        gen = build_generator(name)
        # crc32, not hash(): Python randomises string hashing per process, which
        # would make the dataset irreproducible from the seed.
        rng = random.Random(seed + zlib.crc32(name.encode()) % 10_000)

        # The last generator absorbs the remainder so the total is exact.
        n = per_gen if name != generators[-1] else count - index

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
                   help="Generator reserved for OOD evaluation, never trained on.")
    p.add_argument("--keep", action="store_true",
                   help="Add to an existing dataset dir instead of clearing it.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.generators:
        gens = [g.strip() for g in args.generators.split(",") if g.strip()]
    else:
        gens = [g for g in PY_GENERATOR_NAMES if g != args.holdout]

    # svg_captcha is Node-only and never appears in PY_GENERATOR_NAMES, so the
    # default --holdout filter above is a no-op for it: it is held out because
    # this script cannot produce it at all, not because it was excluded. That is
    # still a genuine holdout, but say so plainly rather than implying the flag
    # did the work -- and warn when a holdout name has no effect for any other
    # reason, which would silently train on a renderer meant to be reserved.
    if args.holdout and args.holdout not in PY_GENERATOR_NAMES:
        print(f"NOTE: '{args.holdout}' is not a Python generator, so it is held out "
              f"by construction (only benchmark/render_svg_captcha.mjs makes it).")
    elif args.holdout and args.holdout in gens:
        print(f"WARNING: holdout '{args.holdout}' is still in the training set.")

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

    print(f"Training generators: {gens}")
    print(f"Held out for OOD evaluation (never trained on): {args.holdout}")

    generate_dataset(
        count=args.count, seed=args.seed, output_dir=args.output,
        generators=gens, min_len=args.min_len, max_len=args.max_len,
        fresh=not args.keep,
    )
