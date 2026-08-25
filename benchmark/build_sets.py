"""
Build labelled CAPTCHA sets from every generator in the benchmark suite.

Each set lands in benchmark/sets/<generator>/ using the project's filename
convention ({LABEL}_{INDEX:05d}.png) so the existing preprocessing loader reads
them without modification.

Usage:
    python -m benchmark.build_sets
    python -m benchmark.build_sets --count 300 --seed 123
    python -m benchmark.build_sets --only claptcha,svg_captcha
"""

import os
import sys
import random
import zlib
import argparse
import subprocess
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.generators import (  # noqa: E402
    build_generator, random_text,
    PY_GENERATOR_NAMES, NODE_GENERATOR_NAMES, ALL_GENERATOR_NAMES,
    GENERATOR_DESCRIPTIONS,
)

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(BENCH_DIR, "sets")


def build_python_set(name, count, seed, out_root, length):
    out_dir = os.path.join(out_root, name)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n[{name}] {GENERATOR_DESCRIPTIONS[name]}")
    gen = build_generator(name)
    # Per-generator seed offset: every generator gets a different label stream,
    # so a lucky/unlucky set of labels cannot flatter one renderer over another.
    # crc32, not hash() — Python randomises string hashing per process, which
    # would make these sets irreproducible across runs.
    rng = random.Random(seed + zlib.crc32(name.encode()) % 10_000)

    for i in range(count):
        text = random_text(rng, length)
        path = os.path.join(out_dir, f"{text}_{i:05d}.png")
        gen.render(text, path, rng)
        if (i + 1) % 100 == 0:
            print(f"  rendered {i + 1}/{count}")

    print(f"  {name}: {count} images -> {out_dir}")


def build_node_set(name, count, seed, out_root, length):
    out_dir = os.path.join(out_root, name)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n[{name}] {GENERATOR_DESCRIPTIONS[name]}")
    script = os.path.join(BENCH_DIR, "render_svg_captcha.mjs")
    cmd = [
        "node", script,
        # Absolute: the subprocess runs with cwd=BENCH_DIR, so a relative path
        # here would resolve one directory too deep and silently write elsewhere.
        "--out", os.path.abspath(out_dir),
        "--count", str(count),
        "--seed", str(seed),
        "--length", str(length),
    ]
    proc = subprocess.run(cmd, cwd=BENCH_DIR, text=True,
                          capture_output=True, encoding="utf-8", errors="replace")
    if proc.stdout:
        for line in proc.stdout.strip().splitlines():
            print(f"  {line}")
    if proc.returncode != 0:
        print(f"  ERROR: {name} generation failed (exit {proc.returncode})")
        if proc.stderr:
            print(f"  {proc.stderr.strip()}")
        return False

    written = len([f for f in os.listdir(out_dir) if f.lower().endswith(".png")])
    if written != count:
        print(f"  ERROR: {name} reported success but wrote {written}/{count} PNGs "
              f"to '{out_dir}'")
        return False
    print(f"  {name}: {written} images -> {out_dir}")
    return True


def main():
    ap = argparse.ArgumentParser(description="Build cross-generator CAPTCHA benchmark sets.")
    ap.add_argument("--count",  type=int, default=300, help="Images per generator")
    ap.add_argument("--seed",   type=int, default=123)
    ap.add_argument("--length", type=int, default=4, help="Characters per CAPTCHA")
    ap.add_argument("--out",    type=str, default=DEFAULT_OUT)
    ap.add_argument("--only",   type=str, default="",
                    help=f"Comma-separated subset of: {','.join(ALL_GENERATOR_NAMES)}")
    args = ap.parse_args()

    selected = ALL_GENERATOR_NAMES
    if args.only:
        selected = [s.strip() for s in args.only.split(",") if s.strip()]
        unknown = [s for s in selected if s not in ALL_GENERATOR_NAMES]
        if unknown:
            print(f"ERROR: unknown generator(s): {unknown}")
            print(f"Known: {ALL_GENERATOR_NAMES}")
            sys.exit(1)

    os.makedirs(args.out, exist_ok=True)
    print(f"Building {args.count} images per generator into '{args.out}'")
    print(f"Generators: {selected}")

    failed = []
    for name in selected:
        try:
            if name in PY_GENERATOR_NAMES:
                build_python_set(name, args.count, args.seed, args.out, args.length)
            elif name in NODE_GENERATOR_NAMES:
                if not build_node_set(name, args.count, args.seed, args.out, args.length):
                    failed.append(name)
        except Exception as e:
            print(f"  ERROR building {name}: {type(e).__name__}: {e}")
            failed.append(name)

    print("\n" + "=" * 60)
    if failed:
        print(f"Completed with failures: {failed}")
        print("The remaining sets are still usable; evaluate_ood.py skips missing ones.")
    else:
        print("All generator sets built successfully.")
    print(f"Next: python -m benchmark.evaluate_ood")


if __name__ == "__main__":
    main()
