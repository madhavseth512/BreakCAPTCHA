"""
Package the Chrome extension into a loadable, distributable folder + zip.

Why this exists: the repository gitignores the model weights, the converted
TF.js files and the TF.js runtime bundles. That is right for version control —
they are large binaries rebuilt from the pipeline — but it means a fresh clone
cannot solve a single CAPTCHA until someone reruns hours of training. This
script assembles everything that is missing and produces `dist/extension.zip`,
which is what should be attached to a GitHub release.

What it does:
    1. verifies the converted TF.js model exists (and points at Phase 5 if not)
    2. downloads the three CPU-only TF.js bundles into extension/lib/
    3. generates the icons if they are missing
    4. copies the extension into dist/extension/ and zips it

The CPU-only split bundles are not a preference. The monolithic tf.min.js
includes the WebGL backend, which compiles GLSL with new Function() — blocked by
Chrome MV3's content security policy even inside a service worker. tf-core +
tf-layers + tf-backend-cpu avoids eval entirely.

Usage:
    python -m export.build_extension
    python -m export.build_extension --skip-download   (bundles already present)
"""

import os
import sys
import json
import shutil
import zipfile
import argparse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT_DIR = os.path.join(ROOT, "extension")
DIST_DIR = os.path.join(ROOT, "dist")

TFJS_VERSION = "4.10.0"
BUNDLES = [
    ("tf-core.min.js", "tfjs-core"),
    ("tf-layers.min.js", "tfjs-layers"),
    ("tf-backend-cpu.min.js", "tfjs-backend-cpu"),
]

# Everything the unpacked extension needs. Anything not listed is not shipped —
# notably lib/tf.min.js, the monolithic bundle that MV3's CSP rejects; leaving a
# stale copy in the package would be an invitation to load the wrong one.
INCLUDE = [
    "manifest.json",
    "background.js",
    "content.js",
    "detector.js",
    "preprocessing.js",
    "solver.js",
    "popup.html",
    "popup.js",
    "icons",
    "tfjs_model",
    "lib",
]

LIB_ALLOWED = {name for name, _ in BUNDLES}


def fail(msg, hint=None):
    print(f"ERROR: {msg}")
    if hint:
        print(f"  -> {hint}")
    sys.exit(1)


def check_model():
    model_dir = os.path.join(EXT_DIR, "tfjs_model")
    model_json = os.path.join(model_dir, "model.json")
    classes = os.path.join(model_dir, "char_classes.json")

    if not os.path.exists(model_json):
        fail(f"no converted model at '{model_json}'",
             "run Phase 5 first: python -m export.convert_to_tfjs")
    if not os.path.exists(classes):
        fail(f"no char_classes.json at '{classes}'",
             "run Phase 5 first: python -m export.convert_to_tfjs")

    with open(model_json) as f:
        manifest = json.load(f)
    shards = [p for g in manifest.get("weightsManifest", []) for p in g["paths"]]
    missing = [p for p in shards if not os.path.exists(os.path.join(model_dir, p))]
    if missing:
        fail(f"model.json references missing weight shards: {missing}",
             "re-run Phase 5; the export is incomplete")

    with open(classes) as f:
        n_classes = len(json.load(f))
    total = os.path.getsize(model_json) + sum(
        os.path.getsize(os.path.join(model_dir, p)) for p in shards)
    print(f"  model OK: {len(shards)} shard(s), {n_classes} classes, "
          f"{total/1e6:.1f} MB")


def download_bundles(skip):
    lib_dir = os.path.join(EXT_DIR, "lib")
    os.makedirs(lib_dir, exist_ok=True)

    for fname, pkg in BUNDLES:
        dest = os.path.join(lib_dir, fname)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            print(f"  {fname} present ({os.path.getsize(dest)/1e3:.0f} KB)")
            continue
        if skip:
            fail(f"{fname} missing and --skip-download was passed")
        url = (f"https://cdn.jsdelivr.net/npm/@tensorflow/{pkg}@{TFJS_VERSION}"
               f"/dist/{fname}")
        print(f"  downloading {fname} ...", end="", flush=True)
        try:
            urllib.request.urlretrieve(url, dest)
        except Exception as e:
            fail(f"could not download {url}: {e}",
                 "download the three CPU bundles manually into extension/lib/")
        print(f" {os.path.getsize(dest)/1e3:.0f} KB")


def ensure_icons():
    icons_dir = os.path.join(EXT_DIR, "icons")
    needed = [f"icon{s}.png" for s in (16, 48, 128)]
    if all(os.path.exists(os.path.join(icons_dir, n)) for n in needed):
        print("  icons present")
        return
    print("  generating icons ...")
    script = os.path.join(EXT_DIR, "generate_icons.py")
    import subprocess
    r = subprocess.run([sys.executable, script], capture_output=True, text=True)
    if r.returncode != 0:
        fail(f"icon generation failed: {r.stderr.strip()}")
    missing = [n for n in needed if not os.path.exists(os.path.join(icons_dir, n))]
    if missing:
        fail(f"icons still missing after generation: {missing}")


def stage_and_zip():
    staged = os.path.join(DIST_DIR, "extension")
    if os.path.exists(staged):
        shutil.rmtree(staged)
    os.makedirs(staged)

    for item in INCLUDE:
        src = os.path.join(EXT_DIR, item)
        dst = os.path.join(staged, item)
        if not os.path.exists(src):
            fail(f"missing '{item}' in {EXT_DIR}")
        if os.path.isdir(src):
            if item == "lib":
                # Ship only the three CPU bundles; a stale monolithic tf.min.js
                # left in place would be loadable and CSP-blocked at runtime.
                os.makedirs(dst, exist_ok=True)
                for f in sorted(os.listdir(src)):
                    if f in LIB_ALLOWED:
                        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
                    else:
                        print(f"  skipping lib/{f} (not a CPU bundle)")
            else:
                shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)

    zip_path = os.path.join(DIST_DIR, "extension.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for base, _, files in os.walk(staged):
            for f in files:
                full = os.path.join(base, f)
                z.write(full, os.path.relpath(full, staged))

    size = os.path.getsize(zip_path)
    print(f"\n  staged -> {staged}")
    print(f"  zipped -> {zip_path}  ({size/1e6:.1f} MB)")
    return staged, zip_path


def main():
    ap = argparse.ArgumentParser(description="Package the Chrome extension.")
    ap.add_argument("--skip-download", action="store_true", dest="skip",
                    help="Fail instead of fetching missing TF.js bundles.")
    args = ap.parse_args()

    print("Checking converted model...")
    check_model()
    print("Checking TF.js CPU bundles...")
    download_bundles(args.skip)
    print("Checking icons...")
    ensure_icons()
    print("Packaging...")
    staged, zip_path = stage_and_zip()

    print("\nDone.")
    print("  Load unpacked:  chrome://extensions -> Developer mode -> Load unpacked")
    print(f"                  select {staged}")
    print(f"  Or attach {os.path.basename(zip_path)} to a GitHub release so a clone")
    print("  can use the extension without retraining.")


if __name__ == "__main__":
    main()
