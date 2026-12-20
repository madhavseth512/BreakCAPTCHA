"""
Phase 5: Convert captcha_model.h5 to TensorFlow.js LayersModel.

Prerequisites:
    pip install tensorflowjs==4.10.0
    (If that fails due to jax/jaxlib deps: pip install tensorflowjs==4.10.0 --no-deps)

Usage:
    python -m export.convert_to_tfjs
    python -m export.convert_to_tfjs --model model/saved_model/captcha_model.h5
"""

import os
import sys
import shutil
import argparse


def convert(model_path, tfjs_output, extension_dir):
    try:
        import tensorflowjs as tfjs
    except ImportError:
        print("ERROR: tensorflowjs not installed.")
        print("  Run: pip install tensorflowjs==4.10.0")
        print("  If jax/jaxlib cause failures: pip install tensorflowjs==4.10.0 --no-deps")
        sys.exit(1)

    import tensorflow as tf

    print(f"Loading '{model_path}'...")
    # compile=False avoids loading the custom CTCLayer used during training.
    # The saved model is the inference graph (image -> softmax) so no CTC needed.
    model = tf.keras.models.load_model(model_path, compile=False)
    model.summary()

    os.makedirs(tfjs_output, exist_ok=True)
    print(f"\nConverting to TF.js LayersModel -> '{tfjs_output}'...")
    tfjs.converters.save_keras_model(model, tfjs_output)
    print(f"TF.js model written to '{tfjs_output}/'")

    # Copy char_classes.json so the extension can read the label mapping at runtime.
    model_dir = os.path.dirname(model_path)
    classes_src = os.path.join(model_dir, "char_classes.json")
    shutil.copy(classes_src, os.path.join(tfjs_output, "char_classes.json"))
    print(f"Copied char_classes.json -> '{tfjs_output}/'")

    # Write a probe input and the Keras reference output next to the export so
    # gate 5 (benchmark/tfjs_roundtrip.mjs) can be run directly on this model.
    # tfjs-layers does not implement every Keras layer, and the failure only
    # appears at load time in the browser -- so 'it converted' is not evidence
    # that the extension can actually use it.
    import numpy as np
    rng = np.random.RandomState(0)
    probe = rng.rand(1, *model.input_shape[1:]).astype('float32')
    ref = model.predict(probe, verbose=0)
    np.save(os.path.join(tfjs_output, 'probe.npy'), probe)
    np.save(os.path.join(tfjs_output, 'ref.npy'), np.asarray(ref, dtype='float32'))
    print('Wrote probe.npy / ref.npy for the TF.js round-trip gate (gate 5)')

    # Mirror into extension/tfjs_model/ so the extension is ready to load unpacked.
    ext_model_dir = os.path.join(extension_dir, "tfjs_model")
    if os.path.exists(ext_model_dir):
        shutil.rmtree(ext_model_dir)
    shutil.copytree(tfjs_output, ext_model_dir)
    # probe.npy / ref.npy are gate-5 inputs, not runtime assets - the extension
    # would ship ~33 KB of dead weight and load nothing from them.
    for _probe in ('probe.npy', 'ref.npy'):
        _p = os.path.join(ext_model_dir, _probe)
        if os.path.exists(_p):
            os.remove(_p)
    print(f"Mirrored model -> '{ext_model_dir}/'")

    print("\nPhase 5 complete. Next steps:")
    print('  0. GATE 5 - confirm the browser can load it:')
    print('       cd benchmark && node tfjs_roundtrip.mjs ../export/tfjs_model')
    print("  1. Download the three CPU-only TF.js bundles into extension/lib/")
    print("     (tf-core, tf-layers, tf-backend-cpu @4.10.0 — the monolithic")
    print("      tf.min.js is CSP-blocked in MV3; see docs/extension.md for the")
    print("      one-liner that fetches all three).")
    print("  2. python extension/generate_icons.py")
    print("  3. chrome://extensions -> Developer mode -> Load unpacked -> extension/")


def parse_args():
    p = argparse.ArgumentParser(description="Export Keras model to TF.js LayersModel.")
    p.add_argument("--model",    type=str, default="model/saved_model/captcha_model.h5")
    p.add_argument("--tfjs-out", type=str, default="export/tfjs_model", dest="tfjs_output")
    p.add_argument("--ext-dir",  type=str, default="extension",          dest="extension_dir")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    convert(args.model, args.tfjs_output, args.extension_dir)
