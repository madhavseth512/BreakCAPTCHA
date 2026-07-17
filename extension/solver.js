'use strict';

// Runs in the background service worker, after the CPU TF.js bundles and
// preprocessing.js (see background.js importScripts).
//
// Model output: [1, T, C] — T timesteps, C = 36 char classes + 1 CTC blank.
// The blank is the last index (== number of classes), derived from
// char_classes.json rather than hardcoded, so it always matches the model.
//
// Greedy CTC decode (TF.js has no built-in ctc_decode):
//   per-timestep argmax -> collapse consecutive duplicates -> drop the blank.

let _model    = null;
let _classes  = null;
let _blank     = null;
let _loadingPromise = null;

// Concurrency-safe: hands-free scanning can fire several solves before the model
// finishes loading. All callers await the same in-flight promise instead of each
// kicking off its own load.
function _loadModel() {
    if (_model && _classes) return Promise.resolve();
    if (_loadingPromise) return _loadingPromise;

    _loadingPromise = (async () => {
        const modelUrl   = chrome.runtime.getURL('tfjs_model/model.json');
        const classesUrl = chrome.runtime.getURL('tfjs_model/char_classes.json');

        _model   = await tf.loadLayersModel(modelUrl);
        _classes = await (await fetch(classesUrl)).json();
        _blank   = _classes.length;  // blank = index just past the real classes

        console.log(`[BreakCAPTCHA] Model loaded. ${_classes.length} classes, blank=${_blank}`);
    })();

    return _loadingPromise;
}

function _greedyCtcDecode(argmaxes) {
    const chars = [];
    let prev = -1;
    for (const c of argmaxes) {
        if (c !== prev && c !== _blank) chars.push(_classes[c]);
        prev = c;
    }
    return chars.join('');
}

/**
 * Run inference on RGBA pixels already rasterized to the model's 200x32 input.
 * @param {number[]} rgbaPixels  Flat RGBA array (200 * 32 * 4 values).
 * @returns {Promise<string>}    Decoded CAPTCHA text.
 *
 * Uses TF.js's functional API (tf.squeeze / tf.argMax) rather than tensor
 * instance methods: with tf-layers and tf-core loaded as separate UMD bundles,
 * the model's output tensor carries tf-layers' Tensor prototype, which lacks the
 * instance methods — the functional forms operate on the shared backend and work
 * regardless of which Tensor class produced the tensor.
 */
async function solveFromPixels(rgbaPixels) {
    await _loadModel();

    const input        = preprocessFromPixels(rgbaPixels, 200, 32);  // [1, 32, 200, 1]
    const raw          = _model.predict(input);
    const output       = Array.isArray(raw) ? raw[0] : raw;          // [1, T, C]
    const softmax      = tf.squeeze(output, [0]);                    // [T, C]
    const argmaxTensor = tf.argMax(softmax, 1);                      // [T]
    const argmaxes     = await argmaxTensor.data();

    tf.dispose([input, output, softmax, argmaxTensor]);
    if (Array.isArray(raw)) tf.dispose(raw);

    return _greedyCtcDecode(argmaxes);
}
