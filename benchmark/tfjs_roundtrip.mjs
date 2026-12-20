/**
 * Verify a converted TF.js model loads and matches its Keras reference.
 *
 * This exists because tfjs-layers does NOT implement every Keras layer, and the
 * failure only shows up at load time in the browser — long after training has
 * been paid for. `GroupNormalization`, the change the README listed as top
 * future work, is one of the missing ones: Keras trains it happily and the
 * converter emits it, but the extension can never load the result.
 *
 * Run this against any architecture change before committing to a training run.
 *
 * Usage:
 *   node tfjs_roundtrip.mjs <dir>
 *     where <dir> holds model.json (or tfjs/model.json), probe.npy and ref.npy
 *   e.g. node tfjs_roundtrip.mjs ../export/tfjs_model
 */

import * as tf from '@tensorflow/tfjs';
import fs from 'node:fs';
import path from 'node:path';

/** Minimal .npy reader: float32, little-endian, C order. Enough for probes. */
function readNpy(file) {
    const b = fs.readFileSync(file);
    if (b.subarray(0, 6).toString('latin1') !== '\x93NUMPY') {
        throw new Error(`${file} is not a .npy file`);
    }
    const headerLen = b.readUInt16LE(8);
    const header = b.subarray(10, 10 + headerLen).toString('latin1');
    if (!/'descr':\s*'[<|]f4'/.test(header)) {
        throw new Error(`${file}: expected float32, got header ${header}`);
    }
    const shape = header.match(/'shape':\s*\(([^)]*)\)/)[1]
        .split(',').map(s => s.trim()).filter(Boolean).map(Number);
    const start = 10 + headerLen;
    const data = new Float32Array((b.length - start) / 4);
    for (let i = 0; i < data.length; i++) data[i] = b.readFloatLE(start + i * 4);
    return { data, shape };
}

/**
 * IOHandler backed by the local filesystem.
 *
 * The browser build of TF.js has no file:// handler (that ships with
 * tfjs-node, which needs a native toolchain). Reading model.json and its
 * weight shards directly keeps this test on the exact same pure-JS runtime the
 * extension uses, which is the point.
 */
function fileIOHandler(modelJsonPath) {
    return {
        load: async () => {
            const dir = path.dirname(modelJsonPath);
            const modelJson = JSON.parse(fs.readFileSync(modelJsonPath, 'utf8'));

            const specs = [];
            const buffers = [];
            for (const group of modelJson.weightsManifest) {
                specs.push(...group.weights);
                for (const p of group.paths) {
                    buffers.push(fs.readFileSync(path.join(dir, p)));
                }
            }
            const merged = Buffer.concat(buffers);
            const weightData = merged.buffer.slice(
                merged.byteOffset, merged.byteOffset + merged.byteLength);

            return {
                modelTopology: modelJson.modelTopology,
                weightSpecs: specs,
                weightData,
                format: modelJson.format,
                generatedBy: modelJson.generatedBy,
                convertedBy: modelJson.convertedBy,
            };
        },
    };
}

async function main() {
    const dir = process.argv[2];
    if (!dir) {
        console.error('usage: node tfjs_roundtrip.mjs <dir>');
        process.exit(2);
    }

    const probe = readNpy(path.join(dir, 'probe.npy'));
    const ref = readNpy(path.join(dir, 'ref.npy'));

    // Accept either layout: model.json directly in <dir> (what
    // export/convert_to_tfjs.py produces) or in <dir>/tfjs (ad-hoc probes).
    const candidates = [
        path.join(dir, 'model.json'),
        path.join(dir, 'tfjs', 'model.json'),
    ];
    const modelJson = candidates.find(p => fs.existsSync(p));
    if (!modelJson) {
        console.error('No model.json found. Looked in:');
        for (const c of candidates) console.error('  ' + c);
        process.exit(2);
    }

    let model;
    try {
        model = await tf.loadLayersModel(fileIOHandler(modelJson));
    } catch (e) {
        console.error('LOAD FAILED — tfjs-layers cannot construct this model.');
        console.error(`  ${e.message}`);
        process.exit(1);
    }

    const input = tf.tensor(Array.from(probe.data), probe.shape, 'float32');
    const raw = model.predict(input);
    const out = Array.isArray(raw) ? raw[0] : raw;
    const got = await out.data();

    if (got.length !== ref.data.length) {
        console.error(`SHAPE MISMATCH: keras ${ref.shape.join('x')} vs tfjs ${out.shape.join('x')}`);
        process.exit(1);
    }

    let maxDiff = 0;
    for (let i = 0; i < ref.data.length; i++) {
        maxDiff = Math.max(maxDiff, Math.abs(ref.data[i] - got[i]));
    }

    console.log(`  keras shape ${ref.shape.join('x')}   tfjs shape ${out.shape.join('x')}`);
    console.log(`  max |keras - tfjs| = ${maxDiff.toExponential(3)}`);

    const ok = maxDiff < 1e-4;
    console.log(ok ? '  ROUND-TRIP OK' : '  ROUND-TRIP MISMATCH (numerics differ)');
    process.exit(ok ? 0 : 1);
}

main().catch(e => { console.error(e); process.exit(2); });
