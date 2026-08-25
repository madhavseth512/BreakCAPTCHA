/**
 * Measure detector.js against the page corpus in headless Chrome.
 *
 * The model's accuracy was measured; the detector's never was. It either finds
 * the right <img> and the right <input> on a page or the extension does nothing
 * useful — and on `no_captcha.html`, finding anything at all is a bug, because
 * the extension auto-solves on every page by default.
 *
 * detector.js is injected verbatim (it only touches DOM APIs, no chrome.*), so
 * this exercises the shipped file rather than a copy that can drift from it.
 *
 * Usage:
 *   node test_detection.mjs
 *   node test_detection.mjs --keep-open     (headful, for debugging a failure)
 */

import fs from 'node:fs';
import path from 'node:path';
import url from 'node:url';
import puppeteer from 'puppeteer-core';

const HERE = path.dirname(url.fileURLToPath(import.meta.url));
const PAGES = path.join(HERE, 'pages');
// --detector <path> runs the corpus against a different detector build. Used to
// prove these pages actually FAIL against the pre-fix detector: a regression
// test that cannot fail is not a regression test.
function detectorPath() {
    const i = process.argv.indexOf('--detector');
    if (i >= 0 && process.argv[i + 1]) return path.resolve(process.argv[i + 1]);
    return path.join(HERE, '..', 'extension', 'detector.js');
}
const DETECTOR = detectorPath();
const RESULTS = path.join(HERE, 'results');

const CHROME_PATHS = [
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
];

function findChrome() {
    for (const p of CHROME_PATHS) if (fs.existsSync(p)) return p;
    throw new Error(`Chrome not found. Looked in:\n  ${CHROME_PATHS.join('\n  ')}`);
}

/** Does the detected element match what the manifest expected? */
function matches(found, expect) {
    if (expect.id !== undefined && expect.id !== null) return found?.id === expect.id;
    if (expect.cls) return (found?.className || '').split(/\s+/).includes(expect.cls);
    if (expect.srcContains) return (found?.src || '').includes(expect.srcContains);
    if (expect.name) return found?.name === expect.name;
    return found === null;  // expected nothing
}

function describeExpect(e) {
    if (e.id) return `#${e.id}`;
    if (e.cls) return `.${e.cls}`;
    if (e.srcContains) return `src~${e.srcContains}`;
    if (e.name) return `[name=${e.name}]`;
    return '(nothing)';
}

async function main() {
    const headful = process.argv.includes('--keep-open');
    const manifest = JSON.parse(fs.readFileSync(path.join(PAGES, 'manifest.json'), 'utf8'));
    const detectorSrc = fs.readFileSync(DETECTOR, 'utf8');
    console.log(`detector: ${DETECTOR}`);

    const browser = await puppeteer.launch({
        executablePath: findChrome(),
        headless: headful ? false : 'new',
        args: ['--no-sandbox', '--allow-file-access-from-files'],
    });

    const rows = [];
    try {
        for (const entry of manifest) {
            const page = await browser.newPage();
            const fileUrl = url.pathToFileURL(path.join(PAGES, entry.file)).href;
            await page.goto(fileUrl, { waitUntil: 'networkidle0' });

            // Mirrors content.js's debounce, and covers the AJAX-injection page.
            await new Promise(r => setTimeout(r, entry.waitMs ?? 450));

            await page.evaluate(detectorSrc);

            const found = await page.evaluate(() => {
                const imgs = findCaptchaImages();
                if (!imgs.length) return { image: null, input: null, imageCount: 0 };
                const img = imgs[0];
                const input = findCaptchaInput(img);
                return {
                    imageCount: imgs.length,
                    image: { id: img.id, className: img.className, src: img.src },
                    input: input
                        ? { id: input.id, name: input.name, type: input.type || '' }
                        : null,
                };
            });

            const expectImage = {
                id: entry.expectImageId,
                cls: entry.expectImageClass,
                srcContains: entry.expectImageSrcContains,
            };
            const expectInput = {
                id: entry.expectInputId,
                name: entry.expectInputName,
            };
            const wantsNothing = !entry.expectImageId && !entry.expectImageClass
                && !entry.expectImageSrcContains;

            const imageOk = wantsNothing
                ? found.image === null
                : matches(found.image, expectImage);
            const inputOk = wantsNothing
                ? found.input === null
                : matches(found.input, expectInput);

            rows.push({
                file: entry.file, desc: entry.desc, wantsNothing,
                imageOk, inputOk, pass: imageOk && inputOk,
                found, expectImage: describeExpect(expectImage),
                expectInput: describeExpect(expectInput),
            });

            await page.close();
        }
    } finally {
        if (!headful) await browser.close();
    }

    report(rows);
}

function report(rows) {
    const pass = rows.filter(r => r.pass).length;

    console.log('\n=== detector.js against the page corpus ===\n');
    for (const r of rows) {
        const mark = r.pass ? 'PASS' : 'FAIL';
        console.log(`[${mark}] ${r.file}`);
        console.log(`       ${r.desc}`);
        if (!r.pass) {
            const gotImg = r.found.image
                ? `#${r.found.image.id || '-'} .${r.found.image.className || '-'}`
                : '(none)';
            const gotIn = r.found.input
                ? `#${r.found.input.id || '-'} [name=${r.found.input.name || '-'}]`
                : '(none)';
            if (!r.imageOk) console.log(`       image: expected ${r.expectImage}, got ${gotImg}`);
            if (!r.inputOk) console.log(`       input: expected ${r.expectInput}, got ${gotIn}`);
        }
    }

    // Detection-as-classification, counting each page once.
    const positives = rows.filter(r => !r.wantsNothing);
    const negatives = rows.filter(r => r.wantsNothing);
    const tp = positives.filter(r => r.pass).length;
    const fn = positives.length - tp;
    const fp = negatives.filter(r => r.found.image !== null).length;
    const precision = tp + fp ? tp / (tp + fp) : 1;
    const recall = positives.length ? tp / positives.length : 1;

    console.log(`\n${pass}/${rows.length} pages fully correct`);
    console.log(`  true positives  ${tp}`);
    console.log(`  false negatives ${fn}`);
    console.log(`  false positives ${fp}  (detections on the no-CAPTCHA page)`);
    console.log(`  precision ${(precision * 100).toFixed(1)}%   recall ${(recall * 100).toFixed(1)}%`);

    fs.mkdirSync(RESULTS, { recursive: true });
    const md = [
        '# Detection Results\n',
        '`detector.js` run against the page corpus in headless Chrome. Each page',
        'asserts both halves of the job: the right `<img>` **and** the right',
        '`<input>`. `no_captcha.html` asserts that nothing is detected at all.\n',
        '| Page | Image | Input | Result | What it covers |',
        '|---|:--:|:--:|:--:|---|',
        ...rows.map(r =>
            `| \`${r.file}\` | ${r.imageOk ? 'ok' : 'X'} | ${r.inputOk ? 'ok' : 'X'} | ` +
            `${r.pass ? '**PASS**' : '**FAIL**'} | ${r.desc} |`),
        '',
        `**${pass}/${rows.length} pages fully correct** — precision ` +
        `${(precision * 100).toFixed(1)}%, recall ${(recall * 100).toFixed(1)}% ` +
        `(${fp} false positive${fp === 1 ? '' : 's'}).`,
        '',
    ].join('\n');
    fs.writeFileSync(path.join(RESULTS, 'detection_results.md'), md);
    console.log(`\nWritten -> ${path.join(RESULTS, 'detection_results.md')}`);

    process.exitCode = pass === rows.length ? 0 : 1;
}

main().catch(e => { console.error('detection test failed:', e); process.exit(2); });
