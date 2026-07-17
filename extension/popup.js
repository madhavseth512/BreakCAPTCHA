'use strict';

// No TF.js here — inference lives in the background worker. The popup only:
//   1. reflects/edits the auto-solve toggle (chrome.storage.local),
//   2. shows the last decoded result,
//   3. triggers a manual "Solve now" via the content script.

const toggle   = document.getElementById('enabledToggle');
const solveBtn = document.getElementById('solveBtn');
const status   = document.getElementById('status');
const last     = document.getElementById('last');

// Initialize UI from stored state.
chrome.storage.local.get(['enabled', 'lastResult'], (data) => {
    toggle.checked = data.enabled !== false;  // default on
    if (data.lastResult) last.innerHTML = `Last: <b>${_escape(data.lastResult)}</b>`;
});

toggle.addEventListener('change', () => {
    chrome.storage.local.set({ enabled: toggle.checked });
});

solveBtn.addEventListener('click', async () => {
    status.style.color = '#aaa';
    status.textContent = 'Solving...';
    try {
        const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
        const res = await chrome.tabs.sendMessage(tab.id, { action: 'solveNow' });

        if (res && res.ok) {
            status.textContent = `Result: ${res.text}`;
            status.style.color = '#2ecc71';
            last.innerHTML = `Last: <b>${_escape(res.text)}</b>`;
        } else {
            status.textContent = (res && res.error) || 'Could not solve.';
            status.style.color = '#e74c3c';
        }
    } catch (err) {
        // sendMessage rejects when no content script is listening on the tab.
        status.textContent = String(err.message).includes('Receiving end does not exist')
            ? 'Reload the page and try again.'
            : `Error: ${err.message}`;
        status.style.color = '#e74c3c';
    }
});

function _escape(s) {
    return String(s).replace(/[<>&]/g, c => ({ '<': '&lt;', '>': '&gt;', '&': '&amp;' }[c]));
}
