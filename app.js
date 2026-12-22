// Pet Photo Coach: scores pet photos in the browser with onnxruntime-web.
// No photo leaves the device. Payments are simulated (demo mode).

const CONFIG = {
  // The first file that exists is used: put the small int8 model first.
  modelFiles: ['model/photo_scorer_int8.onnx', 'model/photo_scorer_onepass.onnx', 'model/photo_scorer.onnx'],
  infoFile: 'model/photo_scorer_info.json',
  ortCdn: 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/',
  size: 224,            // the model expects the whole photo stretched to 224 x 224
  freeLimit: 3,
  proLimit: 12,
  clearGap: 15,         // percentile points between 1st and 2nd photo needed to call it a clear winner
  feeRate: 0.03,        // assumed payment-provider fee for the demo ledger
};

const $ = (id) => document.getElementById(id);
const state = { session: null, info: null, photos: [], busy: false };

// ---------- small storage helpers (storage can be unavailable; the app still works) ----------
const store = {
  get(key, fallback) { try { const v = localStorage.getItem(key); return v === null ? fallback : JSON.parse(v); } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* ignore */ } },
};
const isPro = () => store.get('ppc_pro', false) === true;
const limit = () => (isPro() ? CONFIG.proLimit : CONFIG.freeLimit);

// ---------- model loading ----------
async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = Number(res.headers.get('content-length')) || 0;
  if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const chunks = []; let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length; onProgress(got / total);
  }
  const out = new Uint8Array(got); let pos = 0;
  for (const c of chunks) { out.set(c, pos); pos += c.length; }
  return out;
}

async function loadModel() {
  setStatus('Loading the photo model…', 0);
  ort.env.wasm.wasmPaths = CONFIG.ortCdn;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

  const infoRes = await fetch(CONFIG.infoFile);
  if (!infoRes.ok) throw new Error(`Missing ${CONFIG.infoFile}`);
  state.info = await infoRes.json();
  if (!Array.isArray(state.info.score_percentiles) || state.info.score_percentiles.length !== 101) {
    throw new Error('photo_scorer_info.json has no score_percentiles');
  }
  const acc = state.info.pair_accuracy_gap20;
  if (typeof acc === 'number') $('pairAcc').textContent = `about ${Math.round(acc * 100)}%`;

  let lastError = null;
  for (const file of CONFIG.modelFiles) {
    try {
      const head = await fetch(file, { method: 'HEAD' });
      if (!head.ok) continue;
      const bytes = await fetchWithProgress(file, (p) => setStatus(`Loading the photo model… ${Math.round(p * 100)}%`, p));
      setStatus('Starting the model…', 1);
      state.session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      state.modelFile = file;
      return;
    } catch (e) { lastError = e; console.warn('model load failed for', file, e); }
  }
  throw lastError || new Error('No model file found in the model/ folder');
}

// ---------- photo preparation: whole photo stretched to 224 x 224, RGB, 0-1, channels first ----------
async function photoToTensor(file) {
  const bmp = await createImageBitmap(file);           // browsers apply the photo's EXIF rotation
  // shrink in halves first, so a big photo is averaged smoothly instead of sampled (closer to the training resize)
  let src = bmp, w = bmp.width, h = bmp.height;
  while (w / 2 >= CONFIG.size * 2 && h / 2 >= CONFIG.size * 2) {
    w = Math.round(w / 2); h = Math.round(h / 2);
    const c = new OffscreenCanvas(w, h); const g = c.getContext('2d');
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high'; g.drawImage(src, 0, 0, w, h);
    src = c;
  }
  const S = CONFIG.size;
  const canvas = new OffscreenCanvas(S, S); const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(src, 0, 0, S, S);
  bmp.close?.();
  const rgba = ctx.getImageData(0, 0, S, S).data;
  const data = new Float32Array(3 * S * S);
  for (let i = 0, p = 0; i < S * S; i++, p += 4) {
    data[i] = rgba[p] / 255; data[S * S + i] = rgba[p + 1] / 255; data[2 * S * S + i] = rgba[p + 2] / 255;
  }
  return new ort.Tensor('float32', data, [1, 3, S, S]);
}

async function scorePhoto(file) {
  const input = await photoToTensor(file);
  const out = await state.session.run({ [state.session.inputNames[0]]: input });
  return out[state.session.outputNames[0]].data[0];
}

// percentile = share of reference photos with a lower score (same rule as the notebook)
function percentile(score) {
  const p = state.info.score_percentiles;
  let n = 0; while (n < p.length && p[n] < score) n++;
  return Math.max(0, Math.min(100, n));
}

// ---------- UI ----------
function setStatus(text, progress) {
  $('statusText').textContent = text;
  const bar = $('loadBar');
  if (progress === null) bar.hidden = true;
  else { bar.hidden = false; bar.firstElementChild.style.width = `${Math.round(progress * 100)}%`; }
}

function renderPlan() {
  const pro = isPro();
  $('planPill').textContent = pro ? 'Pro' : 'Free';
  $('planPill').classList.toggle('pro', pro);
  $('planText').textContent = `Compare up to ${limit()} photos per pet.` + (pro ? ' Thank you for supporting rescue animals!' : '');
  $('proBtn').textContent = pro ? 'Donate again' : 'Unlock Pro Coach';
}

function renderMoney() {
  const gifts = store.get('ppc_donations', []);
  const gross = gifts.reduce((a, b) => a + b, 0);
  const fees = gross * CONFIG.feeRate;
  const fmt = (v) => `RM ${v.toFixed(2)}`;
  $('mDonations').textContent = gifts.length;
  $('mGross').textContent = fmt(gross);
  $('mFees').textContent = fmt(fees);
  $('mNet').textContent = fmt(gross - fees);
}

function renderResults() {
  const grid = $('grid');
  grid.replaceChildren();
  const done = state.photos.filter((p) => p.score !== null).sort((a, b) => b.score - a.score);
  $('results').hidden = state.photos.length === 0;
  $('clearBtn').disabled = state.photos.length === 0 || state.busy;

  const verdict = $('verdict');
  if (state.busy) verdict.textContent = `Scoring photo ${done.length + 1} of ${state.photos.length}…`;
  else if (done.length === 1) verdict.textContent = `This photo is better than ${done[0].pct}% of PetFinder photos. Add more photos of the same pet to compare.`;
  else if (done.length > 1) {
    const gap = done[0].pct - done[1].pct;
    verdict.textContent = gap >= CONFIG.clearGap
      ? `Clear winner: put photo 1 first. It ranks ${gap} percentile points above the next one.`
      : `Close call: photos 1 and 2 score almost the same, so either works as the first photo. Pick the one you like best.`;
  }
  const clear = done.length > 1 && done[0].pct - done[1].pct >= CONFIG.clearGap;
  // photos clearly weaker than the best one (same gap rule as "clear winner"): advise against using them first
  const weak = (p) => done.length > 1 && p !== done[0] && done[0].pct - p.pct >= CONFIG.clearGap;
  const nWeak = done.filter(weak).length;
  if (!state.busy && nWeak) verdict.textContent += ` ${nWeak} photo${nWeak > 1 ? 's are' : ' is'} clearly weaker than your best: avoid ${nWeak > 1 ? 'them' : 'it'} as the first photo.`;

  done.forEach((p, i) => {
    const card = document.createElement('div');
    card.className = 'photo' + (i === 0 && clear ? ' best' : '') + (weak(p) ? ' weak' : '');
    const img = document.createElement('img'); img.src = p.url; img.alt = `Photo ${i + 1}`;
    const rank = document.createElement('span'); rank.className = 'rank'; rank.textContent = i === 0 && clear ? '1 · show first' : String(i + 1);
    const meta = document.createElement('div'); meta.className = 'meta';
    const pct = document.createElement('div'); pct.className = 'pct'; pct.textContent = `Better than ${p.pct}% of photos`;
    const meter = document.createElement('div'); meter.className = 'meter';
    const fill = document.createElement('i'); fill.style.width = `${p.pct}%`; meter.append(fill);
    const sc = document.createElement('div'); sc.className = 'small'; sc.textContent = `score ${p.score.toFixed(1)}`;
    const name = document.createElement('div'); name.className = 'small name'; name.textContent = p.file.name; name.title = p.file.name;
    meta.append(pct, meter, sc, name);
    if (weak(p)) { const tag = document.createElement('div'); tag.className = 'avoid'; tag.textContent = 'Avoid as first photo'; meta.prepend(tag); } card.append(img, rank, meta); grid.append(card);
  });
}

function showNotice(text) {
  const n = $('limitNotice');
  n.hidden = !text; n.textContent = text || '';
}

async function addFiles(fileList) {
  if (!state.session || state.busy) return;
  const images = [...fileList].filter((f) => /^image\/(jpeg|png|webp)$/.test(f.type));
  const skippedType = fileList.length - images.length;
  const room = limit() - state.photos.length;
  const accepted = images.slice(0, Math.max(0, room));
  const notes = [];
  if (skippedType) notes.push(`${skippedType} file(s) skipped: only JPEG, PNG and WebP photos are supported.`);
  if (images.length > accepted.length) {
    notes.push(isPro() ? `Pro Coach compares up to ${CONFIG.proLimit} photos; ${images.length - accepted.length} were not added.`
                       : `The free plan compares up to ${CONFIG.freeLimit} photos. Unlock Pro Coach with a donation to compare up to ${CONFIG.proLimit}.`);
  }
  showNotice(notes.join(' '));
  if (!accepted.length) return;

  for (const file of accepted) state.photos.push({ file, url: URL.createObjectURL(file), score: null, pct: null });
  state.busy = true; renderResults();
  for (const p of state.photos.filter((x) => x.score === null)) {
    try {
      p.score = await scorePhoto(p.file);
      p.pct = percentile(p.score);
    } catch (e) {
      console.error(e);
      URL.revokeObjectURL(p.url);
      state.photos = state.photos.filter((x) => x !== p);
      showNotice(`Could not read ${p.file.name}. Try another photo.`);
    }
    renderResults();
  }
  state.busy = false; renderResults();
}

function clearPhotos() {
  state.photos.forEach((p) => URL.revokeObjectURL(p.url));
  state.photos = []; showNotice(''); renderResults();
}

function setupDonation() {
  const dlg = $('proDialog');
  let amount = 10;
  dlg.querySelectorAll('[data-amount]').forEach((b) => b.addEventListener('click', () => {
    amount = Number(b.dataset.amount);
    dlg.querySelectorAll('[data-amount]').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
  }));
  $('proBtn').addEventListener('click', () => (dlg.showModal ? dlg.showModal() : dlg.setAttribute('open', '')));
  $('payBtn').addEventListener('click', () => {
    // Demo only: a live version would redirect to the payment provider's checkout and unlock Pro
    // only after the provider confirms the payment to the server (never trust the browser alone).
    const gifts = store.get('ppc_donations', []); gifts.push(amount); store.set('ppc_donations', gifts);
    store.set('ppc_pro', true);
    dlg.close(); renderPlan(); renderMoney(); showNotice('');
  });
}

function setupDrop() {
  const drop = $('drop'), input = $('fileInput');
  input.addEventListener('change', () => { addFiles(input.files); input.value = ''; });
  ['dragenter', 'dragover'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', (e) => addFiles(e.dataTransfer.files));
  $('clearBtn').addEventListener('click', clearPhotos);
}

async function main() {
  renderPlan(); renderMoney(); setupDrop(); setupDonation();
  $('fileInput').disabled = true;
  try {
    await loadModel();
    $('drop').setAttribute('aria-disabled', 'false');
    $('fileInput').disabled = false;
    setStatus('Ready. The model runs on this device.', null);
  } catch (e) {
    console.error(e);
    setStatus(`Could not load the model: ${e.message}. Check the model/ folder (see README).`, null);
  }
}

if (typeof ort === 'undefined') {
  document.addEventListener('DOMContentLoaded', () => setStatus('Could not load onnxruntime-web from the CDN. Check the internet connection.', null));
} else {
  main();
}
