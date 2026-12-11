import { BrainViewer, renderTimelineSvg } from './brainViewer.js';
import {
  analyzePortraitLocally,
  applyObserverProfile,
  buildComparisonFromResults,
  warmupPerceptionModels,
  classifyHaloTier,
  composeObserverProfileId,
  parseObserverProfileId,
} from './localAnalyzer.js';
import {
  buildShareUrl,
  parseShareHash,
  renderBasicBrainEmotionMap,
  renderShareEmbedCard,
} from './shareCard.js';

const IS_STATIC_MODE =
  document.querySelector('meta[name="perception-mode"]')?.content === 'static';

const RING_CIRCUMFERENCE = 2 * Math.PI * 42; // r=42 -> 263.89
const MAX_MULTISHOT_FILES = 12;
const OBSERVER_PICKER_IDS = [
  'single-observer-picker',
  'res-observer-picker',
  'compare-observer-picker',
  'multi-res-observer-picker',
];
const OBSERVER_GENDER_CHOICES = [
  { id: 'female', label: 'Women' },
  { id: 'male', label: 'Men' },
  { id: 'nonbinary', label: 'Non-Binary / LGBTQ+' },
];
const OBSERVER_RACE_CHOICES = [
  { id: 'black', label: 'Black / African' },
  { id: 'east_asian', label: 'East Asian' },
  { id: 'hispanic_latino', label: 'Hispanic / Latino' },
  { id: 'middle_eastern', label: 'Middle Eastern / MENA' },
  { id: 'south_asian', label: 'South Asian' },
  { id: 'white_european', label: 'White / European' },
];

const state = {
  mode: 'single',
  observerGender: 'any',
  observerRace: 'any',
  observerProfileId: 'typical',
  meshData: null,
  meshPromise: null,
  singleViewer: null,
  compareViewer: null,
  singleFile: null,
  singleObjectUrl: null,
  currentPortraitSrc: null,
  multiFiles: [], // [{ id, file, url, name }]
  multiRanked: [], // [{ id, label, src, result }] sorted worst -> best
  multiSelectedA: 0,
  multiSelectedB: 1,
  activeSingleSampleId: null,
  activeCompareSetId: null,
  currentSingleResult: null,
  sharedEmbedData: null,
  shareBrainSnapshot: null,
  viewLayer: 'emotion', // 'emotion' | 'benefit' | 'bold'
  renderSingle: 'glass', // 'glass' | 'xray' | 'solid'
  renderCompare: 'glass',
  tractsSingle: true,
  tractsCompare: true,
  pinsVisible: true,
  splitSingle: false,
  splitCompare: false,
};

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function ordinalSuffix(val) {
  const n = Math.round(Number(val) || 0);
  const mod100 = n % 100;
  if (mod100 >= 11 && mod100 <= 13) return 'th';
  return ({ 1: 'st', 2: 'nd', 3: 'rd' })[n % 10] || 'th';
}

function formatOrdinal(val) {
  const n = Math.round(Number(val) || 0);
  return `${n}${ordinalSuffix(n)}`;
}

function scoreToScalePct(score10) {
  return Math.max(2, Math.min(98, ((Number(score10) - 1.5) / (9.6 - 1.5)) * 100));
}

const LUMINOUS_DARK_HEX = {
  '#c8523d': '#ff8668',
  '#d15b43': '#ff8668',
  '#1f7a73': '#4ee2cf',
  '#45856f': '#6ee7b7',
  '#2f5fa3': '#72b4ff',
  '#4b5ca8': '#96b4ff',
  '#c27829': '#ffb85c',
  '#b3546c': '#ff85a8',
  '#8a526e': '#e896bd',
  '#646d7a': '#cbd5e1',
};

function luminousColor(hex) {
  const clean = String(hex || '#c8523d').toLowerCase();
  return LUMINOUS_DARK_HEX[clean] || clean;
}

async function getBrainMesh() {
  if (state.meshData) return state.meshData;
  if (!state.meshPromise) {
    const meshUrl = IS_STATIC_MODE ? './data/brain_mesh.json' : '/api/brain-mesh';
    state.meshPromise = fetch(meshUrl)
      .then((res) => {
        if (!res.ok) throw new Error('Failed to load fsaverage5 mesh');
        return res.json();
      })
      .then((data) => {
        state.meshData = data;
        return data;
      });
  }
  return state.meshPromise;
}

function setMode(mode) {
  state.mode = mode;
  closeAllObserverPickers();
  const isSingle = mode === 'single';
  $('view-single').classList.toggle('hidden', !isSingle);
  $('view-compare').classList.toggle('hidden', isSingle);
  $('tab-single').classList.toggle('active', isSingle);
  $('tab-single').setAttribute('aria-pressed', String(isSingle));
  $('tab-compare').classList.toggle('active', !isSingle);
  $('tab-compare').setAttribute('aria-pressed', String(!isSingle));

  requestAnimationFrame(() => {
    if (isSingle && state.singleViewer) state.singleViewer._handleResize();
    if (!isSingle && state.compareViewer) state.compareViewer._handleResize();
  });
}

function formatObserverTriggerLabel(gender, race) {
  const gObj = OBSERVER_GENDER_CHOICES.find((x) => x.id === gender);
  const rObj = OBSERVER_RACE_CHOICES.find((x) => x.id === race);
  if (gObj && rObj) return `${gObj.label} · ${rObj.label}`;
  if (gObj) return gObj.label;
  if (rObj) return rObj.label;
  return 'Typical Brain';
}

function closeAllObserverPickers(exceptId = null) {
  for (const id of OBSERVER_PICKER_IDS) {
    if (id === exceptId) continue;
    const root = $(id);
    if (!root) continue;
    root.classList.remove('is-open');
    root.querySelector('.observer-picker-popover')?.classList.add('hidden');
    root.querySelector('.observer-picker-trigger')?.setAttribute('aria-expanded', 'false');
    root.closest('.observer-perspective-bar, .multi-graph-head')?.classList.remove('has-open-picker');
    root.closest('.upload-panel, .score-panel, .multi-graph-panel')?.classList.remove('has-open-picker');
  }
}

function buildObserverPickerMarkup(pickerId) {
  const genderHtml = OBSERVER_GENDER_CHOICES.map(
    (g) => `
      <button
        type="button"
        class="observer-pill-opt"
        role="checkbox"
        aria-checked="false"
        data-obs-kind="gender"
        data-obs-val="${g.id}"
      >
        <span class="observer-pill-check" aria-hidden="true">✓</span>
        <span>${escapeHtml(g.label)}</span>
      </button>`
  ).join('');

  const raceHtml = OBSERVER_RACE_CHOICES.map(
    (r) => `
      <button
        type="button"
        class="observer-pill-opt"
        role="checkbox"
        aria-checked="false"
        data-obs-kind="race"
        data-obs-val="${r.id}"
      >
        <span class="observer-pill-check" aria-hidden="true">✓</span>
        <span>${escapeHtml(r.label)}</span>
      </button>`
  ).join('');

  return `
    <button
      type="button"
      class="observer-picker-trigger"
      id="${pickerId}-trigger"
      aria-haspopup="dialog"
      aria-expanded="false"
      aria-label="Choose observer perspective (up to 1 gender and 1 race/culture)"
    >
      <span class="observer-picker-trigger-main">
        <span class="observer-picker-dot hidden" aria-hidden="true"></span>
        <span class="observer-picker-label">Typical Brain</span>
      </span>
      <svg class="observer-picker-caret" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <polyline points="6 9 12 15 18 9" />
      </svg>
    </button>
    <div class="observer-picker-popover hidden" id="${pickerId}-popover" role="dialog" aria-label="Observer brain perspective">
      <div class="observer-popover-head">
        <span class="observer-popover-title">Observer Brain</span>
        <button type="button" class="micro-reset-btn observer-popover-reset hidden">Reset</button>
      </div>
      <div class="observer-popover-section">
        <div class="observer-section-head">
          <span>Gender</span>
          <span class="observer-section-rule">Optional · up to 1</span>
        </div>
        <div class="observer-pill-grid gender-grid">${genderHtml}</div>
      </div>
      <div class="observer-popover-section">
        <div class="observer-section-head">
          <span>Race / Culture</span>
          <span class="observer-section-rule">Optional · up to 1</span>
        </div>
        <div class="observer-pill-grid">${raceHtml}</div>
      </div>
      <p class="observer-popover-foot">
        Select up to 1 gender and/or 1 race · None = Typical Brain
      </p>
    </div>`;
}

function setupObserverPickers() {
  for (const id of OBSERVER_PICKER_IDS) {
    const root = $(id);
    if (!root) continue;
    root.innerHTML = buildObserverPickerMarkup(id);

    const trigger = root.querySelector('.observer-picker-trigger');
    const popover = root.querySelector('.observer-picker-popover');
    const resetBtn = root.querySelector('.observer-popover-reset');

    trigger?.addEventListener('click', (e) => {
      e.stopPropagation();
      const willOpen = !root.classList.contains('is-open');
      closeAllObserverPickers(willOpen ? id : null);
      root.classList.toggle('is-open', willOpen);
      popover?.classList.toggle('hidden', !willOpen);
      trigger.setAttribute('aria-expanded', String(willOpen));
      root.closest('.observer-perspective-bar, .multi-graph-head')?.classList.toggle('has-open-picker', willOpen);
      root.closest('.upload-panel, .score-panel, .multi-graph-panel')?.classList.toggle('has-open-picker', willOpen);
    });

    popover?.addEventListener('click', (e) => {
      e.stopPropagation();
    });

    root.querySelectorAll('.observer-pill-opt').forEach((optBtn) => {
      optBtn.addEventListener('click', () => {
        const kind = optBtn.dataset.obsKind;
        const val = optBtn.dataset.obsVal;
        if (kind === 'gender') {
          const nextGender = state.observerGender === val ? 'any' : val;
          handleObserverProfileChange(composeObserverProfileId(nextGender, state.observerRace));
        } else if (kind === 'race') {
          const nextRace = state.observerRace === val ? 'any' : val;
          handleObserverProfileChange(composeObserverProfileId(state.observerGender, nextRace));
        }
      });
    });

    resetBtn?.addEventListener('click', () => {
      handleObserverProfileChange('typical');
    });
  }

  document.addEventListener('click', () => closeAllObserverPickers());
}

function syncObserverSelectors(profileId) {
  const { gender, race } = parseObserverProfileId(profileId);
  state.observerGender = gender;
  state.observerRace = race;
  state.observerProfileId = composeObserverProfileId(gender, race);
  const isCustom = gender !== 'any' || race !== 'any';
  const label = formatObserverTriggerLabel(gender, race);

  for (const id of OBSERVER_PICKER_IDS) {
    const root = $(id);
    if (!root) continue;
    const trigger = root.querySelector('.observer-picker-trigger');
    const labelEl = root.querySelector('.observer-picker-label');
    const dotEl = root.querySelector('.observer-picker-dot');
    const resetBtn = root.querySelector('.observer-popover-reset');

    if (labelEl) labelEl.textContent = label;
    if (trigger) trigger.classList.toggle('is-active-filter', isCustom);
    if (dotEl) dotEl.classList.toggle('hidden', !isCustom);
    if (resetBtn) resetBtn.classList.toggle('hidden', !isCustom);

    root.querySelectorAll('.observer-pill-opt').forEach((optBtn) => {
      const kind = optBtn.dataset.obsKind;
      const val = optBtn.dataset.obsVal;
      const selected = (kind === 'gender' && val === gender) || (kind === 'race' && val === race);
      optBtn.classList.toggle('is-selected', selected);
      optBtn.setAttribute('aria-checked', String(selected));
    });
  }
}

function updateObserverNoteUI(result) {
  const noteEl = $('res-observer-note');
  const deltaEl = $('res-observer-delta');
  const resetBtn = $('btn-reset-observer');
  const obs = result?.observer_profile;
  const isTypical = !obs || obs.id === 'typical';

  if (resetBtn) {
    resetBtn.classList.toggle('hidden', isTypical);
  }
  if (deltaEl) {
    if (isTypical) {
      deltaEl.classList.add('hidden');
      deltaEl.classList.remove('pos', 'neg');
    } else {
      const rawDelta = Number(result?.vs_typical_delta ?? 0);
      const d = Number.isFinite(rawDelta) ? Number(rawDelta.toFixed(1)) : 0;
      deltaEl.classList.remove('hidden', 'pos', 'neg');
      if (d > 0.04) {
        deltaEl.textContent = `+${d.toFixed(1)} vs Typical`;
        deltaEl.classList.add('pos');
      } else if (d < -0.04) {
        deltaEl.textContent = `${d.toFixed(1)} vs Typical`;
        deltaEl.classList.add('neg');
      } else {
        deltaEl.textContent = 'Same as Typical';
      }
    }
  }

  if (!noteEl) return;
  if (isTypical) {
    noteEl.textContent =
      'Population-average stimulus-response model (PSA001 N = 11,570 across 41 countries).';
    return;
  }
  const cite = obs.citation ? ` · ${obs.citation}` : '';
  const summary = String(
    obs.halo_summary || `Calibrated ${obs.short_label || obs.label} cortical perception weights.`
  ).replace(/\.+$/, '');
  noteEl.textContent = `${summary}${cite}`;
}

async function handleObserverProfileChange(profileId) {
  const nextId = profileId || 'typical';
  state.observerProfileId = nextId;
  syncObserverSelectors(nextId);

  const hasSingle = Boolean(state.currentSingleResult?.base_signals);
  const hasMulti = state.multiRanked.length >= 2 && state.multiRanked.some((s) => s.result?.base_signals);
  if (!hasSingle && !hasMulti) return;

  try {
    const mesh = await getBrainMesh();
    if (hasSingle) {
      const reprojected = await applyObserverProfile(state.currentSingleResult, mesh, nextId);
      await renderSingleResults(reprojected, state.currentPortraitSrc, { preserveScroll: true });
    }
    if (hasMulti) {
      const updated = await Promise.all(
        state.multiRanked.map(async (item) => ({
          ...item,
          result: item.result?.base_signals
            ? await applyObserverProfile(item.result, mesh, nextId)
            : item.result,
        }))
      );
      await renderMultishotResults(updated, [], { preserveScroll: true });
    }
  } catch (err) {
    console.error('Failed to re-project observer brain perspective:', err);
  }
}

function setupDropzone(dropzoneEl, inputEl, onFileSelected) {
  ['dragenter', 'dragover'].forEach((evt) => {
    dropzoneEl.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzoneEl.classList.add('drag-over');
    });
  });

  ['dragleave', 'drop'].forEach((evt) => {
    dropzoneEl.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzoneEl.classList.remove('drag-over');
    });
  });

  dropzoneEl.addEventListener('drop', (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) onFileSelected(file);
  });

  inputEl.addEventListener('change', (e) => {
    const file = e.target.files?.[0];
    if (file) onFileSelected(file);
  });
}

function handleSingleFile(file) {
  if (state.singleObjectUrl) URL.revokeObjectURL(state.singleObjectUrl);
  state.singleFile = file;
  state.singleObjectUrl = URL.createObjectURL(file);
  state.activeSingleSampleId = null;

  document.querySelectorAll('#single-sample-chips .sample-chip').forEach((el) => {
    el.classList.remove('active');
  });

  $('single-preview-img').src = state.singleObjectUrl;
  $('single-preview-name').textContent = file.name || 'pasted-portrait.png';
  $('single-preview-size').textContent = `${(file.size / (1024 * 1024)).toFixed(2)} MB · Ready to simulate`;
  $('single-preview-stage').classList.remove('hidden');
}

function shortShotLabel(name, fallbackIdx) {
  const clean = String(name || '')
    .replace(/\.[^.]+$/, '')
    .replace(/[_-]+/g, ' ')
    .trim();
  if (!clean) return `Shot ${fallbackIdx + 1}`;
  return clean.length > 22 ? `${clean.slice(0, 20)}…` : clean;
}

let multiFileSeq = 0;

function addMultiFiles(fileList) {
  const incoming = Array.from(fileList || []).filter((f) => {
    if (!f) return false;
    if (f.type && f.type.startsWith('image/')) return true;
    return /\.(jpe?g|png|webp)$/i.test(f.name || '');
  });
  if (incoming.length === 0) return;

  state.activeCompareSetId = null;
  document.querySelectorAll('#compare-sample-chips .sample-chip').forEach((el) => {
    el.classList.remove('active');
  });

  for (const file of incoming) {
    if (state.multiFiles.length >= MAX_MULTISHOT_FILES) break;
    const isDup = state.multiFiles.some(
      (m) =>
        m.file.name === file.name &&
        m.file.size === file.size &&
        m.file.lastModified === file.lastModified
    );
    if (isDup) continue;
    const id = `ms_${++multiFileSeq}`;
    state.multiFiles.push({
      id,
      file,
      url: URL.createObjectURL(file),
      name: shortShotLabel(file.name, state.multiFiles.length),
    });
  }
  renderMultiQueue();
}

function removeMultiFile(id) {
  const idx = state.multiFiles.findIndex((m) => m.id === id);
  if (idx === -1) return;
  URL.revokeObjectURL(state.multiFiles[idx].url);
  state.multiFiles.splice(idx, 1);
  renderMultiQueue();
}

function clearMultiFiles() {
  for (const m of state.multiFiles) URL.revokeObjectURL(m.url);
  state.multiFiles = [];
  renderMultiQueue();
}

function renderMultiQueue() {
  const stage = $('multi-queue-stage');
  const grid = $('multi-queue-grid');
  const countEl = $('multi-queue-count');
  const subEl = $('multi-queue-sub');
  const btn = $('compare-analyze-btn');
  const n = state.multiFiles.length;

  stage.classList.toggle('hidden', n === 0);
  countEl.textContent = `${n} photo${n === 1 ? '' : 's'} selected`;
  subEl.textContent =
    n < 2
      ? 'Add at least 1 more photo to compare'
      : n >= MAX_MULTISHOT_FILES
        ? `Max ${MAX_MULTISHOT_FILES} photos per batch · Ready to rank worst → best`
        : 'Ready to rank from worst to best';

  btn.disabled = n < 2;
  btn.textContent = n >= 2 ? `Rank & Compare ${n} Photos` : 'Rank & Compare Photos';

  grid.innerHTML = state.multiFiles
    .map(
      (m) => `
      <div class="multi-queue-item">
        <img src="${escapeHtml(m.url)}" alt="${escapeHtml(m.name)}" />
        <span class="multi-queue-name" title="${escapeHtml(m.file.name)}">${escapeHtml(m.name)}</span>
        <button type="button" class="multi-queue-remove" data-remove-id="${escapeHtml(m.id)}" aria-label="Remove ${escapeHtml(m.name)}">&times;</button>
      </div>`
    )
    .join('');

  grid.querySelectorAll('.multi-queue-remove').forEach((rmBtn) => {
    rmBtn.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      removeMultiFile(rmBtn.dataset.removeId);
    });
  });
}

function setupMultiDropzone(dropzoneEl, inputEl) {
  ['dragenter', 'dragover'].forEach((evt) => {
    dropzoneEl.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzoneEl.classList.add('drag-over');
    });
  });

  ['dragleave', 'drop'].forEach((evt) => {
    dropzoneEl.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzoneEl.classList.remove('drag-over');
    });
  });

  dropzoneEl.addEventListener('drop', (e) => {
    if (e.dataTransfer?.files?.length) {
      addMultiFiles(e.dataTransfer.files);
    }
  });

  inputEl.addEventListener('change', (e) => {
    if (e.target.files?.length) {
      addMultiFiles(e.target.files);
    }
    inputEl.value = '';
  });

  $('btn-multi-add-more')?.addEventListener('click', () => inputEl.click());
  $('btn-multi-clear')?.addEventListener('click', clearMultiFiles);
}

async function pollJob(jobId, onUpdate) {
  while (true) {
    const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
    if (!res.ok) throw new Error(`Job check failed (${res.status})`);
    const data = await res.json();
    onUpdate(data);
    if (data.status === 'done') return data.result;
    if (data.status === 'error') throw new Error(data.error || 'Inference failed');
    await new Promise((r) => setTimeout(r, 420));
  }
}

function streamJobWithFallback(jobId, onUpdate) {
  if (typeof EventSource === 'undefined') {
    return pollJob(jobId, onUpdate);
  }
  return new Promise((resolve, reject) => {
    let settled = false;
    const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/stream`);

    es.onmessage = (evt) => {
      if (settled) return;
      try {
        const snap = JSON.parse(evt.data);
        onUpdate(snap);
        if (snap.status === 'done') {
          settled = true;
          es.close();
          resolve(snap.result);
        } else if (snap.status === 'error') {
          settled = true;
          es.close();
          reject(new Error(snap.error || 'Inference failed'));
        }
      } catch (_parseErr) {
        // Ignore transient malformed chunk
      }
    };

    es.onerror = () => {
      if (settled) return;
      settled = true;
      es.close();
      pollJob(jobId, onUpdate).then(resolve).catch(reject);
    };
  });
}

async function runSingleUploadAnalysis() {
  if (!state.singleFile) return;
  const btn = $('single-analyze-btn');
  const card = $('single-progress-card');
  btn.disabled = true;
  card.classList.remove('hidden');
  $('single-progress-stage').textContent = 'Analyzing photo...';
  $('single-progress-pct').textContent = '5%';
  $('single-progress-fill').style.width = '5%';
  $('single-progress-note').textContent =
    'Mapping facial cues, lighting, and simulated brain response locally.';

  let failed = false;
  try {
    let result;
    if (IS_STATIC_MODE) {
      const mesh = await getBrainMesh();
      result = await analyzePortraitLocally(
        state.singleFile,
        mesh,
        (snap) => {
          $('single-progress-stage').textContent = snap.message || 'Analyzing photo...';
          $('single-progress-pct').textContent = `${snap.progress}%`;
          $('single-progress-fill').style.width = `${snap.progress}%`;
        },
        state.observerProfileId
      );
    } else {
      const form = new FormData();
      form.append('image', state.singleFile);
      const res = await fetch('/api/analyze', { method: 'POST', body: form });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || 'Upload failed');
      }
      const { job_id } = await res.json();
      result = await streamJobWithFallback(job_id, (snap) => {
        $('single-progress-stage').textContent = snap.message || 'Simulating brain response...';
        $('single-progress-pct').textContent = `${snap.progress}%`;
        $('single-progress-fill').style.width = `${snap.progress}%`;
      });
    }

    dismissSharedEmbed(true);
    await renderSingleResults(result, state.singleObjectUrl);
  } catch (err) {
    failed = true;
    $('single-progress-stage').textContent = 'Portrait validation error';
    $('single-progress-note').textContent = err.message;
  } finally {
    btn.disabled = false;
    if (!failed) {
      setTimeout(() => card.classList.add('hidden'), 550);
    }
  }
}

async function runMultishotAnalysis() {
  if (state.multiFiles.length < 2) return;
  const btn = $('compare-analyze-btn');
  const card = $('compare-progress-card');
  btn.disabled = true;
  card.classList.remove('hidden');
  const total = state.multiFiles.length;
  $('compare-progress-stage').textContent = `Analyzing photo 1 of ${total}...`;
  $('compare-progress-pct').textContent = '3%';
  $('compare-progress-fill').style.width = '3%';
  $('compare-progress-note').textContent =
    'Scoring each photo locally and ordering results from worst to best.';

  let failed = false;
  try {
    const mesh = await getBrainMesh();
    const analyzed = [];
    const skipped = [];

    for (let i = 0; i < total; i++) {
      const item = state.multiFiles[i];
      const basePct = (i / total) * 100;
      const spanPct = 100 / total;
      try {
        let result;
        if (IS_STATIC_MODE) {
          result = await analyzePortraitLocally(
            item.file,
            mesh,
            (snap) => {
              const overall = Math.min(99, Math.round(basePct + (snap.progress / 100) * spanPct));
              $('compare-progress-stage').textContent = `Photo ${i + 1} of ${total} (${item.name}) · ${snap.message || 'Analyzing...'}`;
              $('compare-progress-pct').textContent = `${overall}%`;
              $('compare-progress-fill').style.width = `${overall}%`;
            },
            state.observerProfileId
          );
        } else {
          const form = new FormData();
          form.append('image', item.file);
          const res = await fetch('/api/analyze', { method: 'POST', body: form });
          if (!res.ok) {
            const err = await res.json().catch(() => ({}));
            throw new Error(err.detail || 'Upload failed');
          }
          const { job_id } = await res.json();
          result = await streamJobWithFallback(job_id, (snap) => {
            const overall = Math.min(99, Math.round(basePct + (snap.progress / 100) * spanPct));
            $('compare-progress-stage').textContent = `Photo ${i + 1} of ${total} (${item.name}) · ${snap.message || 'Simulating...'}`;
            $('compare-progress-pct').textContent = `${overall}%`;
            $('compare-progress-fill').style.width = `${overall}%`;
          });
        }
        analyzed.push({
          id: item.id,
          label: item.name,
          src: item.url,
          result,
        });
      } catch (itemErr) {
        skipped.push(`${item.name}: ${itemErr.message}`);
      }
    }

    if (analyzed.length < 2) {
      throw new Error(
        skipped.length
          ? `Need at least 2 valid portrait photos to compare. (${skipped.join(' · ')})`
          : 'Need at least 2 valid portrait photos to compare.'
      );
    }

    $('compare-progress-stage').textContent = `Ranked ${analyzed.length} photos (worst → best).`;
    $('compare-progress-pct').textContent = '100%';
    $('compare-progress-fill').style.width = '100%';
    await renderMultishotResults(analyzed, skipped);
  } catch (err) {
    failed = true;
    $('compare-progress-stage').textContent = 'Multishot comparison error';
    $('compare-progress-note').textContent = err.message;
  } finally {
    btn.disabled = state.multiFiles.length < 2;
    if (!failed) {
      setTimeout(() => card.classList.add('hidden'), 550);
    }
  }
}

function syncCameraPresetBtn(containerId, presetName) {
  if (!presetName) return;
  $(containerId)
    .querySelectorAll('.cam-btn')
    .forEach((b) => b.classList.toggle('active', b.dataset.preset === presetName));
}

function resetWaveUi() {
  const btn = $('btn-replay-wave');
  const badge = $('single-wave-badge');
  const scrubLabel = $('single-scrub-time');
  const resetPeakBtn = $('btn-reset-peak');
  if (btn) {
    btn.classList.remove('playing');
    btn.textContent = '▶ Replay';
  }
  if (badge) badge.classList.add('hidden');
  if (scrubLabel) scrubLabel.textContent = 'Peak (2–7s)';
  if (resetPeakBtn) resetPeakBtn.classList.add('hidden');
  if (state.currentSingleResult?.timeline) {
    renderTimelineSvg($('single-timeline-svg'), state.currentSingleResult.timeline, null);
  }
}

function syncSingleLayerUI(layer, activeRoiKey = null, activeEmoKey = null, activeBenefitKey = null) {
  state.viewLayer = layer;
  $('layer-bold-btn').classList.toggle('active', layer === 'bold');
  $('layer-benefit-btn').classList.toggle('active', layer === 'benefit');
  $('layer-emotion-btn').classList.toggle('active', layer === 'emotion');

  $('single-roi-grid').querySelectorAll('.roi-card').forEach((c) => {
    c.classList.toggle('spotlighted', layer === 'bold' && c.dataset.roiKey === activeRoiKey);
  });
  $('single-emotion-grid').querySelectorAll('.emotion-card').forEach((c) => {
    c.classList.toggle('spotlighted', layer === 'emotion' && c.dataset.emoKey === activeEmoKey);
  });
  $('single-benefit-grid').querySelectorAll('.benefit-card').forEach((c) => {
    c.classList.toggle('spotlighted', layer === 'benefit' && c.dataset.benefitKey === activeBenefitKey);
  });

  const legendLabel = $('single-legend-label');
  const legendBarWrap = $('single-legend-bar-wrap');
  if (layer === 'emotion') {
    legendLabel.textContent = 'Emotion circuits · Click pin or card to isolate';
    legendBarWrap.classList.add('hidden');
  } else if (layer === 'benefit') {
    legendLabel.textContent = 'Real-world impact circuits · Click pin or card';
    legendBarWrap.classList.add('hidden');
  } else {
    legendLabel.textContent = 'Peak brain activity (2–7s)';
    legendBarWrap.classList.remove('hidden');
  }

  const banner = $('single-insight-banner');
  const res = state.currentSingleResult;
  if (layer === 'benefit' && activeBenefitKey && res?.life_benefits) {
    const ben = res.life_benefits.find((b) => b.key === activeBenefitKey);
    if (ben) {
      banner.innerHTML =
        `<strong>${escapeHtml(ben.label)} (${Number(ben.score_100).toFixed(0)}/100 · ${escapeHtml(ben.tier_label)})</strong> · ` +
        `<span class="roi-code">${escapeHtml(ben.brain_regions)}</span><br>` +
        `${escapeHtml(ben.real_world_effect)}`;
      banner.classList.remove('hidden');
      syncCameraPresetBtn('single-cam-controls', ben.preset);
      return;
    }
  } else if (layer === 'emotion' && activeEmoKey && res?.emotion_map) {
    const emo = res.emotion_map.find((e) => e.key === activeEmoKey);
    if (emo) {
      banner.innerHTML =
        `<strong>${escapeHtml(emo.label)} (${Number(emo.intensity_pct).toFixed(0)}%)</strong> · ` +
        `<span class="roi-code">${escapeHtml(emo.brain_regions)}</span><br>` +
        `${escapeHtml(emo.insight)} <span style="color:var(--ink-muted)">(${escapeHtml(emo.facial_driver)})</span>`;
      banner.classList.remove('hidden');
      syncCameraPresetBtn('single-cam-controls', emo.preset);
      return;
    }
  } else if (layer === 'bold' && activeRoiKey && res?.rois) {
    const roi = res.rois.find((r) => r.key === activeRoiKey);
    if (roi) {
      banner.innerHTML =
        `<strong>${escapeHtml(roi.name)} (${escapeHtml(roi.region_code)})</strong> · ` +
        `<span class="roi-code">${formatOrdinal(roi.percentile)} pct (z = ${roi.z_score >= 0 ? '+' : ''}${roi.z_score.toFixed(2)})</span><br>` +
        `${escapeHtml(roi.description)}`;
      banner.classList.remove('hidden');
      syncCameraPresetBtn('single-cam-controls', roi.preset);
      return;
    }
  }
  banner.classList.add('hidden');
}

function activateRoiSpotlight(roiKey) {
  if (!state.singleViewer) return;
  resetWaveUi();
  const activeKey = state.singleViewer.setSpotlight(roiKey);
  syncSingleLayerUI('bold', activeKey, null, null);
}

function activateEmotionSpotlight(emoKey) {
  if (!state.singleViewer) return;
  resetWaveUi();
  const activeKey = state.singleViewer.setEmotionSpotlight(emoKey);
  syncSingleLayerUI('emotion', null, activeKey, null);
}

function activateBenefitSpotlight(benKey) {
  if (!state.singleViewer) return;
  resetWaveUi();
  const activeKey = state.singleViewer.setBenefitSpotlight(benKey);
  syncSingleLayerUI('benefit', null, null, activeKey);
}

async function renderSingleResults(result, portraitSrc, { preserveScroll = false } = {}) {
  state.currentSingleResult = result;
  state.currentPortraitSrc = portraitSrc;
  state.shareBrainSnapshot = null;

  const activeObsId = result.observer_profile?.id || state.observerProfileId || 'typical';
  state.observerProfileId = activeObsId;
  syncObserverSelectors(activeObsId);
  updateObserverNoteUI(result);

  const section = $('single-results');
  section.classList.remove('hidden');

  $('res-portrait-img').src = portraitSrc;
  $('res-score-num').textContent = result.score_10.toFixed(1);
  const ratio = Math.max(0, Math.min(1, result.score_10 / 10));
  const ring = $('res-score-ring');
  const tier = result.halo_tier || classifyHaloTier(result.score_10);
  const tierColor = luminousColor(tier.color);
  ring.style.stroke = tierColor;
  ring.style.strokeDashoffset = String(RING_CIRCUMFERENCE * (1 - ratio));

  const tierEl = $('res-halo-tier');
  tierEl.textContent = tier.label;
  tierEl.style.color = tierColor;
  tierEl.style.background = `${tierColor}26`;

  const lift = Number(result.treatment_lift_pct || 0);
  const liftSign = lift >= 0 ? '+' : '';
  $('res-lift-pill').textContent = `${liftSign}${lift}% est. receptivity`;

  // Position 5-Tier Perception Scale Current & Potential markers
  const curPct = scoreToScalePct(result.score_10);
  const potScore = result.potential_score_10 ?? result.score_10;
  const potPct = scoreToScalePct(potScore);
  const upside = Number(result.controllable_upside || 0);

  $('res-marker-current').style.left = `${curPct}%`;
  $('res-marker-potential').style.left = `${potPct}%`;
  $('res-marker-potential').classList.toggle('hidden', upside < 0.1);

  const beam = $('res-upside-beam');
  if (upside >= 0.1) {
    beam.style.left = `${curPct}%`;
    beam.style.width = `${Math.max(1.5, potPct - curPct)}%`;
    beam.classList.remove('hidden');
    $('res-upside-label').textContent = `Potential: ${potScore.toFixed(1)} (+${upside.toFixed(1)} upside)`;
  } else {
    beam.classList.add('hidden');
    $('res-upside-label').textContent = `Peak Range (${result.score_10.toFixed(1)} / 10)`;
  }

  $('res-verdict-title').textContent = result.verdict_title;
  $('res-verdict-summary').textContent = result.verdict_summary;
  $('res-neural-pct').textContent = `${formatOrdinal(result.neural_percentile)} pct`;
  $('res-cv-score').textContent = `${result.presentation_score.toFixed(0)} / 100`;

  const cvM = result.cv_analysis?.metrics || {};
  const vitScore = result.cv_analysis?.subscores?.facial_vitality;
  const yawRounded = cvM.head_yaw_deg !== undefined ? (Math.round(Number(cvM.head_yaw_deg)) || 0) : null;
  const yawDeg = yawRounded !== null ? `${yawRounded > 0 ? '+' : ''}${yawRounded}° yaw` : 'Front';
  $('res-pose-vitality').textContent = vitScore !== undefined ? `${yawDeg} · ${Math.round(vitScore)}` : yawDeg;

  const warnings = result.cv_analysis?.warnings || [];
  const warnEl = $('res-warnings-wrap');
  if (warnings.length > 0) {
    warnEl.textContent = warnings.join(' · ');
    warnEl.classList.remove('hidden');
  } else {
    warnEl.classList.add('hidden');
  }

  // Initialize / Update 3D High-Fidelity Brain Viewer (Emotion Map default!)
  const mesh = await getBrainMesh();
  if (!state.singleViewer) {
    state.singleViewer = new BrainViewer($('single-brain-canvas'), mesh, {
      pinsOverlayEl: $('single-brain-pins'),
      hoverProbeEl: $('single-hover-probe'),
      onPinClick: (kind, key) => {
        if (kind === 'roi') activateRoiSpotlight(key);
        else if (kind === 'emotion') activateEmotionSpotlight(key);
        else if (kind === 'benefit') activateBenefitSpotlight(key);
      },
      onNodeSelect: (node) => {
        renderNodeInspector($('single-node-inspector'), node, state.singleViewer, (roiKey) => {
          activateRoiSpotlight(roiKey);
        });
      },
      onStatsChange: (stats) => {
        updateNodeHud($('single-node-hud'), $('single-threshold-val'), stats);
      },
      onFirstInteract: () => {
        $('single-gesture-hint')?.classList.add('is-hidden');
      },
    });
  }
  const targetLayer = preserveScroll ? (state.viewLayer || 'emotion') : 'emotion';
  resetWaveUi();
  requestAnimationFrame(() => state.singleViewer._handleResize());
  $('single-node-threshold').value = '0';
  state.singleViewer.setNodeThreshold(0);
  state.singleViewer.setViewLayer(targetLayer);
  state.singleViewer.setRenderMode(state.renderSingle);
  state.singleViewer.setTractsVisible(state.tractsSingle);
  state.singleViewer.setActivations(
    result.vertices,
    result.rois || [],
    result.emotion_map || [],
    result.life_benefits || [],
    result.keyframes || null
  );
  state.singleViewer.setPinsVisible(state.pinsVisible);
  $('single-time-scrubber').value = '4.5';
  renderTimelineSvg($('single-timeline-svg'), result.timeline, null);

  // Render 4 Clickable Real-World Impact Cards
  const benGrid = $('single-benefit-grid');
  benGrid.innerHTML = (result.life_benefits || [])
    .map((b) => {
      const col = escapeHtml(luminousColor(b.color));
      return `
      <article class="benefit-card glass-surface" data-benefit-key="${escapeHtml(b.key)}" tabindex="0" role="button" aria-label="Spotlight ${escapeHtml(b.label)} circuit">
        <div>
          <div class="benefit-top">
            <span class="benefit-tag">${escapeHtml(b.short_tag)}</span>
            <span class="benefit-tier-badge" style="background:${col}26;color:${col}">${escapeHtml(b.tier_label)}</span>
          </div>
          <h3 class="benefit-title">${escapeHtml(b.label)}</h3>
          <div class="benefit-score-line">
            <span class="benefit-score-num" style="color:${col}">${Math.round(b.score_100)}<small style="font-size:0.85rem;color:var(--ink-muted)">/100</small></span>
            <span class="roi-code">${escapeHtml(b.brain_regions.split(' / ').slice(0, 2).join(' / '))}</span>
          </div>
          <div class="roi-bar-track">
            <div class="roi-bar-fill" style="width:${Math.max(8, Math.min(100, b.score_100))}%;background:${col}"></div>
          </div>
        </div>
        <p class="benefit-effect">${escapeHtml(b.real_world_effect)}</p>
        <div class="benefit-meta">${escapeHtml(b.neural_driver)}</div>
      </article>`;
    })
    .join('');

  benGrid.querySelectorAll('.benefit-card').forEach((card) => {
    const activate = () => activateBenefitSpotlight(card.dataset.benefitKey);
    card.addEventListener('click', activate);
    card.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        activate();
      }
    });
  });

  // Render 6 Bilateral Brain Network Cards
  const roiGrid = $('single-roi-grid');
  roiGrid.innerHTML = (result.rois || [])
    .map((roi) => {
      const col = escapeHtml(luminousColor(roi.color || '#c8523d'));
      return `
      <article class="roi-card glass-surface" data-roi-key="${escapeHtml(roi.key)}" tabindex="0" role="button" aria-label="Spotlight ${escapeHtml(roi.name)}">
        <div>
          <div class="roi-code-row">
            <span class="roi-code">${escapeHtml(roi.region_code)}</span>
            <span class="fidelity-badge fidelity-${escapeHtml(roi.fidelity_tier)}">${escapeHtml(roi.fidelity)}</span>
          </div>
          <h3 class="roi-name">${escapeHtml(roi.name)}</h3>
        </div>
        <div>
          <div class="roi-score-row">
            <span class="roi-pct">${Math.round(roi.percentile)}<small style="font-size:0.85rem;color:var(--ink-muted)">${ordinalSuffix(roi.percentile)} pct</small></span>
            <span class="roi-z">z = ${roi.z_score >= 0 ? '+' : ''}${roi.z_score.toFixed(2)}</span>
          </div>
          <div class="roi-bar-track">
            <div class="roi-bar-fill" style="width:${Math.max(8, Math.min(100, roi.percentile))}%;background:${col}"></div>
          </div>
          <p class="roi-desc">${escapeHtml(roi.description)}</p>
        </div>
      </article>`;
    })
    .join('');

  roiGrid.querySelectorAll('.roi-card').forEach((card) => {
    const activate = () => activateRoiSpotlight(card.dataset.roiKey);
    card.addEventListener('click', activate);
    card.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        activate();
      }
    });
  });

  // Render 4-Stage First-Impression Cascade
  $('dominant-emotion-summary').textContent =
    result.dominant_emotion?.summary ||
    'Simulated emotional signals — click any emotion to map it on the brain';

  $('stimulation-pathway').innerHTML = (result.stimulation_pathway || [])
    .map(
      (step) => `
      <article class="pathway-step glass-surface-soft">
        <div class="pathway-step-top">
          <span>Stage ${escapeHtml(step.step)} · ${escapeHtml(step.window)}</span>
          <span class="roi-code">${formatOrdinal(step.intensity_pct)} pct</span>
        </div>
        <div class="pathway-step-title">${escapeHtml(step.regions)}</div>
        <p class="pathway-step-detail">${escapeHtml(step.detail)}</p>
      </article>`
    )
    .join('');

  // Render 6 Clickable Emotion Insight Cards
  const emoGrid = $('single-emotion-grid');
  emoGrid.innerHTML = (result.emotion_map || [])
    .map((emo) => {
      const col = escapeHtml(luminousColor(emo.color));
      return `
      <article class="emotion-card glass-surface" data-emo-key="${escapeHtml(emo.key)}" tabindex="0" role="button" aria-label="Spotlight ${escapeHtml(emo.label)} circuit">
        <div class="emotion-card-head">
          <div class="emotion-title-wrap">
            <span class="emotion-dot" style="background:${col}"></span>
            <span class="emotion-label">${escapeHtml(emo.label)}</span>
          </div>
          <span class="emotion-pct" style="color:${col}">${Number(emo.intensity_pct).toFixed(0)}%</span>
        </div>
        <div class="emotion-region">${escapeHtml(emo.brain_regions)}${emo.is_caution ? ' · Guarded cue' : ''}</div>
        <div class="roi-bar-track">
          <div class="roi-bar-fill" style="width:${Math.max(8, Math.min(100, emo.intensity_pct))}%;background:${col}"></div>
        </div>
        <div class="emotion-driver">${escapeHtml(emo.facial_driver)}</div>
        <p class="emotion-insight">${escapeHtml(emo.insight)}</p>
      </article>`;
    })
    .join('');

  emoGrid.querySelectorAll('.emotion-card').forEach((card) => {
    const activate = () => activateEmotionSpotlight(card.dataset.emoKey);
    card.addEventListener('click', activate);
    card.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        activate();
      }
    });
  });

  syncSingleLayerUI(targetLayer, null, null, null);
  if (!preserveScroll) {
    syncCameraPresetBtn('single-cam-controls', 'lateral_r');
  }

  // Render High-ROI Upgrade Tips with Estimated Lift Badges
  $('single-tips-grid').innerHTML = (result.tips || [])
    .map(
      (tip) => `
      <article class="tip-card glass-surface">
        <div class="tip-top">
          <span class="tip-category">${escapeHtml(tip.category)}${tip.life_domain ? ` · ${escapeHtml(tip.life_domain)}` : ''}</span>
          <div class="tip-badges">
            ${tip.estimated_lift ? `<span class="tip-lift-badge ${tip.kind === 'strength' ? 'strength' : ''}">${escapeHtml(tip.estimated_lift)}</span>` : ''}
            <span class="tip-roi-link">${escapeHtml(tip.target_roi)}</span>
          </div>
        </div>
        <h3 class="tip-title">${escapeHtml(tip.title)}</h3>
        <p class="tip-body">${escapeHtml(tip.body)}</p>
        <div class="tip-measured">${escapeHtml(tip.measured)}</div>
      </article>`
    )
    .join('');

  if (!preserveScroll) {
    requestAnimationFrame(() => {
      section.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  }
}

function summarizeShotCue(result) {
  const m = result?.cv_analysis?.metrics || {};
  const sub = result?.cv_analysis?.subscores || {};
  if ((m.overhead_shadow_severity || 0) >= 0.55) return 'Harsh overhead shadows';
  if ((m.gaze_directness ?? 1) < 0.72) return 'Off-camera gaze';
  if ((m.bg_separation_score ?? 60) < 35) return 'Busy background';
  if ((sub.lighting ?? 70) >= 82 && (sub.expression ?? 70) >= 80) return 'Balanced light & warmth';
  if ((sub.lighting ?? 70) >= 80) return 'Clean, even lighting';
  if ((sub.expression ?? 70) >= 82) return 'Strong warmth & eye contact';
  if ((sub.clarity_contrast ?? 70) >= 82) return 'Crisp eye sharpness';
  if ((sub.framing ?? 70) < 55) return 'Camera angle / tilt drag';
  return result?.halo_tier?.label || 'Balanced baseline';
}

function buildSimplePairInsights(shotA, shotB) {
  const resA = shotA.result;
  const resB = shotB.result;
  const subA = resA.cv_analysis?.subscores || {};
  const subB = resB.cv_analysis?.subscores || {};
  const mA = resA.cv_analysis?.metrics || {};
  const mB = resB.cv_analysis?.metrics || {};
  const nameA = shotA.label;
  const nameB = shotB.label;

  const candidates = [];

  // 1. Lighting & Eye Shadows
  const lightDelta = Math.round((subB.lighting ?? 65) - (subA.lighting ?? 65));
  const ovhImprove = (mA.overhead_shadow_severity ?? 0.3) - (mB.overhead_shadow_severity ?? 0.3);
  if (Math.abs(lightDelta) >= 5 || Math.abs(ovhImprove) >= 0.12) {
    const winner = lightDelta >= 0 ? nameB : nameA;
    const isShadow = Math.abs(ovhImprove) >= 0.14;
    candidates.push({
      impact: Math.abs(lightDelta) + Math.abs(ovhImprove) * 35,
      category: 'Lighting',
      badge: `${lightDelta >= 0 ? '+' : ''}${lightDelta} pts`,
      positive: lightDelta >= 0,
      target: 'Eyes & Clarity',
      title: isShadow
        ? `${winner} removes harsh under-eye shadows`
        : `${winner} has cleaner, more even facial lighting`,
      body: isShadow
        ? `Soft front-facing light opens up the eyes and removes fatigue cues — recreate ${winner}'s light direction and avoid ceiling fixtures.`
        : `Even illumination across both sides of the face makes features faster to read on first glance — use ${winner}'s lighting setup as your baseline.`,
      measured: `Lighting ${Math.round(subA.lighting ?? 0)} → ${Math.round(subB.lighting ?? 0)} / 100`,
    });
  }

  // 2. Expression & Eye Contact
  const expDelta = Math.round((subB.expression ?? 65) - (subA.expression ?? 65));
  const gazeImprove = (mB.gaze_directness ?? 0.85) - (mA.gaze_directness ?? 0.85);
  const smileDelta = (mB.smile_warmth ?? 0.3) - (mA.smile_warmth ?? 0.3);
  if (Math.abs(expDelta) >= 5 || Math.abs(gazeImprove) >= 0.08 || Math.abs(smileDelta) >= 0.15) {
    const winner = expDelta >= 0 ? nameB : nameA;
    let headline = `${winner} reads warmer and more approachable`;
    let body = `Relaxed warmth around the eyes and mouth builds instant trust — carry ${winner}'s expression into future shots.`;
    if (Math.abs(gazeImprove) >= 0.1) {
      headline = `${winner} locks stronger direct camera eye contact`;
      body = `Looking straight into the lens triggers much stronger social connection than looking away — match ${winner}'s lens focus.`;
    }
    candidates.push({
      impact: Math.abs(expDelta) + Math.abs(gazeImprove) * 55 + Math.abs(smileDelta) * 28,
      category: 'Expression & Gaze',
      badge: `${expDelta >= 0 ? '+' : ''}${expDelta} pts`,
      positive: expDelta >= 0,
      target: 'Trust & Warmth',
      title: headline,
      body,
      measured: `Expression ${Math.round(subA.expression ?? 0)} → ${Math.round(subB.expression ?? 0)} / 100`,
    });
  }

  // 3. Background & Subject Separation
  const bgDelta = Math.round((mB.bg_separation_score ?? 55) - (mA.bg_separation_score ?? 55));
  if (Math.abs(bgDelta) >= 7) {
    const winner = bgDelta >= 0 ? nameB : nameA;
    candidates.push({
      impact: Math.abs(bgDelta) * 0.95,
      category: 'Background',
      badge: `${bgDelta >= 0 ? '+' : ''}${bgDelta} sep`,
      positive: bgDelta >= 0,
      target: 'Visual Focus',
      title: `${winner} keeps focus cleanly on your face`,
      body: `Less visual clutter and softer depth behind you makes your face stand out faster — aim for ${winner}'s cleaner backdrop.`,
      measured: `Background separation ${Math.round(mA.bg_separation_score ?? 0)} → ${Math.round(mB.bg_separation_score ?? 0)} / 100`,
    });
  }

  // 4. Framing & Camera Angle
  const frameDelta = Math.round((subB.framing ?? 65) - (subA.framing ?? 65));
  if (Math.abs(frameDelta) >= 6) {
    const winner = frameDelta >= 0 ? nameB : nameA;
    candidates.push({
      impact: Math.abs(frameDelta) * 0.92,
      category: 'Framing & Angle',
      badge: `${frameDelta >= 0 ? '+' : ''}${frameDelta} pts`,
      positive: frameDelta >= 0,
      target: 'Poise & Presence',
      title: `${winner} uses stronger eye-level framing and posture`,
      body: `Eye-level lens height with balanced headroom signals confidence and composure — keep ${winner}'s camera height and distance.`,
      measured: `Framing ${Math.round(subA.framing ?? 0)} → ${Math.round(subB.framing ?? 0)} / 100`,
    });
  }

  // 5. Sharpness & Eye Clarity
  const clarDelta = Math.round((subB.clarity_contrast ?? 65) - (subA.clarity_contrast ?? 65));
  if (Math.abs(clarDelta) >= 6) {
    const winner = clarDelta >= 0 ? nameB : nameA;
    candidates.push({
      impact: Math.abs(clarDelta) * 0.88,
      category: 'Sharpness',
      badge: `${clarDelta >= 0 ? '+' : ''}${clarDelta} pts`,
      positive: clarDelta >= 0,
      target: 'Detail & Polish',
      title: `${winner} has sharper focus and cleaner contrast`,
      body: `Crisper focus on the eyes immediately elevates perceived quality — match ${winner}'s focus and lens stability.`,
      measured: `Clarity ${Math.round(subA.clarity_contrast ?? 0)} → ${Math.round(subB.clarity_contrast ?? 0)} / 100`,
    });
  }

  candidates.sort((a, b) => b.impact - a.impact);

  if (candidates.length === 0) {
    const scoreD = (resB.score_10 - resA.score_10);
    const winner = scoreD >= 0 ? nameB : nameA;
    candidates.push({
      impact: 10,
      category: 'Overall Edge',
      badge: `${scoreD >= 0 ? '+' : ''}${scoreD.toFixed(1)} pts`,
      positive: scoreD >= 0,
      target: 'Consistency',
      title: `${winner} holds a subtle overall edge`,
      body: `Both photos are closely matched on lighting and framing; small gains in eye sharpness and micro-expression tilt the result toward ${winner}.`,
      measured: `Photo Quality ${Math.round(resA.presentation_score)} → ${Math.round(resB.presentation_score)} / 100`,
    });
  }

  return candidates.slice(0, 4);
}

function renderMultiRankingGraph() {
  const svg = $('multi-ranking-svg');
  const ranked = state.multiRanked;
  if (!svg || !ranked.length) return;

  const n = ranked.length;
  const W = Math.max(640, n * 124);
  const H = 215;
  const padL = 44;
  const padR = 34;
  const padT = 30;
  const padB = 36;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const minY = 1.0;
  const maxY = 10.0;
  const yFor = (score) => padT + plotH * (1 - (Math.max(minY, Math.min(maxY, score)) - minY) / (maxY - minY));
  const xFor = (i) => (n === 1 ? padL + plotW * 0.5 : padL + (plotW * (i + 0.5)) / n);

  const pts = ranked.map((shot, i) => ({
    i,
    x: xFor(i),
    y: yFor(shot.result.score_10),
    score: shot.result.score_10,
    color: luminousColor((shot.result.halo_tier || classifyHaloTier(shot.result.score_10)).color),
    label: shot.label,
  }));

  // Smooth monotone-like cubic path
  let linePath = `M ${pts[0].x.toFixed(1)} ${pts[0].y.toFixed(1)}`;
  for (let i = 1; i < pts.length; i++) {
    const p0 = pts[i - 1];
    const p1 = pts[i];
    const mx = ((p0.x + p1.x) * 0.5).toFixed(1);
    linePath += ` C ${mx} ${p0.y.toFixed(1)}, ${mx} ${p1.y.toFixed(1)}, ${p1.x.toFixed(1)} ${p1.y.toFixed(1)}`;
  }

  const baselineY = (padT + plotH).toFixed(1);
  const areaPath = `${linePath} L ${pts[pts.length - 1].x.toFixed(1)} ${baselineY} L ${pts[0].x.toFixed(1)} ${baselineY} Z`;

  const gridVals = [2, 4, 6, 8, 10];
  const gridHtml = gridVals
    .map((gv) => {
      const gy = yFor(gv).toFixed(1);
      return `
      <line x1="${padL}" y1="${gy}" x2="${W - padR}" y2="${gy}" stroke="rgba(255,255,255,0.09)" stroke-dasharray="${gv === 6 ? '4 4' : 'none'}" />
      <text x="${padL - 10}" y="${Number(gy) + 4}" text-anchor="end" fill="rgba(208,219,240,0.48)" font-family="JetBrains Mono, monospace" font-size="11">${gv}</text>`;
    })
    .join('');

  const barW = Math.min(44, Math.max(18, (plotW / n) * 0.34));
  const barsAndNodes = pts
    .map((p) => {
      const isA = p.i === state.multiSelectedA;
      const isB = p.i === state.multiSelectedB;
      const barH = Math.max(6, padT + plotH - p.y);
      const rankText = p.i === 0 ? 'Worst' : p.i === n - 1 ? '★ Best' : `#${p.i + 1}`;
      const ringColor = isB ? '#ff8668' : isA ? '#72b4ff' : 'none';
      return `
      <g class="chart-node-hit" data-shot-idx="${p.i}" tabindex="0" role="button" aria-label="Select ${escapeHtml(p.label)} (${p.score.toFixed(1)}/10)">
        <rect x="${(p.x - barW * 0.5).toFixed(1)}" y="${p.y.toFixed(1)}" width="${barW.toFixed(1)}" height="${barH.toFixed(1)}" rx="7" fill="${p.color}" fill-opacity="${isA || isB ? '0.26' : '0.13'}" />
        ${isA || isB ? `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="12" fill="none" stroke="${ringColor}" stroke-width="2.2" stroke-opacity="0.92" />` : ''}
        <circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="6.5" fill="${p.color}" stroke="#0b0e14" stroke-width="2" />
        <text x="${p.x.toFixed(1)}" y="${(p.y - 14).toFixed(1)}" text-anchor="middle" fill="#ffffff" font-family="JetBrains Mono, monospace" font-weight="600" font-size="13">${p.score.toFixed(1)}</text>
        <text x="${p.x.toFixed(1)}" y="${(H - 12).toFixed(1)}" text-anchor="middle" fill="${p.i === n - 1 ? '#4ee2cf' : 'rgba(218,228,245,0.72)'}" font-family="JetBrains Mono, monospace" font-weight="${p.i === n - 1 ? '700' : '500'}" font-size="11">${rankText}</text>
      </g>`;
    })
    .join('');

  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.innerHTML = `
    <defs>
      <linearGradient id="multiLineGrad" x1="0%" y1="0%" x2="100%" y2="0%">
        <stop offset="0%" stop-color="#ff8668" />
        <stop offset="50%" stop-color="#72b4ff" />
        <stop offset="100%" stop-color="#4ee2cf" />
      </linearGradient>
      <linearGradient id="multiAreaGrad" x1="0%" y1="0%" x2="0%" y2="100%">
        <stop offset="0%" stop-color="#4ee2cf" stop-opacity="0.22" />
        <stop offset="100%" stop-color="#4ee2cf" stop-opacity="0.01" />
      </linearGradient>
    </defs>
    ${gridHtml}
    <path d="${areaPath}" fill="url(#multiAreaGrad)" />
    <path d="${linePath}" fill="none" stroke="url(#multiLineGrad)" stroke-width="3" stroke-linecap="round" />
    ${barsAndNodes}
  `;

  svg.querySelectorAll('.chart-node-hit').forEach((g) => {
    const onPick = () => handleRankedShotClick(Number(g.dataset.shotIdx));
    g.addEventListener('click', onPick);
    g.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        onPick();
      }
    });
  });
}

function handleRankedShotClick(idx) {
  const n = state.multiRanked.length;
  if (n < 2 || idx < 0 || idx >= n) return;
  const bestIdx = n - 1;
  if (idx === bestIdx) {
    // Clicking Best resets to Worst vs Best
    updateMultishotPairComparison(0, bestIdx);
  } else {
    // Clicking any other shot compares it directly against the Best shot
    updateMultishotPairComparison(idx, bestIdx);
  }
}

function renderMultiRankedStrip() {
  const strip = $('multi-ranked-strip');
  const ranked = state.multiRanked;
  if (!strip || !ranked.length) return;
  const n = ranked.length;
  const worstScore = ranked[0].result.score_10;

  strip.innerHTML = ranked
    .map((shot, i) => {
      const isWorst = i === 0;
      const isBest = i === n - 1;
      const isA = i === state.multiSelectedA;
      const isB = i === state.multiSelectedB;
      const tier = shot.result.halo_tier || classifyHaloTier(shot.result.score_10);
      const tierColor = luminousColor(tier.color);
      const delta = shot.result.score_10 - worstScore;
      const rankLabel = isBest ? '★ Best' : isWorst ? '#1 Worst' : `#${i + 1}`;
      const slotBadge = isA
        ? '<span class="multi-slot-badge slot-a">Shot A</span>'
        : isB
          ? '<span class="multi-slot-badge slot-b">Shot B</span>'
          : '';

      return `
      <button type="button" class="multi-shot-card ${isBest ? 'is-best' : ''} ${isA ? 'is-selected-a' : ''} ${isB ? 'is-selected-b' : ''}" data-shot-idx="${i}">
        <div class="multi-shot-top">
          <span class="multi-rank-pill ${isBest ? 'best' : isWorst ? 'worst' : ''}">${rankLabel}</span>
          ${slotBadge}
        </div>
        <img class="multi-shot-thumb" src="${escapeHtml(shot.src)}" alt="${escapeHtml(shot.label)}" />
        <div class="multi-shot-score-row">
          <span class="multi-shot-score" style="color:${tierColor}">${shot.result.score_10.toFixed(1)}<small style="font-size:0.72rem;color:var(--ink-muted)">/10</small></span>
          <span class="multi-shot-delta">${isWorst ? 'Baseline' : `+${delta.toFixed(1)}`}</span>
        </div>
        <div class="multi-shot-name" title="${escapeHtml(shot.label)}">${escapeHtml(shot.label)}</div>
        <div class="multi-shot-cue">${escapeHtml(summarizeShotCue(shot.result))}</div>
      </button>`;
    })
    .join('');

  strip.querySelectorAll('.multi-shot-card').forEach((card) => {
    card.addEventListener('click', () => handleRankedShotClick(Number(card.dataset.shotIdx)));
  });
}

function renderMultiScorecard() {
  const wrap = $('multi-scorecard-wrap');
  const ranked = state.multiRanked;
  if (!wrap || !ranked.length) return;
  const n = ranked.length;

  const rows = [
    {
      label: 'Overall Rating',
      vals: ranked.map((s) => Number(s.result.score_10 || 0)),
      fmt: (v) => `${v.toFixed(1)} / 10`,
    },
    {
      label: 'Lighting',
      vals: ranked.map((s) => Math.round(s.result.cv_analysis?.subscores?.lighting ?? 0)),
      fmt: (v) => `${v}`,
    },
    {
      label: 'Expression & Gaze',
      vals: ranked.map((s) => Math.round(s.result.cv_analysis?.subscores?.expression ?? 0)),
      fmt: (v) => `${v}`,
    },
    {
      label: 'Sharpness & Clarity',
      vals: ranked.map((s) => Math.round(s.result.cv_analysis?.subscores?.clarity_contrast ?? 0)),
      fmt: (v) => `${v}`,
    },
    {
      label: 'Framing & Angle',
      vals: ranked.map((s) => Math.round(s.result.cv_analysis?.subscores?.framing ?? 0)),
      fmt: (v) => `${v}`,
    },
    {
      label: 'Est. Receptivity',
      vals: ranked.map((s) => Math.round(Number(s.result.treatment_lift_pct || 0))),
      fmt: (v) => `${v >= 0 ? '+' : ''}${v}%`,
    },
  ];

  const headerCols = ranked
    .map((s, i) => {
      const rank = i === n - 1 ? '★ Best' : i === 0 ? '#1 Worst' : `#${i + 1}`;
      return `<th>${escapeHtml(s.label)}<span class="multi-scorecard-col-sub">${rank}</span></th>`;
    })
    .join('');

  const bodyRows = rows
    .map((r) => {
      const maxV = Math.max(...r.vals);
      const minV = Math.min(...r.vals);
      const hasSpread = maxV - minV > 0.01;
      const tds = r.vals
        .map((v) => {
          const cls = hasSpread && v === maxV ? 'cell-best' : hasSpread && v === minV ? 'cell-worst' : '';
          return `<td class="${cls}">${r.fmt(v)}</td>`;
        })
        .join('');
      return `<tr><td>${escapeHtml(r.label)}</td>${tds}</tr>`;
    })
    .join('');

  wrap.innerHTML = `
    <table class="multi-scorecard-table">
      <thead>
        <tr>
          <th>Category</th>
          ${headerCols}
        </tr>
      </thead>
      <tbody>
        ${bodyRows}
      </tbody>
    </table>`;
}

async function updateMultishotPairComparison(idxA, idxB) {
  const ranked = state.multiRanked;
  if (!ranked || ranked.length < 2) return;
  const n = ranked.length;
  let a = Math.max(0, Math.min(n - 1, idxA));
  let b = Math.max(0, Math.min(n - 1, idxB));
  if (a === b) {
    b = a === n - 1 ? 0 : n - 1;
  }
  state.multiSelectedA = a;
  state.multiSelectedB = b;

  const shotA = ranked[a];
  const shotB = ranked[b];

  // Sync selectors & preset pills
  if ($('multi-select-a')) $('multi-select-a').value = String(a);
  if ($('multi-select-b')) $('multi-select-b').value = String(b);
  $('btn-pair-worst-best')?.classList.toggle('active', a === 0 && b === n - 1);
  $('btn-pair-top-two')?.classList.toggle('active', n >= 3 && a === n - 2 && b === n - 1);

  renderMultiRankingGraph();
  renderMultiRankedStrip();

  const cmp = buildComparisonFromResults(shotA.result, shotB.result);

  $('cmp-res-img-a').src = shotA.src;
  $('cmp-res-img-b').src = shotB.src;
  $('cmp-res-score-a').textContent = `A · ${shotA.label} (${cmp.score_a.toFixed(1)})`;
  $('cmp-res-score-b').textContent = `B · ${shotB.label} (${cmp.score_b.toFixed(1)})`;

  const sign = cmp.score_delta >= 0 ? '+' : '';
  const winnerLabel = cmp.score_delta >= 0.15 ? shotB.label : cmp.score_delta <= -0.15 ? shotA.label : null;
  const loserLabel = cmp.score_delta >= 0.15 ? shotA.label : shotB.label;
  $('cmp-verdict-title').textContent = winnerLabel
    ? `${winnerLabel} beats ${loserLabel} by ${Math.abs(cmp.score_delta).toFixed(1)} pts`
    : `${shotA.label} & ${shotB.label} are closely matched`;

  const topShift = (cmp.life_benefit_deltas || []).slice().sort((x, y) => Math.abs(y.delta) - Math.abs(x.delta))[0];
  const liftD = Number(cmp.treatment_lift_delta_pct || 0);
  $('cmp-verdict-summary').textContent = topShift
    ? `Moving from ${shotA.label} to ${shotB.label} shifts your rating by ${sign}${cmp.score_delta.toFixed(1)} pts (${liftD >= 0 ? '+' : ''}${liftD}% est. receptivity), with the biggest lift in ${topShift.label} (${topShift.delta >= 0 ? '+' : ''}${topShift.delta.toFixed(0)} pts).`
    : cmp.verdict_summary;

  const tierA = cmp.halo_tier_a?.label || 'Baseline';
  const tierB = cmp.halo_tier_b?.label || 'Variant';
  $('cmp-tier-shift').textContent = `${tierA} → ${tierB}`;

  const badge = $('cmp-delta-badge');
  badge.textContent = `${sign}${cmp.score_delta.toFixed(1)} pts`;
  badge.style.color = cmp.score_delta >= 0 ? 'var(--accent-teal)' : 'var(--accent-cobalt)';
  $('cmp-lift-delta').textContent = `${liftD >= 0 ? '+' : ''}${liftD}% receptivity`;

  // Simple, Easily Usable Key Differences
  $('multi-insights-sub').textContent = `Comparing ${shotA.label} (Shot A) vs ${shotB.label} (Shot B) — ranked by impact`;
  const simpleInsights = buildSimplePairInsights(shotA, shotB);
  $('compare-drivers-grid').innerHTML = simpleInsights
    .map(
      (d) => `
      <article class="tip-card glass-surface">
        <div class="tip-top">
          <span class="tip-category">${escapeHtml(d.category)}</span>
          <div class="tip-badges">
            <span class="tip-lift-badge ${d.positive ? '' : 'strength'}">${escapeHtml(d.badge)}</span>
            <span class="tip-roi-link">${escapeHtml(d.target)}</span>
          </div>
        </div>
        <h3 class="tip-title">${escapeHtml(d.title)}</h3>
        <p class="tip-body">${escapeHtml(d.body)}</p>
        <div class="tip-measured">${escapeHtml(d.measured)}</div>
      </article>`
    )
    .join('');

  // Render 4 Real-World Impact Shifts
  $('compare-benefit-shifts').innerHTML = (cmp.life_benefit_deltas || [])
    .map((bd) => {
      const dSign = bd.delta >= 0 ? '+' : '';
      const dColor = bd.delta >= 0 ? 'var(--accent-teal)' : 'var(--accent-cobalt)';
      return `
      <article class="benefit-shift-card glass-surface-soft">
        <div class="delta-row-top">
          <span>${escapeHtml(bd.label)}</span>
          <span class="delta-val" style="color:${dColor}">${dSign}${bd.delta.toFixed(1)}</span>
        </div>
        <div style="display:flex;justify-content:space-between;font-family:var(--font-mono);font-size:0.72rem;color:var(--ink-muted)">
          <span>A: ${Math.round(bd.score_a)}/100</span>
          <span>B: ${Math.round(bd.score_b)}/100</span>
        </div>
      </article>`;
    })
    .join('');

  const mesh = await getBrainMesh();
  if (!state.compareViewer) {
    state.compareViewer = new BrainViewer($('compare-brain-canvas'), mesh, {
      hoverProbeEl: $('compare-hover-probe'),
      onNodeSelect: (node) => {
        renderNodeInspector($('compare-node-inspector'), node, state.compareViewer, (roiKey) => {
          const activeKey = state.compareViewer?.setSpotlight(roiKey);
          $('compare-delta-list')?.querySelectorAll('.delta-row').forEach((r) => {
            r.classList.toggle('spotlighted', r.dataset.roiKey === activeKey);
          });
        });
      },
      onStatsChange: (stats) => {
        updateNodeHud($('compare-node-hud'), $('compare-threshold-val'), stats);
      },
    });
  }
  requestAnimationFrame(() => state.compareViewer._handleResize());
  $('compare-node-threshold').value = '0';
  state.compareViewer.setNodeThreshold(0);
  state.compareViewer.setRenderMode(state.renderCompare);
  state.compareViewer.setTractsVisible(state.tractsCompare);
  state.compareViewer.setContrast(cmp.delta_vertices, null);

  const deltaList = $('compare-delta-list');
  deltaList.innerHTML =
    `<h3 class="panel-heading" style="margin-bottom:4px">Brain Network Shifts (B − A)</h3>` +
    (cmp.roi_deltas || [])
      .map((r) => {
        const isPos = r.pct_delta >= 0;
        const magPct = Math.min(50, Math.abs(r.pct_delta) * 1.4);
        const leftPct = isPos ? 50 : 50 - magPct;
        const color = isPos ? 'var(--accent-coral)' : 'var(--accent-cobalt)';
        return `
        <div class="delta-row" data-roi-key="${escapeHtml(r.key)}" role="button" tabindex="0">
          <div class="delta-row-top">
            <span>${escapeHtml(r.name)} <span class="roi-code">${escapeHtml(r.region_code)}</span></span>
            <span class="delta-val ${isPos ? 'pos' : 'neg'}">${r.pct_delta >= 0 ? '+' : ''}${r.pct_delta.toFixed(1)} pct</span>
          </div>
          <div class="delta-meter">
            <div class="delta-center-line"></div>
            <div class="delta-fill" style="left:${leftPct}%;width:${Math.max(2, magPct)}%;background:${color}"></div>
          </div>
          <div style="display:flex;justify-content:space-between;font-size:0.73rem;color:var(--ink-muted)">
            <span>A: ${formatOrdinal(r.pct_a)} pct</span>
            <span>B: ${formatOrdinal(r.pct_b)} pct</span>
          </div>
        </div>`;
      })
      .join('');

  deltaList.querySelectorAll('.delta-row').forEach((row) => {
    const activate = () => {
      const key = row.dataset.roiKey;
      const activeKey = state.compareViewer?.setSpotlight(key);
      deltaList.querySelectorAll('.delta-row').forEach((r) => {
        r.classList.toggle('spotlighted', r.dataset.roiKey === activeKey);
      });
    };
    row.addEventListener('click', activate);
    row.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        activate();
      }
    });
  });

  $('compare-emotion-shifts').innerHTML = (cmp.emotion_deltas || [])
    .map((ed) => {
      const dSign = ed.pct_delta >= 0 ? '+' : '';
      const deltaColor = ed.is_caution
        ? ed.pct_delta <= 0
          ? 'var(--accent-teal)'
          : 'var(--accent-coral)'
        : ed.pct_delta >= 0
          ? 'var(--accent-coral)'
          : 'var(--accent-cobalt)';
      return `
      <article class="emotion-shift-chip glass-surface-soft">
        <div class="emotion-title-wrap">
          <span class="emotion-dot" style="background:${escapeHtml(luminousColor(ed.color))}"></span>
          <div>
            <div class="emotion-label" style="font-size:0.86rem">${escapeHtml(ed.label)}</div>
            <div class="emotion-region">A: ${ed.pct_a.toFixed(0)}% → B: ${ed.pct_b.toFixed(0)}%</div>
          </div>
        </div>
        <span class="delta-val" style="color:${deltaColor}">${dSign}${ed.pct_delta.toFixed(1)}%</span>
      </article>`;
    })
    .join('');
}

async function renderMultishotResults(items, skipped = [], { preserveScroll = false } = {}) {
  const section = $('compare-results');
  section.classList.remove('hidden');

  // Reorder strictly ascending: Worst -> Best
  const ranked = items.slice().sort((a, b) => {
    const ds = (a.result.score_10 || 0) - (b.result.score_10 || 0);
    if (Math.abs(ds) > 0.001) return ds;
    return (a.result.presentation_score || 0) - (b.result.presentation_score || 0);
  });
  state.multiRanked = ranked;

  const skippedEl = $('multi-skipped-banner');
  if (skipped.length > 0) {
    skippedEl.textContent = `Skipped ${skipped.length} photo${skipped.length > 1 ? 's' : ''}: ${skipped.join(' · ')}`;
    skippedEl.classList.remove('hidden');
  } else {
    skippedEl.classList.add('hidden');
  }

  const worst = ranked[0];
  const best = ranked[ranked.length - 1];
  const spread = best.result.score_10 - worst.result.score_10;
  const activeObs = best.result?.observer_profile;
  const obsSuffix =
    activeObs && activeObs.id && activeObs.id !== 'typical'
      ? ` · ${activeObs.short_label} brain`
      : '';
  syncObserverSelectors(activeObs?.id || state.observerProfileId || 'typical');
  $('multi-spread-pill').textContent = `Spread: +${spread.toFixed(1)} pts · ${worst.result.score_10.toFixed(1)} → ${best.result.score_10.toFixed(1)}`;
  $('multi-graph-caption').textContent =
    `${ranked.length} photos ordered worst → best${obsSuffix} · Click any photo to compare it directly against ${best.label}`;

  // Populate Shot A / Shot B dropdowns
  const optionsHtml = ranked
    .map((s, i) => {
      const rank = i === ranked.length - 1 ? '★ Best' : i === 0 ? '#1 Worst' : `#${i + 1}`;
      return `<option value="${i}">${rank} · ${escapeHtml(s.label)} (${s.result.score_10.toFixed(1)}/10)</option>`;
    })
    .join('');
  $('multi-select-a').innerHTML = optionsHtml;
  $('multi-select-b').innerHTML = optionsHtml;
  $('btn-pair-top-two').classList.toggle('hidden', ranked.length < 3);

  renderMultiScorecard();
  await updateMultishotPairComparison(0, ranked.length - 1);
  if (!preserveScroll) {
    requestAnimationFrame(() => {
      section.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  }
}

function setupMultishotControls() {
  $('multi-select-a')?.addEventListener('change', (e) => {
    const idxA = Number(e.target.value);
    let idxB = state.multiSelectedB;
    if (idxA === idxB) idxB = idxA === state.multiRanked.length - 1 ? 0 : state.multiRanked.length - 1;
    updateMultishotPairComparison(idxA, idxB);
  });
  $('multi-select-b')?.addEventListener('change', (e) => {
    const idxB = Number(e.target.value);
    let idxA = state.multiSelectedA;
    if (idxB === idxA) idxA = idxB === 0 ? state.multiRanked.length - 1 : 0;
    updateMultishotPairComparison(idxA, idxB);
  });
  $('btn-pair-worst-best')?.addEventListener('click', () => {
    if (state.multiRanked.length >= 2) {
      updateMultishotPairComparison(0, state.multiRanked.length - 1);
    }
  });
  $('btn-pair-top-two')?.addEventListener('click', () => {
    const n = state.multiRanked.length;
    if (n >= 3) {
      updateMultishotPairComparison(n - 2, n - 1);
    }
  });
}

async function loadSamplesManifest() {
  try {
    const manifestUrl = IS_STATIC_MODE ? './data/samples/manifest.json' : '/api/samples';
    const res = await fetch(manifestUrl);
    if (!res.ok) return;
    const manifest = await res.json();

    const singleWrap = $('single-sample-chips');
    singleWrap.innerHTML = (manifest.single || [])
      .map(
        (s) => `
        <button type="button" class="sample-chip" data-sample-id="${escapeHtml(s.id)}">
          <img src="${escapeHtml(s.image_url)}" alt="${escapeHtml(s.label)}" />
          <span>${escapeHtml(s.label)}</span>
          ${s.score_10 !== undefined ? `<span class="sample-chip-score">${Number(s.score_10).toFixed(1)}</span>` : ''}
        </button>`
      )
      .join('');

    singleWrap.querySelectorAll('.sample-chip').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const sid = btn.dataset.sampleId;
        const sampleMeta = manifest.single.find((x) => x.id === sid);
        singleWrap.querySelectorAll('.sample-chip').forEach((el) => el.classList.remove('active'));
        btn.classList.add('active');
        state.activeSingleSampleId = sid;
        const sampleUrl = IS_STATIC_MODE
          ? `./data/samples/${encodeURIComponent(sid)}.json`
          : `/api/samples/${encodeURIComponent(sid)}`;
        const resp = await fetch(sampleUrl);
        if (resp.ok) {
          let data = await resp.json();
          if (state.observerProfileId !== 'typical' && data.base_signals) {
            const mesh = await getBrainMesh();
            data = await applyObserverProfile(data, mesh, state.observerProfileId);
          }
          dismissSharedEmbed(true);
          await renderSingleResults(data, sampleMeta.image_url);
        }
      });
    });

    // Build Multishot Benchmark Presets (All 6 Shots, 4-Shot Lighting & Style, plus 2-shot sets)
    const sampleById = Object.fromEntries((manifest.single || []).map((s) => [s.id, s]));
    const fmtPairDelta = (aId, bId) => {
      const da = Number(sampleById[bId]?.score_10) - Number(sampleById[aId]?.score_10);
      if (!Number.isFinite(da)) return '2 shots';
      return `${da >= 0 ? '+' : ''}${da.toFixed(1)}`;
    };
    const multiPresets = [];
    if ((manifest.single || []).length >= 4) {
      multiPresets.push({
        id: 'all_benchmarks',
        label: `All ${manifest.single.length} Shots (Worst → Best)`,
        thumb: manifest.single[1]?.image_url || manifest.single[0]?.image_url,
        badge: `${manifest.single.length} shots`,
        ids: manifest.single.map((s) => s.id),
      });
    }
    const fourIds = ['pair1_a_harsh', 'pair2_a_casual', 'pair1_b_golden', 'pair2_b_styled'].filter((id) => sampleById[id]);
    if (fourIds.length === 4) {
      multiPresets.push({
        id: 'four_shot_progression',
        label: '4-Shot Lighting & Style',
        thumb: sampleById.pair1_b_golden.image_url,
        badge: '4 shots',
        ids: fourIds,
      });
    }
    if (sampleById.pair1_a_harsh && sampleById.pair1_b_golden) {
      multiPresets.push({
        id: 'lighting_framing',
        label: 'Lighting & Angle Shift',
        thumb: sampleById.pair1_b_golden.image_url,
        badge: fmtPairDelta('pair1_a_harsh', 'pair1_b_golden'),
        ids: ['pair1_a_harsh', 'pair1_b_golden'],
      });
    }
    if (sampleById.pair2_a_casual && sampleById.pair2_b_styled) {
      multiPresets.push({
        id: 'styling_presentation',
        label: 'Styling & Grooming Shift',
        thumb: sampleById.pair2_b_styled.image_url,
        badge: fmtPairDelta('pair2_a_casual', 'pair2_b_styled'),
        ids: ['pair2_a_casual', 'pair2_b_styled'],
      });
    }

    const cmpWrap = $('compare-sample-chips');
    cmpWrap.innerHTML = multiPresets
      .map(
        (p) => `
        <button type="button" class="sample-chip" data-set-id="${escapeHtml(p.id)}">
          <img src="${escapeHtml(p.thumb)}" alt="${escapeHtml(p.label)}" />
          <span>${escapeHtml(p.label)}</span>
          <span class="sample-chip-score">${escapeHtml(p.badge)}</span>
        </button>`
      )
      .join('');

    cmpWrap.querySelectorAll('.sample-chip').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const setId = btn.dataset.setId;
        const preset = multiPresets.find((x) => x.id === setId);
        if (!preset) return;
        cmpWrap.querySelectorAll('.sample-chip').forEach((el) => el.classList.remove('active'));
        btn.classList.add('active');
        state.activeCompareSetId = setId;

        const mesh = state.observerProfileId !== 'typical' ? await getBrainMesh() : null;
        const loaded = await Promise.all(
          preset.ids.map(async (sid) => {
            const meta = sampleById[sid];
            const url = IS_STATIC_MODE
              ? `./data/samples/${encodeURIComponent(sid)}.json`
              : `/api/samples/${encodeURIComponent(sid)}`;
            const resp = await fetch(url);
            if (!resp.ok) return null;
            let result = await resp.json();
            if (mesh && result.base_signals) {
              result = await applyObserverProfile(result, mesh, state.observerProfileId);
            }
            return {
              id: sid,
              label: meta?.label || sid,
              src: meta?.image_url || `./data/samples/${encodeURIComponent(sid)}.jpg`,
              result,
            };
          })
        );
        const valid = loaded.filter(Boolean);
        if (valid.length >= 2) {
          await renderMultishotResults(valid, []);
        }
      });
    });
  } catch (err) {
    console.error('Failed to load samples manifest:', err);
  }
}

function setupCameraButtons(containerId, getViewer) {
  const wrap = $(containerId);
  wrap.querySelectorAll('.cam-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const viewer = getViewer();
      if (!viewer) return;
      wrap.querySelectorAll('.cam-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      viewer.setCameraPreset(btn.dataset.preset);
    });
  });
}

function phaseLabelForTime(tSec) {
  if (tSec < 1.8) return 'Early Visual Fluency (V1–V4)';
  if (tSec < 3.8) return 'Face & Gaze Encoding (FFA / pSTS)';
  if (tSec < 7.2) return 'Social Halo & Reward Peak (dmPFC / mOFC)';
  return 'Post-Stimulus Recovery';
}

function updateNodeHud(hudEl, readoutEl, stats) {
  if (!stats) return;
  const total = Number(stats.totalCount || 20484);
  const active = Number(stats.activeCount ?? total);
  const threshPct = Math.round((Number(stats.threshold) || 0) * 100);
  if (hudEl) {
    hudEl.textContent =
      threshPct > 0
        ? `${active.toLocaleString()} / ${total.toLocaleString()} peak nodes`
        : `${total.toLocaleString()} / ${total.toLocaleString()} nodes`;
  }
  if (readoutEl) {
    readoutEl.textContent =
      threshPct > 0
        ? `${active.toLocaleString()} nodes (≥${threshPct}%)`
        : `All ${total.toLocaleString()}`;
  }
}

function renderNodeInspector(inspEl, node, viewer, onIsolateRoi) {
  if (!inspEl) return;
  if (!node) {
    inspEl.classList.add('hidden');
    inspEl.innerHTML = '';
    return;
  }
  const sign = node.val >= 0 ? '+' : '';
  const metricLabel = node.isCompare ? 'Δ BOLD' : 'BOLD';
  const coordsText = node.coords.map((c) => c.toFixed(1)).join(', ');
  const isolateBtn = node.roiKey
    ? `<button type="button" class="cam-btn" id="${inspEl.id}-isolate">Isolate ${escapeHtml(node.roiName || node.roiKey)}</button>`
    : '';

  inspEl.innerHTML = `
    <div class="node-insp-head">
      <div class="node-insp-title-wrap">
        <span class="probe-hemi">${escapeHtml(node.hemi)} · #${node.vertexId}</span>
        <span class="node-insp-title">${escapeHtml(node.parcelName)}</span>
      </div>
      <div class="node-insp-actions">
        ${isolateBtn}
        <button type="button" class="node-insp-close" aria-label="Close node inspector">&times;</button>
      </div>
    </div>
    <div class="node-insp-meta">
      <span class="node-insp-pill">${escapeHtml(node.system)}</span>
      <span class="node-insp-pill" style="color:var(--accent-teal)">${metricLabel} ${sign}${node.val.toFixed(3)} · ${formatOrdinal(node.percentile)} pct</span>
      <span class="node-insp-pill">${escapeHtml(node.sulcalLabel)} · (${coordsText} mm)</span>
    </div>`;
  inspEl.classList.remove('hidden');

  inspEl.querySelector('.node-insp-close')?.addEventListener('click', () => {
    viewer?.clearSelectedNode();
  });
  inspEl.querySelector(`#${inspEl.id}-isolate`)?.addEventListener('click', () => {
    if (node.roiKey && onIsolateRoi) onIsolateRoi(node.roiKey);
  });
}

function setPanelExpanded(panelId, btnId, getViewer, expand) {
  const panel = $(panelId);
  const btn = $(btnId);
  if (!panel || !btn) return;
  panel.classList.toggle('is-expanded', expand);
  btn.classList.toggle('active', expand);
  btn.setAttribute('aria-pressed', String(expand));
  btn.textContent = expand ? '✕ Exit' : '⤢ Expand';
  const anyExpanded =
    $('single-brain-panel')?.classList.contains('is-expanded') ||
    $('compare-brain-panel')?.classList.contains('is-expanded');
  document.body.style.overflow = anyExpanded ? 'hidden' : '';
  requestAnimationFrame(() => getViewer()?._handleResize());
}

function setupBrainToolbar() {
  $('layer-bold-btn').addEventListener('click', () => {
    if (!state.singleViewer) return;
    resetWaveUi();
    state.singleViewer.setViewLayer('bold');
    syncSingleLayerUI('bold', null, null, null);
  });

  $('layer-benefit-btn').addEventListener('click', () => {
    if (!state.singleViewer) return;
    resetWaveUi();
    state.singleViewer.setViewLayer('benefit');
    syncSingleLayerUI('benefit', null, null, null);
  });

  $('layer-emotion-btn').addEventListener('click', () => {
    if (!state.singleViewer) return;
    resetWaveUi();
    state.singleViewer.setViewLayer('emotion');
    syncSingleLayerUI('emotion', null, null, null);
  });

  // Single 3D Render Modes (Neural Glass | X-Ray Nodes | Solid)
  document.querySelectorAll('[data-render]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const mode = btn.dataset.render;
      state.renderSingle = mode;
      document.querySelectorAll('[data-render]').forEach((b) => {
        const isActive = b.dataset.render === mode;
        b.classList.toggle('active', isActive);
        b.setAttribute('aria-pressed', String(isActive));
      });
      state.singleViewer?.setRenderMode(mode);
    });
  });

  // Compare 3D Render Modes
  document.querySelectorAll('[data-cmp-render]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const mode = btn.dataset.cmpRender;
      state.renderCompare = mode;
      document.querySelectorAll('[data-cmp-render]').forEach((b) => {
        const isActive = b.dataset.cmpRender === mode;
        b.classList.toggle('active', isActive);
        b.setAttribute('aria-pressed', String(isActive));
      });
      state.compareViewer?.setRenderMode(mode);
    });
  });

  $('btn-toggle-tracts').addEventListener('click', (e) => {
    state.tractsSingle = !state.tractsSingle;
    e.currentTarget.classList.toggle('active', state.tractsSingle);
    e.currentTarget.setAttribute('aria-pressed', String(state.tractsSingle));
    state.singleViewer?.setTractsVisible(state.tractsSingle);
  });

  $('btn-compare-tracts').addEventListener('click', (e) => {
    state.tractsCompare = !state.tractsCompare;
    e.currentTarget.classList.toggle('active', state.tractsCompare);
    e.currentTarget.setAttribute('aria-pressed', String(state.tractsCompare));
    state.compareViewer?.setTractsVisible(state.tractsCompare);
  });

  $('single-node-threshold').addEventListener('input', (e) => {
    const val = parseFloat(e.target.value) / 100;
    state.singleViewer?.setNodeThreshold(val);
  });

  $('compare-node-threshold').addEventListener('input', (e) => {
    const val = parseFloat(e.target.value) / 100;
    state.compareViewer?.setNodeThreshold(val);
  });

  $('btn-expand-single-brain').addEventListener('click', () => {
    const isExp = $('single-brain-panel').classList.contains('is-expanded');
    setPanelExpanded('single-brain-panel', 'btn-expand-single-brain', () => state.singleViewer, !isExp);
  });

  $('btn-expand-compare-brain').addEventListener('click', () => {
    const isExp = $('compare-brain-panel').classList.contains('is-expanded');
    setPanelExpanded('compare-brain-panel', 'btn-expand-compare-brain', () => state.compareViewer, !isExp);
  });

  $('btn-toggle-pins').addEventListener('click', (e) => {
    state.pinsVisible = !state.pinsVisible;
    e.currentTarget.classList.toggle('active', state.pinsVisible);
    e.currentTarget.setAttribute('aria-pressed', String(state.pinsVisible));
    state.singleViewer?.setPinsVisible(state.pinsVisible);
  });

  $('btn-split-hemis').addEventListener('click', (e) => {
    state.splitSingle = !state.splitSingle;
    e.currentTarget.classList.toggle('active', state.splitSingle);
    e.currentTarget.setAttribute('aria-pressed', String(state.splitSingle));
    state.singleViewer?.setSplitHemispheres(state.splitSingle);
    syncCameraPresetBtn('single-cam-controls', state.splitSingle ? 'medial' : 'lateral_r');
  });

  $('btn-compare-split').addEventListener('click', (e) => {
    state.splitCompare = !state.splitCompare;
    e.currentTarget.classList.toggle('active', state.splitCompare);
    e.currentTarget.setAttribute('aria-pressed', String(state.splitCompare));
    state.compareViewer?.setSplitHemispheres(state.splitCompare);
    syncCameraPresetBtn('compare-cam-controls', state.splitCompare ? 'medial' : 'lateral_r');
  });

  const scrubber = $('single-time-scrubber');
  const scrubLabel = $('single-scrub-time');
  const resetPeakBtn = $('btn-reset-peak');
  const badge = $('single-wave-badge');

  scrubber.addEventListener('input', (e) => {
    const tSec = parseFloat(e.target.value);
    if (!state.singleViewer || !state.currentSingleResult?.keyframes) return;
    $('btn-replay-wave').classList.remove('playing');
    $('btn-replay-wave').textContent = '▶ Replay';
    syncSingleLayerUI('bold', null, null, null);
    state.singleViewer.scrubToTime(tSec);
    scrubLabel.textContent = `t = ${tSec.toFixed(1)}s`;
    resetPeakBtn.classList.remove('hidden');
    badge.textContent = `t = ${tSec.toFixed(1)}s · ${phaseLabelForTime(tSec)}`;
    badge.classList.remove('hidden');
    renderTimelineSvg($('single-timeline-svg'), state.currentSingleResult.timeline, tSec);
  });

  resetPeakBtn.addEventListener('click', () => {
    if (!state.singleViewer) return;
    state.singleViewer.restorePeak();
    scrubber.value = '4.5';
    resetWaveUi();
  });

  $('btn-replay-wave').addEventListener('click', () => {
    const btn = $('btn-replay-wave');
    if (!state.singleViewer || !state.currentSingleResult?.keyframes) return;

    if (btn.classList.contains('playing')) {
      state.singleViewer.stopWave();
      return;
    }

    syncSingleLayerUI('bold', null, null, null);
    const started = state.singleViewer.playStimulationWave(
      state.currentSingleResult.keyframes,
      (tSec) => {
        scrubber.value = tSec.toFixed(1);
        scrubLabel.textContent = `t = ${tSec.toFixed(1)}s`;
        badge.textContent = `t = ${tSec.toFixed(1)}s · ${phaseLabelForTime(tSec)}`;
        renderTimelineSvg($('single-timeline-svg'), state.currentSingleResult.timeline, tSec);
      },
      () => {
        scrubber.value = '4.5';
        resetWaveUi();
      }
    );

    if (started) {
      btn.classList.add('playing');
      btn.textContent = '■ Stop';
      badge.textContent = 't = 0.0s · Early Visual Fluency';
      badge.classList.remove('hidden');
      resetPeakBtn.classList.remove('hidden');
    }
  });
}

/* ==================== SHARE CARD & #share=... LINK EMBED ==================== */

function dismissSharedEmbed(clearHash = true) {
  const sec = $('shared-embed-section');
  if (sec) sec.classList.add('hidden');
  state.sharedEmbedData = null;
  if (clearHash && window.location.hash && window.location.hash.startsWith('#share=')) {
    try {
      window.history.replaceState(null, '', `${window.location.pathname}${window.location.search}`);
    } catch (_err) {
      // Ignore history API restrictions
    }
  }
}

async function renderSharedEmbed(data) {
  const sec = $('shared-embed-section');
  if (!sec || !data) return;
  state.sharedEmbedData = data;
  sec.classList.remove('hidden');

  const subBrandEl = sec.querySelector('.shared-brand-sub');
  if (subBrandEl) {
    subBrandEl.textContent = data.observer_label
      ? `${data.observer_label} perception simulation`
      : 'Simulate brain perception of your appearance';
  }

  const bodyEl = sec.querySelector('.shared-embed-body');
  const portCol = $('shared-portrait-col');
  const portImg = $('shared-portrait-img');
  if (data.portraitSrc) {
    portImg.src = data.portraitSrc;
    portCol.classList.remove('hidden');
    bodyEl?.classList.remove('no-portrait');
  } else {
    portCol.classList.add('hidden');
    bodyEl?.classList.add('no-portrait');
  }

  const score10 = Number(data.score_10 || 5.0);
  const tier = data.halo_tier || classifyHaloTier(score10);
  const tierColor = luminousColor(tier.color);
  const ratio = Math.max(0, Math.min(1, score10 / 10));

  $('shared-score-num').textContent = score10.toFixed(1);
  const ring = $('shared-score-ring');
  ring.style.stroke = tierColor;
  ring.style.strokeDashoffset = String(RING_CIRCUMFERENCE * (1 - ratio));

  const tierEl = $('shared-halo-tier');
  tierEl.textContent = tier.label;
  tierEl.style.color = tierColor;
  tierEl.style.background = `${tierColor}26`;

  const lift = Math.round(Number(data.treatment_lift_pct || 0));
  $('shared-lift-pill').textContent = `${lift >= 0 ? '+' : ''}${lift}% est. receptivity`;

  const emos = (data.emotion_map || []).slice();
  const posEmos = emos.filter((e) => !e.is_caution).sort((a, b) => (b.intensity_pct || 0) - (a.intensity_pct || 0));
  const dom = posEmos[0] || emos[0];
  $('shared-top-emo').textContent = dom
    ? `Peak: ${dom.label} (${Math.round(dom.intensity_pct)}%)`
    : 'Emotion Map';

  const displayEmos = [...posEmos.slice(0, 3)];
  const guard = emos.find((e) => e.is_caution);
  if (guard) displayEmos.push(guard);

  $('shared-emotion-pills').innerHTML = displayEmos
    .map((em) => {
      const col = escapeHtml(luminousColor(em.color));
      const shortLbl = em.label.replace(' & Composure', '').replace(' / Tension', '').replace('Guardedness', 'Tension');
      return `
      <span class="shared-emo-pill">
        <i style="background:${col}"></i>
        <span>${escapeHtml(shortLbl)}</span>
        <strong style="color:${col}">${Math.round(em.intensity_pct)}%</strong>
      </span>`;
    })
    .join('');

  const brainCanvas = $('shared-brain-canvas');
  renderBasicBrainEmotionMap(brainCanvas, emos, state.meshData);
  if (!state.meshData) {
    getBrainMesh()
      .then((mesh) => {
        if (state.sharedEmbedData === data) {
          renderBasicBrainEmotionMap(brainCanvas, emos, mesh);
        }
      })
      .catch(() => {});
  }

  setMode('single');
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

async function checkSharedHash() {
  const parsed = parseShareHash(window.location.hash);
  if (!parsed) return;

  if (parsed.kind === 'sample') {
    try {
      const sid = parsed.sampleId;
      const sampleUrl = IS_STATIC_MODE
        ? `./data/samples/${encodeURIComponent(sid)}.json`
        : `/api/samples/${encodeURIComponent(sid)}`;
      const resp = await fetch(sampleUrl);
      if (!resp.ok) return;
      const result = await resp.json();
      await renderSharedEmbed({
        score_10: result.score_10,
        halo_tier: result.halo_tier,
        treatment_lift_pct: result.treatment_lift_pct,
        emotion_map: result.emotion_map || [],
        portraitSrc: `./data/samples/${encodeURIComponent(sid)}.jpg`,
      });
    } catch (_err) {
      // Ignore invalid or unreachable sample share hash
    }
    return;
  }

  await renderSharedEmbed(parsed);
}

async function copyTextSafe(text) {
  if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
    await navigator.clipboard.writeText(text);
    return;
  }
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.setAttribute('readonly', '');
  ta.style.position = 'fixed';
  ta.style.opacity = '0';
  document.body.appendChild(ta);
  ta.select();
  document.execCommand('copy');
  document.body.removeChild(ta);
}

function canvasToPngBlob(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error('Failed to encode PNG'));
    }, 'image/png');
  });
}

function triggerCanvasDownload(canvas, filename) {
  const link = document.createElement('a');
  link.download = filename;
  link.href = canvas.toDataURL('image/png');
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
}

function setupShareModal() {
  const modal = $('share-modal');
  const statusEl = $('share-status-msg');
  const includePhotoEl = $('share-include-photo');
  const nativeBtn = $('btn-native-share');

  const setStatus = (msg, isError = false) => {
    statusEl.textContent = msg;
    statusEl.style.color = isError ? 'var(--accent-coral)' : 'var(--accent-teal)';
    statusEl.classList.remove('hidden');
  };

  const closeShare = () => modal.classList.add('hidden');

  const openShare = async () => {
    if (!state.currentSingleResult) return;
    modal.classList.remove('hidden');
    statusEl.classList.add('hidden');
    if (nativeBtn) {
      nativeBtn.classList.toggle('hidden', typeof navigator.share !== 'function');
    }

    // Capture a fresh 3D WebGL Emotion Map snapshot (falls back cleanly to 2D fsaverage5 render if unavailable)
    state.shareBrainSnapshot = state.singleViewer?.captureEmotionMapImage?.(540, 420) || null;
    await renderShareEmbedCard($('share-card-canvas'), {
      portraitSrc: state.currentPortraitSrc,
      result: state.currentSingleResult,
      brainSnapshotCanvas: state.shareBrainSnapshot,
      meshData: state.meshData,
    });
  };

  $('btn-share-result')?.addEventListener('click', openShare);
  $('close-share-modal')?.addEventListener('click', closeShare);
  modal?.addEventListener('click', (e) => {
    if (e.target === modal) closeShare();
  });

  $('btn-copy-share-link')?.addEventListener('click', async (e) => {
    if (!state.currentSingleResult) return;
    const btn = e.currentTarget;
    try {
      const includePhoto = Boolean(includePhotoEl?.checked);
      const url = await buildShareUrl({
        result: state.currentSingleResult,
        portraitSrc: state.currentPortraitSrc,
        sampleId: state.activeSingleSampleId,
        includePhoto,
      });
      btn.dataset.lastShareUrl = url;
      await copyTextSafe(url);
      setStatus(
        includePhoto
          ? 'Share link copied — opens with your photo, rating & brain emotion map.'
          : 'Share link copied (rating & brain emotion map, without photo).'
      );
    } catch (_err) {
      setStatus('Could not copy link — please try saving the PNG card instead.', true);
    }
  });

  nativeBtn?.addEventListener('click', async () => {
    if (!state.currentSingleResult || typeof navigator.share !== 'function') return;
    try {
      const includePhoto = Boolean(includePhotoEl?.checked);
      const url = await buildShareUrl({
        result: state.currentSingleResult,
        portraitSrc: state.currentPortraitSrc,
        sampleId: state.activeSingleSampleId,
        includePhoto,
      });
      const blob = await canvasToPngBlob($('share-card-canvas'));
      const file = new File([blob], 'perception-result.png', { type: 'image/png' });
      const shareData = {
        title: 'Perception',
        text: 'Simulate brain perception of your appearance',
        url,
      };
      if (typeof navigator.canShare === 'function' && navigator.canShare({ files: [file] })) {
        await navigator.share({ ...shareData, files: [file] });
      } else {
        await navigator.share(shareData);
      }
      setStatus('Shared successfully.');
    } catch (err) {
      if (err?.name !== 'AbortError') {
        setStatus('Native share unavailable — use Copy Share Link or Save PNG.', true);
      }
    }
  });

  $('btn-copy-share-img')?.addEventListener('click', async () => {
    const canvas = $('share-card-canvas');
    try {
      const blob = await canvasToPngBlob(canvas);
      if (navigator.clipboard && typeof ClipboardItem !== 'undefined') {
        await navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]);
        setStatus('Share card image copied to clipboard.');
      } else {
        triggerCanvasDownload(canvas, 'perception-result.png');
        setStatus('Image clipboard unsupported here — saved perception-result.png instead.');
      }
    } catch (_err) {
      triggerCanvasDownload(canvas, 'perception-result.png');
      setStatus('Saved perception-result.png.');
    }
  });

  $('btn-download-share-img')?.addEventListener('click', () => {
    triggerCanvasDownload($('share-card-canvas'), 'perception-result.png');
    setStatus('Saved perception-result.png.');
  });

  $('btn-dismiss-shared')?.addEventListener('click', () => dismissSharedEmbed(true));

  $('btn-shared-try-own')?.addEventListener('click', () => {
    dismissSharedEmbed(true);
    setMode('single');
    const panel = $('single-upload-panel');
    panel?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    const dz = $('single-dropzone');
    if (dz) {
      dz.classList.add('drag-over');
      setTimeout(() => dz.classList.remove('drag-over'), 1100);
    }
  });
}

function setupClipboardPaste() {
  document.addEventListener('paste', (e) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    const files = [];
    for (const item of items) {
      if (item.type && item.type.startsWith('image/')) {
        const file = item.getAsFile();
        if (file) files.push(file);
      }
    }
    if (!files.length) return;
    if (state.mode === 'single') {
      handleSingleFile(files[0]);
    } else {
      addMultiFiles(files);
    }
  });
}

function setupModal() {
  const modal = $('science-modal');
  const shareModal = $('share-modal');
  const open = () => modal.classList.remove('hidden');
  const close = () => modal.classList.add('hidden');
  $('open-science-modal').addEventListener('click', open);
  $('footer-science-btn').addEventListener('click', open);
  $('close-science-modal').addEventListener('click', close);
  modal.addEventListener('click', (e) => {
    if (e.target === modal) close();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    closeAllObserverPickers();
    if (shareModal && !shareModal.classList.contains('hidden')) {
      shareModal.classList.add('hidden');
    } else if (!modal.classList.contains('hidden')) {
      close();
    } else if ($('single-brain-panel')?.classList.contains('is-expanded')) {
      setPanelExpanded('single-brain-panel', 'btn-expand-single-brain', () => state.singleViewer, false);
    } else if ($('compare-brain-panel')?.classList.contains('is-expanded')) {
      setPanelExpanded('compare-brain-panel', 'btn-expand-compare-brain', () => state.compareViewer, false);
    }
  });
}

function init() {
  $('tab-single').addEventListener('click', () => setMode('single'));
  $('tab-compare').addEventListener('click', () => setMode('compare'));

  setupDropzone($('single-dropzone'), $('single-file-input'), handleSingleFile);
  setupMultiDropzone($('multi-dropzone'), $('multi-file-input'));
  setupMultishotControls();

  $('single-analyze-btn').addEventListener('click', runSingleUploadAnalysis);
  $('compare-analyze-btn').addEventListener('click', runMultishotAnalysis);

  setupObserverPickers();
  $('btn-reset-observer')?.addEventListener('click', () => {
    handleObserverProfileChange('typical');
  });
  syncObserverSelectors(state.observerProfileId);

  setupCameraButtons('single-cam-controls', () => state.singleViewer);
  setupCameraButtons('compare-cam-controls', () => state.compareViewer);
  setupBrainToolbar();
  setupShareModal();
  setupClipboardPaste();
  setupModal();

  getBrainMesh().catch(() => {});
  if (IS_STATIC_MODE) warmupPerceptionModels();
  loadSamplesManifest();
  checkSharedHash();
  window.addEventListener('hashchange', checkSharedHash);
}

init();
