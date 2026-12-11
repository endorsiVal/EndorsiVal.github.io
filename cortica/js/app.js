import { BrainViewer, renderTimelineSvg } from './brainViewer.js';
import {
  analyzePortraitLocally,
  comparePortraitsLocally,
  warmupCorticaModels,
} from './localAnalyzer.js';

const IS_STATIC_MODE =
  document.querySelector('meta[name="cortica-mode"]')?.content === 'static';

const RING_CIRCUMFERENCE = 2 * Math.PI * 42; // r=42 -> 263.89

const state = {
  mode: 'single',
  meshData: null,
  meshPromise: null,
  singleViewer: null,
  compareViewer: null,
  singleFile: null,
  singleObjectUrl: null,
  compareFileA: null,
  compareFileB: null,
  compareUrlA: null,
  compareUrlB: null,
  activeSingleSampleId: null,
  activeComparePairId: null,
  currentSingleResult: null,
  viewLayer: 'bold', // 'bold' | 'benefit' | 'emotion'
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
  $('single-preview-size').textContent = `${(file.size / (1024 * 1024)).toFixed(2)} MB · ${IS_STATIC_MODE ? 'Ready for on-device cortical audit' : 'Ready for TRIBE v2'}`;
  $('single-preview-stage').classList.remove('hidden');
}

function handleCompareFile(slot, file) {
  const isA = slot === 'a';
  if (isA && state.compareUrlA) URL.revokeObjectURL(state.compareUrlA);
  if (!isA && state.compareUrlB) URL.revokeObjectURL(state.compareUrlB);

  const url = URL.createObjectURL(file);
  if (isA) {
    state.compareFileA = file;
    state.compareUrlA = url;
  } else {
    state.compareFileB = file;
    state.compareUrlB = url;
  }

  state.activeComparePairId = null;
  document.querySelectorAll('#compare-sample-chips .sample-chip').forEach((el) => {
    el.classList.remove('active');
  });

  const imgEl = $(`compare-preview-${slot}`);
  imgEl.src = url;
  imgEl.classList.remove('hidden');
  $(`compare-title-${slot}`).textContent = file.name;
  $(`compare-label-${slot}`).textContent = `${(file.size / 1024).toFixed(0)} KB`;
  $('compare-analyze-btn').disabled = !(state.compareFileA && state.compareFileB);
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
  $('single-progress-stage').textContent = IS_STATIC_MODE ? 'Initializing Cortica Neural Engine...' : 'Uploading portrait...';
  $('single-progress-pct').textContent = '5%';
  $('single-progress-fill').style.width = '5%';
  $('single-progress-note').textContent = IS_STATIC_MODE
    ? 'Running 478-landmark 3D FaceLandmarker, person segmentation, MobileNetV3 encoding, and 20,484-vertex TRIBE v2 cortical projection privately on-device.'
    : 'Running MediaPipe 3D pose, V-JEPA2 face-cropped visual encoding, and 20,484-vertex TRIBE v2 cortical transformer.';

  let failed = false;
  try {
    let result;
    if (IS_STATIC_MODE) {
      const mesh = await getBrainMesh();
      result = await analyzePortraitLocally(state.singleFile, mesh, (snap) => {
        $('single-progress-stage').textContent = snap.message || 'Analyzing portrait...';
        $('single-progress-pct').textContent = `${snap.progress}%`;
        $('single-progress-fill').style.width = `${snap.progress}%`;
      });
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
        $('single-progress-stage').textContent = snap.message || 'Running TRIBE v2...';
        $('single-progress-pct').textContent = `${snap.progress}%`;
        $('single-progress-fill').style.width = `${snap.progress}%`;
      });
    }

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

async function runCompareUploadAnalysis() {
  if (!state.compareFileA || !state.compareFileB) return;
  const btn = $('compare-analyze-btn');
  const card = $('compare-progress-card');
  btn.disabled = true;
  card.classList.remove('hidden');
  $('compare-progress-stage').textContent = IS_STATIC_MODE ? 'Running Cortica A/B Neural Contrast...' : 'Uploading Look A & Look B...';
  $('compare-progress-pct').textContent = '5%';
  $('compare-progress-fill').style.width = '5%';
  $('compare-progress-note').textContent = IS_STATIC_MODE
    ? 'Running 478-landmark 3D face analysis, MobileNetV3 encoding, and 20,484-vertex Δ BOLD contrast (B − A) privately on-device.'
    : 'Computing canonical face-cropped V-JEPA2 representations and TRIBE v2 cortical contrast (B − A).';

  let failed = false;
  try {
    let result;
    if (IS_STATIC_MODE) {
      const mesh = await getBrainMesh();
      result = await comparePortraitsLocally(state.compareFileA, state.compareFileB, mesh, (snap) => {
        $('compare-progress-stage').textContent = snap.message || 'Computing A/B contrast...';
        $('compare-progress-pct').textContent = `${snap.progress}%`;
        $('compare-progress-fill').style.width = `${snap.progress}%`;
      });
    } else {
      const form = new FormData();
      form.append('image_a', state.compareFileA);
      form.append('image_b', state.compareFileB);
      const res = await fetch('/api/compare', { method: 'POST', body: form });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || 'Comparison upload failed');
      }
      const { job_id } = await res.json();
      result = await streamJobWithFallback(job_id, (snap) => {
        $('compare-progress-stage').textContent = snap.message || 'Running A/B contrast...';
        $('compare-progress-pct').textContent = `${snap.progress}%`;
        $('compare-progress-fill').style.width = `${snap.progress}%`;
      });
    }

    await renderCompareResults(result, state.compareUrlA, state.compareUrlB);
  } catch (err) {
    failed = true;
    $('compare-progress-stage').textContent = 'Comparison error';
    $('compare-progress-note').textContent = err.message;
  } finally {
    btn.disabled = false;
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
    legendLabel.textContent = 'Affective Cortical Circuits · Click pin or card to isolate';
    legendBarWrap.classList.add('hidden');
  } else if (layer === 'benefit') {
    legendLabel.textContent = 'Life-Benefit Perception Circuits · Click pin or domain card';
    legendBarWrap.classList.add('hidden');
  } else {
    legendLabel.textContent = 'Simulated BOLD Peak (TRs 2–7)';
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

async function renderSingleResults(result, portraitSrc) {
  state.currentSingleResult = result;
  const section = $('single-results');
  section.classList.remove('hidden');

  $('res-portrait-img').src = portraitSrc;
  $('res-score-num').textContent = result.score_10.toFixed(1);
  const ratio = Math.max(0, Math.min(1, result.score_10 / 10));
  const ring = $('res-score-ring');
  const tier = result.halo_tier || { label: 'Favorable Halo', color: '#2f5fa3' };
  const tierColor = luminousColor(tier.color);
  ring.style.stroke = tierColor;
  ring.style.strokeDashoffset = String(RING_CIRCUMFERENCE * (1 - ratio));

  const tierEl = $('res-halo-tier');
  tierEl.textContent = tier.label;
  tierEl.style.color = tierColor;
  tierEl.style.background = `${tierColor}26`;

  const lift = Number(result.treatment_lift_pct || 0);
  const liftSign = lift >= 0 ? '+' : '';
  $('res-lift-pill').textContent = `${liftSign}${lift}% est. first-impression receptivity`;

  // Position 5-Tier Life-Benefit Scale Current & Potential markers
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
  const yawDeg = cvM.head_yaw_deg !== undefined ? `${cvM.head_yaw_deg >= 0 ? '+' : ''}${Number(cvM.head_yaw_deg).toFixed(0)}° yaw` : 'Front';
  $('res-pose-vitality').textContent = vitScore !== undefined ? `${yawDeg} · ${Math.round(vitScore)}` : yawDeg;

  const warnings = result.cv_analysis?.warnings || [];
  const warnEl = $('res-warnings-wrap');
  if (warnings.length > 0) {
    warnEl.textContent = warnings.join(' · ');
    warnEl.classList.remove('hidden');
  } else {
    warnEl.classList.add('hidden');
  }

  // Initialize / Update 3D High-Fidelity Brain Viewer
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
  resetWaveUi();
  requestAnimationFrame(() => state.singleViewer._handleResize());
  $('single-node-threshold').value = '0';
  state.singleViewer.setNodeThreshold(0);
  state.singleViewer.setViewLayer('bold');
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

  // Render 4 Clickable Life-Benefit Domain Cards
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

  // Render 6 Bilateral Cortical Network Cards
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

  // Render 4-Stage Neural Impression Cascade
  $('dominant-emotion-summary').textContent =
    result.dominant_emotion?.summary ||
    'From 100ms visual fluency to affective halo appraisal — click any emotion circuit to map it on the cortex';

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

  syncSingleLayerUI('bold', null, null, null);
  syncCameraPresetBtn('single-cam-controls', 'lateral_r');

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

  section.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

async function renderCompareResults(cmp, srcA, srcB) {
  const section = $('compare-results');
  section.classList.remove('hidden');

  $('cmp-res-img-a').src = srcA;
  $('cmp-res-img-b').src = srcB;
  $('cmp-res-score-a').textContent = `Look A · ${cmp.score_a.toFixed(1)}/10`;
  $('cmp-res-score-b').textContent = `Look B · ${cmp.score_b.toFixed(1)}/10`;
  $('cmp-verdict-title').textContent = cmp.verdict_title;
  $('cmp-verdict-summary').textContent = cmp.verdict_summary;

  const tierA = cmp.halo_tier_a?.label || 'Baseline';
  const tierB = cmp.halo_tier_b?.label || 'Variant';
  $('cmp-tier-shift').textContent = `Halo Shift: ${tierA} → ${tierB}`;

  const badge = $('cmp-delta-badge');
  const sign = cmp.score_delta >= 0 ? '+' : '';
  badge.textContent = `${sign}${cmp.score_delta.toFixed(1)} pts`;
  badge.style.color = cmp.score_delta >= 0 ? 'var(--accent-coral)' : 'var(--accent-cobalt)';

  const liftD = Number(cmp.treatment_lift_delta_pct || 0);
  $('cmp-lift-delta').textContent = `${liftD >= 0 ? '+' : ''}${liftD}% receptivity lift`;

  // Render 4 Life-Benefit Domain Shifts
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
    `<h3 class="panel-heading" style="margin-bottom:4px">6-Network Cortical Delta (B − A)</h3>` +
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

  $('compare-drivers-grid').innerHTML = (cmp.drivers || [])
    .map(
      (d) => `
      <article class="tip-card glass-surface">
        <div class="tip-top">
          <span class="tip-category">${escapeHtml(d.category)}</span>
          <span class="tip-roi-link">${escapeHtml(d.target_roi)}</span>
        </div>
        <h3 class="tip-title">${escapeHtml(d.title)}</h3>
        <p class="tip-body">${escapeHtml(d.body)}</p>
        <div class="tip-measured">${escapeHtml(d.measured)}</div>
      </article>`
    )
    .join('');

  section.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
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
          const data = await resp.json();
          await renderSingleResults(data, sampleMeta.image_url);
        }
      });
    });

    const cmpWrap = $('compare-sample-chips');
    cmpWrap.innerHTML = (manifest.compare || [])
      .map(
        (p) => `
        <button type="button" class="sample-chip" data-pair-id="${escapeHtml(p.id)}">
          <img src="${escapeHtml(p.image_b_url)}" alt="${escapeHtml(p.label)}" />
          <span>${escapeHtml(p.label)}</span>
          ${p.score_delta !== undefined ? `<span class="sample-chip-score">${p.score_delta >= 0 ? '+' : ''}${Number(p.score_delta).toFixed(1)}</span>` : ''}
        </button>`
      )
      .join('');

    cmpWrap.querySelectorAll('.sample-chip').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const pid = btn.dataset.pairId;
        const pairMeta = manifest.compare.find((x) => x.id === pid);
        cmpWrap.querySelectorAll('.sample-chip').forEach((el) => el.classList.remove('active'));
        btn.classList.add('active');
        state.activeComparePairId = pid;
        const cmpUrl = IS_STATIC_MODE
          ? `./data/samples/compare_${encodeURIComponent(pid)}.json`
          : `/api/samples/compare/${encodeURIComponent(pid)}`;
        const resp = await fetch(cmpUrl);
        if (resp.ok) {
          const data = await resp.json();
          await renderCompareResults(data, pairMeta.image_a_url, pairMeta.image_b_url);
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
      badge.textContent = 't = 0.0s · Early Visual Fluency (V1–V4)';
      badge.classList.remove('hidden');
      resetPeakBtn.classList.remove('hidden');
    }
  });
}

function setupClipboardPaste() {
  document.addEventListener('paste', (e) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const item of items) {
      if (item.type && item.type.startsWith('image/')) {
        const file = item.getAsFile();
        if (!file) continue;
        if (state.mode === 'single') {
          handleSingleFile(file);
        } else if (!state.compareFileA) {
          handleCompareFile('a', file);
        } else {
          handleCompareFile('b', file);
        }
        break;
      }
    }
  });
}

function setupModal() {
  const modal = $('science-modal');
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
    if (!modal.classList.contains('hidden')) {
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
  setupDropzone($('compare-dropzone-a'), $('compare-input-a'), (f) => handleCompareFile('a', f));
  setupDropzone($('compare-dropzone-b'), $('compare-input-b'), (f) => handleCompareFile('b', f));

  $('single-analyze-btn').addEventListener('click', runSingleUploadAnalysis);
  $('compare-analyze-btn').addEventListener('click', runCompareUploadAnalysis);

  setupCameraButtons('single-cam-controls', () => state.singleViewer);
  setupCameraButtons('compare-cam-controls', () => state.compareViewer);
  setupBrainToolbar();
  setupClipboardPaste();
  setupModal();

  getBrainMesh().catch(() => {});
  if (IS_STATIC_MODE) warmupCorticaModels();
  loadSamplesManifest();
}

init();
