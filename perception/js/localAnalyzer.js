/**
 * Perception Production On-Device Tri-Stream Foundation Neural & Cortical Engine (v4.0).
 *
 * Runs 100% privately in the browser via self-hosted WebAssembly (no external CDN, no COOP/COEP):
 *  1. MediaPipe FaceLandmarker (478 3D landmarks + 10 iris coords + 52 ARKit blendshapes + 4×4 3D pose)
 *  2. MediaPipe SelfieSegmenter (pixel-accurate foreground person-vs-background confidence mask)
 *  3. InsightFace MobileFaceNet WebFace600K (ONNX Runtime Web, 112×112 5-pt aligned flip-averaged 512-D
 *     viewpoint-invariant ventral FFA face-space embedding, Grossman et al., 2019 Nature Communications)
 *  4. OpenAI CLIP ViT-B/32 INT8 (ONNX Runtime Web, 224×224 roll-rectified holistic 512-D vision-language gestalt)
 *  5. Meta DINOv2-Small INT8 (ONNX Runtime Web, 224×224 CLS+PatchMean 768-D -> PCA-256 3D & texture structure)
 *  6. Perception v4.0 Invariant 4-Head Tri-Stream Spherical RBF + Fisher-Untangled Linear FFA/mOFC Encoder
 *     orthogonalized via 19-D Q_inv (race, gender, age, Fitzpatrick L* and ITA°, glasses, hat, beard, blur, pose, smile)
 *  7. Distilled TRIBE v2 20,484-vertex fsaverage5 Cortical Topography + 28 Compositional Observer Brain Profiles
 *     calibrated on PSA001 (Jones et al., 2021, N = 11,570, 41 countries) + MEBeauty per-rater demographic heads
 *     + skin-tone-invariant neuroscience/anthropology cues (Porcheron 2013/2017; Stephen/Perrett 2009/2011; Ward 2018).
 */

import {
  FilesetResolver,
  FaceLandmarker,
  ImageSegmenter,
} from '../vendor/mediapipe/vision_bundle.mjs';
import * as ort from '../vendor/ort/ort.wasm.min.mjs';

const MEDIAPIPE_WASM_DIR = './vendor/mediapipe/wasm';
const FACE_LANDMARKER_MODEL = './vendor/mediapipe/models/face_landmarker.task';
const SELFIE_SEGMENTER_MODEL = './vendor/mediapipe/models/selfie_segmenter.tflite';
const ORT_WASM_DIR = new URL('../vendor/ort/', import.meta.url).href;
const WEBFACE_ONNX_MODEL = './vendor/ort/w600k_mbf.onnx';
const DINOV2_ONNX_MODEL = './vendor/ort/dinov2_small_q8.onnx';
const CLIP_B32_PARTS = [
  './vendor/ort/clip_vit_b32_q8.part0',
  './vendor/ort/clip_vit_b32_q8.part1',
  './vendor/ort/clip_vit_b32_q8.part2',
];
const MODEL_CACHE_NAME = 'perception-v4-models';
const CORTICAL_MODEL_URL = './data/cortical_model.json';
const FFA_KERNEL_URL = './data/ffa_kernel.bin';

// Honest, uninflated 5-tier scale spanning 1.5 – 9.6
export const HALO_TIERS = [
  {
    id: 'friction',
    label: 'Baseline Friction',
    min_score: 1.5,
    max_score: 5.2,
    color: '#8a526e',
    treatment_band: '−9% to −3% reception friction',
    summary:
      'Measurable lighting defects, averted gaze, heavy clutter, or optical softness increase perceptual friction and dampen immediate warmth and credibility.',
  },
  {
    id: 'neutral',
    label: 'Neutral Baseline',
    min_score: 5.3,
    max_score: 6.4,
    color: '#646d7a',
    treatment_band: '−2% to +2% everyday baseline',
    summary:
      'Everyday baseline portrait with clear, controllable upside in lighting direction, camera level, background separation, or facial engagement.',
  },
  {
    id: 'favorable',
    label: 'Favorable Halo',
    min_score: 6.5,
    max_score: 7.4,
    color: '#2f5fa3',
    treatment_band: '+4% to +9% warm-reception lift',
    summary:
      'Clean facial fluency and direct eye contact clear everyday baseline and generate consistent warmth and trustworthiness lift.',
  },
  {
    id: 'advantage',
    label: 'High Advantage',
    min_score: 7.5,
    max_score: 8.3,
    color: '#1f7a73',
    treatment_band: '+10% to +16% social & career halo',
    summary:
      'Strong, balanced engagement across face-selective, trust, visual fluency, and poise networks delivers reliable real-world tailwinds.',
  },
  {
    id: 'magnetic',
    label: 'Magnetic Halo',
    min_score: 8.4,
    max_score: 9.6,
    color: '#c8523d',
    treatment_band: '+17% to +23% magnetic halo lift',
    summary:
      'Studio-grade mastery across invariant facial fluency, directional light, crisp ocular focus, genuine rapport, and eye-level poise.',
  },
];

export const OBSERVER_GENDER_OPTIONS = [
  { id: 'any', label: 'Any Gender' },
  { id: 'female', label: 'Women' },
  { id: 'male', label: 'Men' },
  { id: 'nonbinary', label: 'Non-Binary / LGBTQ+' },
];

export const OBSERVER_RACE_OPTIONS = [
  { id: 'any', label: 'Any Race / Culture' },
  { id: 'black', label: 'Black / African' },
  { id: 'east_asian', label: 'East Asian' },
  { id: 'hispanic_latino', label: 'Hispanic / Latino' },
  { id: 'middle_eastern', label: 'Middle Eastern / MENA' },
  { id: 'south_asian', label: 'South Asian' },
  { id: 'white_european', label: 'White / European' },
];

const VALID_OBSERVER_GENDERS = new Set(['female', 'male', 'nonbinary']);
const VALID_OBSERVER_RACES = new Set([
  'black',
  'east_asian',
  'hispanic_latino',
  'middle_eastern',
  'south_asian',
  'white_european',
]);

export function composeObserverProfileId(gender = 'any', race = 'any') {
  const g = VALID_OBSERVER_GENDERS.has(gender) ? gender : 'any';
  const r = VALID_OBSERVER_RACES.has(race) ? race : 'any';
  if (g === 'any' && r === 'any') return 'typical';
  if (r === 'any') return g;
  if (g === 'any') return r;
  return `${r}_${g}`;
}

export function parseObserverProfileId(profileId = 'typical') {
  const clean = String(profileId || 'typical').trim();
  if (!clean || clean === 'typical') return { gender: 'any', race: 'any' };
  if (VALID_OBSERVER_GENDERS.has(clean)) return { gender: clean, race: 'any' };
  if (VALID_OBSERVER_RACES.has(clean)) return { gender: 'any', race: clean };
  for (const g of VALID_OBSERVER_GENDERS) {
    const suffix = `_${g}`;
    if (clean.endsWith(suffix)) {
      const r = clean.slice(0, -suffix.length);
      if (VALID_OBSERVER_RACES.has(r)) return { gender: g, race: r };
    }
  }
  return { gender: 'any', race: 'any' };
}

// Ordered observer-brain dropdown groups matching cortical_model.json observer_profiles (28 profiles)
export const OBSERVER_PROFILE_GROUPS = [
  {
    group: 'Baseline',
    items: [{ id: 'typical', label: 'Typical Brain (General)' }],
  },
  {
    group: 'By Observer Gender',
    items: [
      { id: 'female', label: "Women's Perception" },
      { id: 'male', label: "Men's Perception" },
      { id: 'nonbinary', label: 'Non-Binary / LGBTQ+' },
    ],
  },
  {
    group: 'By Observer Race / Culture',
    items: [
      { id: 'black', label: 'Black / African' },
      { id: 'east_asian', label: 'East Asian' },
      { id: 'hispanic_latino', label: 'Hispanic / Latino' },
      { id: 'middle_eastern', label: 'Middle Eastern / MENA' },
      { id: 'south_asian', label: 'South Asian' },
      { id: 'white_european', label: 'White / European' },
    ],
  },
  {
    group: 'By Gender × Race',
    items: [
      { id: 'black_female', label: 'Black / African Women' },
      { id: 'black_male', label: 'Black / African Men' },
      { id: 'black_nonbinary', label: 'Black / African Non-Binary / LGBTQ+' },
      { id: 'east_asian_female', label: 'East Asian Women' },
      { id: 'east_asian_male', label: 'East Asian Men' },
      { id: 'east_asian_nonbinary', label: 'East Asian Non-Binary / LGBTQ+' },
      { id: 'hispanic_latino_female', label: 'Hispanic / Latino Women' },
      { id: 'hispanic_latino_male', label: 'Hispanic / Latino Men' },
      { id: 'hispanic_latino_nonbinary', label: 'Hispanic / Latino Non-Binary / LGBTQ+' },
      { id: 'middle_eastern_female', label: 'Middle Eastern Women' },
      { id: 'middle_eastern_male', label: 'Middle Eastern Men' },
      { id: 'middle_eastern_nonbinary', label: 'Middle Eastern Non-Binary / LGBTQ+' },
      { id: 'south_asian_female', label: 'South Asian Women' },
      { id: 'south_asian_male', label: 'South Asian Men' },
      { id: 'south_asian_nonbinary', label: 'South Asian Non-Binary / LGBTQ+' },
      { id: 'white_european_female', label: 'White / European Women' },
      { id: 'white_european_male', label: 'White / European Men' },
      { id: 'white_european_nonbinary', label: 'White / European Non-Binary / LGBTQ+' },
    ],
  },
];

const DEFAULT_OBSERVER_PROFILE = {
  id: 'typical',
  gender: 'any',
  race: 'any',
  label: 'Typical Brain (General Population)',
  short_label: 'Typical Brain',
  n_raters: 11570,
  ffa_lateralization: 0.0,
  diet_race: null,
  diet_gain: 0.0,
  fem_trust_gain: 0.0,
  fem_attr_gain: 0.0,
  masc_poise_gain: 0.0,
  roi_weights: {
    face_cortex: 0.26,
    social_perception: 0.24,
    visual_fluency: 0.14,
    salience_attention: 0.11,
    executive_poise: 0.12,
    aesthetic_valuation: 0.13,
  },
  cue_gains: {
    ocular_symmetry: 1.0,
    smile_expressive: 1.0,
    skin_radiance: 1.0,
    poise_composure: 1.0,
    dominance_structure: 1.0,
    distinctive_salience: 1.0,
    guard_sensitivity: 1.0,
    neutral_composure_bonus: 0.0,
  },
  baseline_attr_shift: 0.0,
  baseline_trust_shift: 0.0,
  halo_summary: 'Balanced global weighting across face-selective, trust, fluency, poise & reward networks.',
  citation: 'Global multi-region cortical baseline (TRIBE v2 · Jones et al., 2021, N=11,570 · 41 countries)',
};

const FALLBACK_ROI_META = {
  face_cortex: {
    name: 'Face-Selective Cortex',
    region_code: 'FFA / OFA',
    fidelity: 'High fMRI Fidelity',
    fidelity_tier: 'high',
    weight: 0.26,
    preset: 'ventral',
    color: '#c8523d',
    description:
      'Fusiform & occipital face areas (FFA/OFA) encoding viewpoint-invariant facial geometry, structural harmony, ocular clarity, and facial radiance.',
  },
  social_perception: {
    name: 'Social & Trust Network',
    region_code: 'pSTS / TPJ',
    fidelity: 'Moderate-High Fidelity',
    fidelity_tier: 'medium_high',
    weight: 0.24,
    preset: 'lateral_r',
    color: '#1f7a73',
    description:
      'Posterior superior temporal sulcus & temporoparietal junction tracking 3D-compensated camera eye contact, genuine warmth, and 100ms trustworthiness.',
  },
  visual_fluency: {
    name: 'Visual Processing Fluency',
    region_code: 'V1–V4 Selectivity',
    fidelity: 'Highest fMRI Fidelity',
    fidelity_tier: 'highest',
    weight: 0.14,
    preset: 'posterior',
    color: '#2f5fa3',
    description:
      'Figure-ground processing ease contrasting crisp facial signal against background edge clutter, ceiling glare, and optical bokeh separation.',
  },
  salience_attention: {
    name: 'Salience & First-Glance Capture',
    region_code: 'aIns / dACC',
    fidelity: 'Moderate-High Fidelity',
    fidelity_tier: 'medium_high',
    weight: 0.11,
    preset: 'lateral_l',
    color: '#c27829',
    description:
      'Anterior insula & dorsal mid-cingulate salience hubs governing immediate eye fixation, expressive distinctiveness, and neckline tonal framing.',
  },
  executive_poise: {
    name: 'Competence & Poise Appraisal',
    region_code: 'dmPFC / IFG',
    fidelity: 'Moderate Fidelity',
    fidelity_tier: 'medium',
    weight: 0.12,
    preset: 'medial',
    color: '#4b5ca8',
    description:
      'Dorsomedial & inferior prefrontal evaluation hubs tracking eye-level 3D pose, low lens distortion, level framing, and composed posture.',
  },
  aesthetic_valuation: {
    name: 'Halo Reward Valuation',
    region_code: 'mOFC / vmPFC',
    fidelity: 'Exploratory · Lower SNR',
    fidelity_tier: 'exploratory',
    weight: 0.13,
    preset: 'medial',
    color: '#b3546c',
    description:
      'Medial orbitofrontal & ventromedial valuation cortex integrating invariant face-space pull, lighting harmony, skin vitality, and positive halo reward.',
  },
};

const FALLBACK_BENEFIT_META = {
  warmth_trust: {
    label: 'Warmth & Trustworthiness',
    short_tag: 'First-100ms Safety & Rapport',
    brain_regions: 'pSTS / TPJ / Ant. Insula / mOFC',
    color: '#1f7a73',
    preset: 'lateral_r',
    research_ref: 'Willis & Todorov (2006) · Jones et al. (2021, PSA001)',
  },
  career_competence: {
    label: 'Career & Competence Halo',
    short_tag: 'Authority, Poise & Hireability',
    brain_regions: 'dmPFC / dlPFC / IFG / ACC',
    color: '#2f5fa3',
    preset: 'medial',
    research_ref: 'Hamermesh (2011) · Hosoda et al. (2003) · Batres & Shiramizu (2022)',
  },
  social_magnetism: {
    label: 'Social & Romantic Magnetism',
    short_tag: 'Aesthetic Pull & Positive Attribution',
    brain_regions: 'FFA / OFA / mOFC / vmPFC',
    color: '#c8523d',
    preset: 'ventral',
    research_ref: 'Chatterjee et al. (2009) · Grossman et al. (2019) · Tsukiura & Cabeza (2011)',
  },
  memorable_presence: {
    label: 'Attention & Memorability',
    short_tag: 'First-Glance Standout & Recall',
    brain_regions: 'Lateral Occipital / Precuneus / Salience',
    color: '#c27829',
    preset: 'posterior',
    research_ref: 'Tsukiura & Cabeza (2011) · Bainbridge et al. (2013)',
  },
};

const FALLBACK_EMOTION_META = {
  warmth_joy: {
    label: 'Warmth & Joy',
    brain_regions: 'mOFC / Rectus / Fusiform Face',
    color: '#d15b43',
    preset: 'ventral',
    is_caution: false,
    insight:
      'Ventral face & orbitofrontal reward parcels respond to genuine smile engagement, balanced light, and radiant corneal catchlights.',
  },
  empathy_connection: {
    label: 'Empathy & Connection',
    brain_regions: 'Anterior Insula / pSTS / TPJ',
    color: '#1f7a73',
    preset: 'lateral_r',
    is_caution: false,
    insight:
      'pSTS and social-mirroring circuits engage strongly when 3D-compensated eye gaze locks directly on the camera lens with open, clear eyes.',
  },
  confidence_composure: {
    label: 'Confidence & Poise',
    brain_regions: 'ACC / Dorsomedial & IFG',
    color: '#2f5fa3',
    preset: 'medial',
    is_caution: false,
    insight:
      'Medial prefrontal & ACC appraisal hubs respond to level eye-height optics, steady 3D head poise, and composed expression.',
  },
  intrigue_salience: {
    label: 'Visual Intrigue',
    brain_regions: 'Mid-Cingulate / Occipital Salience',
    color: '#c27829',
    preset: 'posterior',
    is_caution: false,
    insight:
      'Mid-cingulate & occipital salience hubs lock onto crisp facial contrast, expressive distinctiveness, and decisive tonal framing.',
  },
  calm_serenity: {
    label: 'Calm & Ease',
    brain_regions: 'PCC / Supramarginal / vmPFC',
    color: '#45856f',
    preset: 'lateral_l',
    is_caution: false,
    insight:
      'Posterior cingulate & ease networks stay settled when background clutter is minimal and lighting falloff across the face is gentle.',
  },
  guard_tension: {
    label: 'Guardedness / Tension',
    brain_regions: 'Ant. Insula / Temporal Pole / IFG-Op',
    color: '#8a526e',
    preset: 'lateral_l',
    is_caution: true,
    insight:
      'Threat-monitoring insula & temporal-pole signals rise when eyes avert from the lens, overhead shadows darken the orbits, or antagonistic brow/lip tension appears.',
  },
};

// Canonical MediaPipe 478-landmark anatomical polygon indices
const FACE_OVAL_IDX = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
  152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
];
const LEFT_EYE_POLY = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7];
const RIGHT_EYE_POLY = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382];
const LIPS_OUTER_POLY = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146];
const FOREHEAD_POLY = [10, 338, 297, 332, 284, 300, 293, 334, 296, 336, 9, 107, 66, 105, 63, 70, 54, 103, 67, 109];
const LEFT_CHEEK_POLY = [116, 117, 118, 101, 36, 206, 207, 187, 123];
const RIGHT_CHEEK_POLY = [345, 346, 347, 330, 266, 426, 427, 411, 352];
const LEFT_UNDER_EYE_POLY = [111, 117, 118, 119, 120, 121, 128, 232, 231, 230, 229, 228, 31, 226];
const RIGHT_UNDER_EYE_POLY = [340, 346, 347, 348, 349, 350, 357, 452, 451, 450, 449, 448, 261, 446];

// Pose-rectified 3D bilateral pairs (matching expand_corpus_v3.py exactly)
const BILATERAL_PAIRS_INNER = [
  [33, 263], [133, 362], [159, 386], [145, 374], [70, 300],
  [105, 334], [107, 336], [98, 327], [61, 291], [39, 269],
];
const BILATERAL_PAIRS_OUTER = [
  [234, 454], [116, 345], [123, 352], [172, 397], [136, 365], [149, 378],
];
const MIDLINE_IDX = [10, 151, 9, 168, 6, 197, 195, 5, 4, 1, 2, 164, 0, 17, 152];

// Canonical ArcFace 112x112 5-point template (InsightFace WebFace600K)
const ARCFACE_DST = [
  [38.2946, 51.6963],
  [73.5318, 51.5014],
  [56.0252, 71.7366],
  [41.5493, 92.3655],
  [70.7299, 92.2041],
];

// Singleton model cache so WASM + TFLite + ONNX foundation models initialize only once
const engineCache = {
  initPromise: null,
  faceLandmarker: null,
  imageSegmenter: null,
  webfaceSession: null,
  webfaceInputName: null,
  dinoSession: null,
  dinoInputName: null,
  clipSession: null,
  clipInputName: null,
  corticalModel: null,
  corticalModelPromise: null,
  ready: false,
};

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function round1(v) {
  return Math.round(v * 10) / 10;
}

function round2(v) {
  return Math.round(v * 100) / 100;
}

function round3(v) {
  return Math.round(v * 1000) / 1000;
}

function round4(v) {
  return Math.round(v * 10000) / 10000;
}

function ordinal(val) {
  const n = Math.round(Number(val) || 0);
  const m = n % 100;
  if (m >= 11 && m <= 13) return `${n}th`;
  return `${n}${{ 1: 'st', 2: 'nd', 3: 'rd' }[n % 10] || 'th'}`;
}

export function classifyHaloTier(score10) {
  for (const tier of HALO_TIERS) {
    if (score10 <= tier.max_score) return { ...tier };
  }
  return { ...HALO_TIERS[HALO_TIERS.length - 1] };
}

function domainTierLabel(sc) {
  if (sc >= 82) return 'Magnetic';
  if (sc >= 72) return 'High Advantage';
  if (sc >= 60) return 'Favorable';
  if (sc >= 46) return 'Neutral';
  return 'Friction';
}

function decodeBase64ToBytes(b64) {
  const binStr = atob(b64);
  const bytes = new Uint8Array(binStr.length);
  for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
  return bytes;
}

function decodePackedInt8(packed) {
  if (!packed || !packed.data_b64) return null;
  const bytes = decodeBase64ToBytes(packed.data_b64);
  const int8 = new Int8Array(bytes.buffer);
  const scale = packed.scale || 1;
  const out = new Float32Array(int8.length);
  for (let i = 0; i < int8.length; i++) out[i] = (int8[i] / 127.0) * scale;
  return out;
}

function decodePackedInt8Matrix(packed) {
  if (!packed || !packed.data_b64) return null;
  const bytes = decodeBase64ToBytes(packed.data_b64);
  const int8 = new Int8Array(bytes.buffer);
  const rows = packed.rows;
  const cols = packed.cols;
  const scales = packed.scales;
  const out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const sc = scales[r] / 127.0;
    const off = r * cols;
    for (let c = 0; c < cols; c++) {
      out[off + c] = int8[off + c] * sc;
    }
  }
  return { rows, cols, data: out };
}

function encodeUint8ToBase64Chunked(uint8) {
  const CHUNK = 16384;
  const parts = [];
  for (let i = 0; i < uint8.length; i += CHUNK) {
    const slice = uint8.subarray(i, i + CHUNK);
    let str = '';
    for (let j = 0; j < slice.length; j++) str += String.fromCharCode(slice[j]);
    parts.push(str);
  }
  return btoa(parts.join(''));
}

// Accurate sRGB [0..255] -> CIE L*a*b* (D65) for skin-tone-invariant photometry
function srgbToLab(r, g, b) {
  let rl = r / 255;
  let gl = g / 255;
  let bl = b / 255;
  rl = rl > 0.04045 ? Math.pow((rl + 0.055) / 1.055, 2.4) : rl / 12.92;
  gl = gl > 0.04045 ? Math.pow((gl + 0.055) / 1.055, 2.4) : gl / 12.92;
  bl = bl > 0.04045 ? Math.pow((bl + 0.055) / 1.055, 2.4) : bl / 12.92;

  const x = (rl * 0.4124564 + gl * 0.3575761 + bl * 0.1804375) / 0.95047;
  const y = rl * 0.2126729 + gl * 0.7151522 + bl * 0.0721750;
  const z = (rl * 0.0193339 + gl * 0.1191920 + bl * 0.9503041) / 1.08883;

  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(x);
  const fy = f(y);
  const fz = f(z);

  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

async function fetchCachedUint8(url) {
  const absUrl = typeof window !== 'undefined' ? new URL(url, window.location.href).href : url;
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const hit = await cache.match(absUrl);
      if (hit && hit.ok) {
        return new Uint8Array(await hit.arrayBuffer());
      }
      const res = await fetch(url);
      if (!res.ok) throw new Error(`Failed to fetch model asset: ${url} (${res.status})`);
      try {
        await cache.put(absUrl, res.clone());
      } catch (_quotaErr) {
        // Ignore storage quota or private-mode Cache API errors gracefully
      }
      return new Uint8Array(await res.arrayBuffer());
    } catch (_cacheErr) {
      // Fall through to standard fetch
    }
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch model asset: ${url} (${res.status})`);
  return new Uint8Array(await res.arrayBuffer());
}

async function fetchChunkedCachedUint8(partUrls) {
  const parts = await Promise.all(partUrls.map((u) => fetchCachedUint8(u)));
  let total = 0;
  for (const p of parts) total += p.byteLength;
  const merged = new Uint8Array(total);
  let offset = 0;
  for (const p of parts) {
    merged.set(p, offset);
    offset += p.byteLength;
  }
  return merged;
}

function parseFfaKernelBinary(buf) {
  const dv = new DataView(buf);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic === 'PFK3') {
    const S = dv.getUint32(4, true);
    const D = dv.getUint32(8, true);
    const dW600k = dv.getUint32(12, true);
    const dVitStart = dv.getUint32(16, true);
    const dVitEnd = dv.getUint32(20, true);
    let off = 28;
    const row_scales = new Float32Array(buf, off, S);
    off += S * 4;
    const s_norm_tri = new Float32Array(buf, off, S);
    off += S * 4;
    const s_norm_vit = new Float32Array(buf, off, S);
    off += S * 4;
    const s_norm_pure = new Float32Array(buf, off, S);
    off += S * 4;
    const alpha_tri = new Float32Array(buf, off, S);
    off += S * 4;
    const alpha_vit = new Float32Array(buf, off, S);
    off += S * 4;
    const alpha_pure = new Float32Array(buf, off, S);
    off += S * 4;
    const S_q = new Int8Array(buf, off, S * D);
    return {
      magic,
      S,
      D,
      dW600k,
      dVitStart,
      dVitEnd,
      row_scales,
      s_norm_tri,
      s_norm_vit,
      s_norm_pure,
      alpha_tri,
      alpha_vit,
      alpha_pure,
      S_q,
    };
  }
  if (magic === 'PFK2') {
    const S = dv.getUint32(4, true);
    const D = dv.getUint32(8, true);
    const D_pure = dv.getUint32(12, true);
    const gamma_dual = dv.getFloat32(16, true);
    const gamma_pure = dv.getFloat32(20, true);

    let off = 24;
    const alpha_dual = new Float32Array(buf, off, S);
    off += S * 4;
    const alpha_pure = new Float32Array(buf, off, S);
    off += S * 4;
    const row_scales = new Float32Array(buf, off, S);
    off += S * 4;
    const s_norm_dual = new Float32Array(buf, off, S);
    off += S * 4;
    const s_norm_pure = new Float32Array(buf, off, S);
    off += S * 4;
    const S_q = new Int8Array(buf, off, S * D);
    return { magic, S, D, D_pure, gamma_dual, gamma_pure, alpha_dual, alpha_pure, row_scales, s_norm_dual, s_norm_pure, S_q };
  }
  throw new Error(`Unexpected FFA kernel bank magic: ${magic}`);
}

export async function loadCorticalModel() {
  if (engineCache.corticalModel) return engineCache.corticalModel;
  if (!engineCache.corticalModelPromise) {
    engineCache.corticalModelPromise = Promise.all([
      fetch(CORTICAL_MODEL_URL).then((res) => {
        if (!res.ok) throw new Error('Failed to load distilled TRIBE v2 cortical model');
        return res.json();
      }),
      fetch(FFA_KERNEL_URL)
        .then((res) => (res.ok ? res.arrayBuffer() : null))
        .catch(() => null),
    ]).then(([raw, kernelBuf]) => {
      const encRaw = raw.ffa_encoder || null;
      let ffaEncoder = null;
      if (encRaw) {
        const parsedKernel = kernelBuf ? parseFfaKernelBinary(kernelBuf) : null;
        if (parsedKernel && parsedKernel.magic === 'PFK3') {
          ffaEncoder = {
            version: encRaw.version || 'v4.0-tri-stream-spherical-rbf',
            feature_weights: encRaw.feature_weights,
            dino_pca_mean: Float64Array.from(encRaw.dino_pca_mean),
            dino_pca_components: decodePackedInt8Matrix(encRaw.dino_pca_components),
            geom_mean: Float64Array.from(encRaw.geom_mean),
            geom_std: Float64Array.from(encRaw.geom_std),
            q_inv: decodePackedInt8Matrix(encRaw.q_inv),
            gamma_tri: encRaw.gamma_tri,
            gamma_vit: encRaw.gamma_vit,
            gamma_pure: encRaw.gamma_pure,
            norm_tri: encRaw.norm_tri,
            norm_vit: encRaw.norm_vit,
            norm_pure: encRaw.norm_pure,
            w_lin: decodePackedInt8(encRaw.w_lin),
            b_lin: encRaw.b_lin,
            ensemble_betas: encRaw.ensemble_betas,
            post_debias_w: Float64Array.from(encRaw.post_debias_w),
            ens_norm: encRaw.ens_norm,
            calibration: encRaw.calibration || { center_100: 58.0, scale_100: 15.5 },
            kernel: parsedKernel,
          };
        } else if (parsedKernel && parsedKernel.magic === 'PFK2') {
          ffaEncoder = {
            arch: encRaw.arch,
            feature_weights: encRaw.feature_weights,
            el_pca_mean: Float64Array.from(encRaw.el_pca_mean),
            el_pca_components: decodePackedInt8Matrix(encRaw.el_pca_components),
            geom_mean: Float64Array.from(encRaw.geom_mean),
            geom_std: Float64Array.from(encRaw.geom_std),
            q_inv: decodePackedInt8Matrix(encRaw.q_inv),
            w_deb: Float64Array.from(encRaw.w_deb),
            bias_dual_norm: encRaw.bias_dual_norm,
            bias_pure_norm: encRaw.bias_pure_norm,
            w_lin: decodePackedInt8(encRaw.w_lin),
            b_lin: encRaw.b_lin,
            beta_dual: encRaw.beta_dual,
            beta_pure: encRaw.beta_pure,
            beta_lin: encRaw.beta_lin,
            ens_mean: encRaw.ens_mean,
            ens_std: encRaw.ens_std,
            kernel: parsedKernel,
          };
        }
      }

      const ofsRaw = raw.observer_face_space || null;
      let observerFaceSpace = null;
      if (ofsRaw) {
        const prefHeads = {};
        for (const [cohort, hd] of Object.entries(ofsRaw.preference_heads || {})) {
          if (hd && hd.w) {
            prefHeads[cohort] = {
              gain: hd.gain || 0,
              bias: hd.bias || 0,
              w: decodePackedInt8(hd.w),
            };
          }
        }
        observerFaceSpace = {
          diet_races: ofsRaw.diet_races || [],
          diet_clip_weight: ofsRaw.diet_clip_weight ?? 0.65,
          diet_prototypes: decodePackedInt8Matrix(ofsRaw.diet_prototypes),
          diet_stats: ofsRaw.diet_stats || {},
          dimorphism_clip_weight: ofsRaw.dimorphism_clip_weight ?? 0.65,
          dimorphism_dino_weight: ofsRaw.dimorphism_dino_weight ?? 0.45,
          dimorphism_el_weight: ofsRaw.dimorphism_el_weight ?? 0.6,
          dimorphism_axis: decodePackedInt8(ofsRaw.dimorphism_axis),
          dimorphism_mean: ofsRaw.dimorphism_mean ?? 0,
          dimorphism_std: Math.max(1e-4, ofsRaw.dimorphism_std ?? 1),
          preference_heads: prefHeads,
        };
      }

      const decoded = {
        version: raw.version,
        n_vertices: raw.n_vertices,
        sample_names: raw.sample_names || [],
        mean_bold: decodePackedInt8(raw.mean_bold),
        eigenmodes: (raw.eigenmodes || []).map(decodePackedInt8),
        sample_mode_coords: raw.sample_mode_coords || {},
        roi_baseline_means: raw.roi_baseline_means || {},
        visual_prototypes: raw.visual_prototypes || {},
        visual_prototype_space: raw.visual_prototype_space || 'clip_b32_512_plus_dinov2_s_768',
        ffa_encoder: ffaEncoder,
        observer_face_space: observerFaceSpace,
        observer_profiles: raw.observer_profiles || { typical: DEFAULT_OBSERVER_PROFILE },
        benchmarks_summary: raw.benchmarks_summary || {},
        calibration_meta: raw.calibration_meta || {},
      };
      engineCache.corticalModel = decoded;
      return decoded;
    });
  }
  return engineCache.corticalModelPromise;
}

export function getObserverProfile(corticalModel, profileId = 'typical') {
  const map = corticalModel?.observer_profiles || {};
  return map[profileId] || map.typical || DEFAULT_OBSERVER_PROFILE;
}

async function ensureModelsLoaded(onProgress = null) {
  if (engineCache.ready) return engineCache;
  if (!engineCache.initPromise) {
    engineCache.initPromise = (async () => {
      if (onProgress) {
        onProgress({
          stage: 'init',
          progress: 8,
          message: 'Loading WebFace600K FFA, Meta DINOv2-Small, OpenAI CLIP ViT-B/32 & 478-landmark 3D encoders...',
        });
      }

      // Single-threaded WASM for universal static-host compatibility (no COOP/COEP headers required)
      ort.env.wasm.wasmPaths = ORT_WASM_DIR;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;

      // Parallel HTTP/2 + Cache API fetches (browser caches permanently after first load)
      const [vision, corticalModel, wfBytes, dinoBytes, clipBytes] = await Promise.all([
        FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_DIR),
        loadCorticalModel(),
        fetchCachedUint8(WEBFACE_ONNX_MODEL),
        fetchCachedUint8(DINOV2_ONNX_MODEL),
        fetchChunkedCachedUint8(CLIP_B32_PARTS),
      ]);

      if (onProgress) {
        onProgress({
          stage: 'init',
          progress: 18,
          message: 'Compiling local WebAssembly neural sessions (WebFace600K · DINOv2 · CLIP ViT-B/32)...',
        });
      }

      const ortOpts = {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      };
      const webfaceSession = await ort.InferenceSession.create(wfBytes, ortOpts);
      const dinoSession = await ort.InferenceSession.create(dinoBytes, ortOpts);
      const clipSession = await ort.InferenceSession.create(clipBytes, ortOpts);

      const createTask = async (factory, modelPath, extraOpts) => {
        try {
          return await factory.createFromOptions(vision, {
            baseOptions: { modelAssetPath: modelPath, delegate: 'CPU' },
            runningMode: 'IMAGE',
            ...extraOpts,
          });
        } catch (_err) {
          return await factory.createFromOptions(vision, {
            baseOptions: { modelAssetPath: modelPath },
            runningMode: 'IMAGE',
            ...extraOpts,
          });
        }
      };

      const [faceLandmarker, imageSegmenter] = await Promise.all([
        createTask(FaceLandmarker, FACE_LANDMARKER_MODEL, {
          numFaces: 3,
          minFaceDetectionConfidence: 0.35,
          minFacePresenceConfidence: 0.35,
          outputFaceBlendshapes: true,
          outputFacialTransformationMatrixes: true,
        }),
        createTask(ImageSegmenter, SELFIE_SEGMENTER_MODEL, {
          outputCategoryMask: false,
          outputConfidenceMasks: true,
        }),
      ]);

      engineCache.faceLandmarker = faceLandmarker;
      engineCache.imageSegmenter = imageSegmenter;
      engineCache.webfaceSession = webfaceSession;
      engineCache.webfaceInputName = webfaceSession.inputNames[0];
      engineCache.dinoSession = dinoSession;
      engineCache.dinoInputName = dinoSession.inputNames[0];
      engineCache.clipSession = clipSession;
      engineCache.clipInputName = clipSession.inputNames[0];
      engineCache.corticalModel = corticalModel;
      engineCache.ready = true;
      return engineCache;
    })().catch((err) => {
      engineCache.initPromise = null;
      throw err;
    });
  }
  return engineCache.initPromise;
}

export function warmupPerceptionModels() {
  ensureModelsLoaded().catch(() => {});
}

export function getPerceptionEngineStatus() {
  return { ready: engineCache.ready, version: engineCache.corticalModel?.version || '4.0-tri-stream-foundation' };
}

export const warmupCorticaModels = warmupPerceptionModels;
export const getCorticaEngineStatus = getPerceptionEngineStatus;

async function decodeImageInput(input) {
  if (input instanceof HTMLImageElement) {
    return {
      img: input,
      naturalWidth: input.naturalWidth || input.width,
      naturalHeight: input.naturalHeight || input.height,
      name: input.alt || 'portrait.jpg',
    };
  }
  if (typeof input === 'string') {
    const img = await new Promise((resolve, reject) => {
      const el = new Image();
      el.crossOrigin = 'anonymous';
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error(`Could not load portrait image: ${input}`));
      el.src = input;
    });
    return {
      img,
      naturalWidth: img.naturalWidth || img.width,
      naturalHeight: img.naturalHeight || img.height,
      name: input.split('/').pop() || 'portrait.jpg',
    };
  }
  const dataUrl = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error('Could not read uploaded portrait file.'));
    reader.readAsDataURL(input);
  });
  const img = await new Promise((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error('Unsupported or corrupted image file.'));
    el.src = dataUrl;
  });
  return {
    img,
    naturalWidth: img.naturalWidth || img.width,
    naturalHeight: img.naturalHeight || img.height,
    name: input.name || 'portrait.jpg',
  };
}

function drawAspectPreservedCanvas(img, maxDim = 640) {
  const sw = img.naturalWidth || img.width;
  const sh = img.naturalHeight || img.height;
  const scale = Math.min(1, maxDim / Math.max(sw, sh));
  const w = Math.max(64, Math.round(sw * scale));
  const h = Math.max(64, Math.round(sh * scale));
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, w, h);
  return { canvas, ctx, w, h, imgData: ctx.getImageData(0, 0, w, h) };
}

function rasterizePolygonMask(w, h, landmarks, indices) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = '#fff';
  ctx.beginPath();
  for (let i = 0; i < indices.length; i++) {
    const lm = landmarks[indices[i]];
    if (!lm) continue;
    const x = lm.x * w;
    const y = lm.y * h;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.closePath();
  ctx.fill();
  const data = ctx.getImageData(0, 0, w, h).data;
  const mask = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    mask[i] = data[i * 4] > 127 ? 1 : 0;
  }
  return mask;
}

/**
 * Extract true row-major 3x3 rotation matrix R and Euler angles from MediaPipe Web's
 * 4x4 facial transformation matrix (stored column-major in MediaPipe Tasks JS).
 * Guarantees exact sign & coordinate parity with Python MediaPipe FaceLandmarker!
 */
function extractRotationAndPose(matData) {
  if (!matData || matData.length < 16) {
    return {
      R: [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
      ],
      yaw: 0,
      pitch: 0,
      roll: 0,
    };
  }
  // Column-major matData: element (row r, col c) sits at matData[c * 4 + r]
  const r00 = matData[0], r01 = matData[4], r02 = matData[8];
  const r10 = matData[1], r11 = matData[5], r12 = matData[9];
  const r20 = matData[2], r21 = matData[6], r22 = matData[10];

  const pitch = (Math.atan2(-r21, r22) * 180) / Math.PI;
  const yaw = (Math.atan2(r20, Math.hypot(r21, r22)) * 180) / Math.PI;
  const roll = (Math.atan2(r10, r00) * 180) / Math.PI;
  return {
    R: [
      [r00, r01, r02],
      [r10, r11, r12],
      [r20, r21, r22],
    ],
    yaw,
    pitch,
    roll,
  };
}

/**
 * Exact 3D pose-rectified (y_up_RT) morphological feature extractor (22-D).
 * Matches expand_corpus_v3.py::extract_geom_affect bit-for-bit!
 */
function extract3DGeomFeatures(lms, R, yaw, w, h) {
  const n = Math.min(468, lms.length);
  const nasX = lms[168].x * w;
  const nasY = -lms[168].y * h;
  const nasZ = -lms[168].z * w;

  const r00 = R[0][0], r01 = R[0][1], r02 = R[0][2];
  const r10 = R[1][0], r11 = R[1][1], r12 = R[1][2];
  const r20 = R[2][0], r21 = R[2][1], r22 = R[2][2];

  const px = new Float64Array(n);
  const py = new Float64Array(n);
  const pz = new Float64Array(n);

  // p3 = R^T @ (pts - pts[168])
  for (let i = 0; i < n; i++) {
    const dx = lms[i].x * w - nasX;
    const dy = -lms[i].y * h - nasY;
    const dz = -lms[i].z * w - nasZ;
    px[i] = r00 * dx + r10 * dy + r20 * dz;
    py[i] = r01 * dx + r11 * dy + r21 * dz;
    pz[i] = r02 * dx + r12 * dy + r22 * dz;
  }

  const iod3d = Math.max(
    1e-5,
    Math.hypot(px[263] - px[33], py[263] - py[33], pz[263] - pz[33])
  );
  for (let i = 0; i < n; i++) {
    px[i] /= iod3d;
    py[i] /= iod3d;
    pz[i] /= iod3d;
  }

  // Recenter X by sagittal midline median
  const midXs = MIDLINE_IDX.map((idx) => px[idx]).sort((a, b) => a - b);
  const midMed = midXs[Math.floor(midXs.length / 2)];
  for (let i = 0; i < n; i++) px[i] -= midMed;

  const yawCos = Math.max(0.35, Math.cos((yaw * Math.PI) / 180));
  let syIn = 0, sxIn = 0;
  for (const [l, r] of BILATERAL_PAIRS_INNER) {
    syIn += Math.abs(py[l] - py[r]);
    sxIn += Math.abs(Math.abs(px[l]) - Math.abs(px[r]));
  }
  syIn /= BILATERAL_PAIRS_INNER.length;
  sxIn /= BILATERAL_PAIRS_INNER.length;

  let syOut = 0, sxOut = 0;
  for (const [l, r] of BILATERAL_PAIRS_OUTER) {
    syOut += Math.abs(py[l] - py[r]);
    sxOut += Math.abs(Math.abs(px[l]) - Math.abs(px[r]));
  }
  syOut /= BILATERAL_PAIRS_OUTER.length;
  sxOut /= BILATERAL_PAIRS_OUTER.length;

  let midMean = 0;
  for (const idx of MIDLINE_IDX) midMean += px[idx];
  midMean /= MIDLINE_IDX.length;
  let midVar = 0;
  for (const idx of MIDLINE_IDX) {
    const d = px[idx] - midMean;
    midVar += d * d;
  }
  const midStraight = Math.sqrt(midVar / MIDLINE_IDX.length);

  const sym3dErr =
    syIn * 1.15 +
    syOut * 0.65 +
    sxIn * (0.45 * yawCos) +
    sxOut * (0.20 * yawCos * yawCos * yawCos) +
    midStraight * 1.1;

  const d3 = (a, b) => Math.hypot(px[a] - px[b], py[a] - py[b], pz[a] - pz[b]);
  const bizyg = Math.max(0.5, d3(234, 454));
  const bigonial = Math.max(0.3, d3(172, 397));
  const faceH3 = Math.max(0.8, d3(10, 152));
  const upperThird = d3(10, 9);
  const midThird = d3(9, 2);
  const lowerThird = d3(2, 152);
  const eyeW = 0.5 * (Math.max(0.1, d3(33, 133)) + Math.max(0.1, d3(362, 263)));
  const eyeH = 0.5 * (d3(159, 145) + d3(386, 374));
  const interInner = d3(133, 362);
  const mouthW = d3(61, 291);
  const lipH = d3(0, 17);
  const upperLipH = d3(0, 13);
  const lowerLipH = d3(14, 17);
  const philtrum = d3(2, 0);
  const chinH = d3(17, 152);
  const browH = 0.5 * (Math.abs(py[105] - py[159]) + Math.abs(py[334] - py[386]));
  const canthalTilt =
    0.5 *
    ((Math.atan2(py[33] - py[133], Math.max(1e-4, Math.abs(px[33] - px[133]))) * 180) / Math.PI +
      (Math.atan2(py[263] - py[362], Math.max(1e-4, Math.abs(px[263] - px[362]))) * 180) / Math.PI);
  const cheekProm = 0.5 * (pz[116] + pz[345]) - 0.5 * (pz[234] + pz[454]);
  const chinProj = pz[152] - 0.5 * (pz[172] + pz[397]);

  const geomVec = new Float64Array([
    sym3dErr,
    syIn,
    syOut,
    sxIn,
    midStraight,
    bizyg / faceH3,
    bigonial / bizyg,
    upperThird / faceH3,
    midThird / faceH3,
    lowerThird / faceH3,
    midThird / Math.max(0.1, lowerThird),
    eyeW / bizyg,
    eyeH / eyeW,
    interInner / eyeW,
    mouthW / bizyg,
    lipH / Math.max(0.1, mouthW),
    upperLipH / Math.max(0.05, lowerLipH),
    philtrum / Math.max(0.1, chinH),
    browH / eyeW,
    canthalTilt / 15.0,
    cheekProm,
    chinProj,
  ]);

  return { geomVec, sym3dErr, midThird, lowerThird };
}

/**
 * 2D Similarity Transform matching OpenCV / Umeyama 5-point alignment for ArcFace 112x112.
 */
function similarityTransform2D(src, dst) {
  let sx = 0, sy = 0, dx = 0, dy = 0;
  for (let i = 0; i < src.length; i++) {
    sx += src[i][0]; sy += src[i][1];
    dx += dst[i][0]; dy += dst[i][1];
  }
  sx /= src.length; sy /= src.length;
  dx /= dst.length; dy /= dst.length;

  let denom = 0, aNum = 0, bNum = 0;
  for (let i = 0; i < src.length; i++) {
    const ux = src[i][0] - sx;
    const uy = src[i][1] - sy;
    const vx = dst[i][0] - dx;
    const vy = dst[i][1] - dy;
    denom += ux * ux + uy * uy;
    aNum += ux * vx + uy * vy;
    bNum += ux * vy - uy * vx;
  }
  denom = Math.max(1e-8, denom);
  const a = aNum / denom;
  const b = bNum / denom;
  const tx = dx - (a * sx - b * sy);
  const ty = dy - (b * sx + a * sy);
  return { a, b, tx, ty };
}

/**
 * Extract 512-D flip-averaged InsightFace MobileFaceNet WebFace600K FFA face-space embedding.
 */
async function extractWebFace600kEmbedding(models, canvas, lms) {
  const w = canvas.width;
  const h = canvas.height;
  const src5 = [
    [0.5 * (lms[33].x + lms[133].x) * w, 0.5 * (lms[33].y + lms[133].y) * h],
    [0.5 * (lms[362].x + lms[263].x) * w, 0.5 * (lms[362].y + lms[263].y) * h],
    [lms[1].x * w, lms[1].y * h],
    [lms[61].x * w, lms[61].y * h],
    [lms[291].x * w, lms[291].y * h],
  ];
  const { a, b, tx, ty } = similarityTransform2D(src5, ARCFACE_DST);

  const aligned = document.createElement('canvas');
  aligned.width = 112;
  aligned.height = 112;
  const ctx = aligned.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = '#808080';
  ctx.fillRect(0, 0, 112, 112);
  ctx.setTransform(a, b, -b, a, tx, ty);
  ctx.drawImage(canvas, 0, 0);
  ctx.setTransform(1, 0, 0, 1, 0, 0);

  const rgba = ctx.getImageData(0, 0, 112, 112).data;
  const area = 112 * 112;
  const tOrig = new Float32Array(3 * area);
  const tFlip = new Float32Array(3 * area);

  for (let y = 0; y < 112; y++) {
    const rowOff = y * 112;
    for (let x = 0; x < 112; x++) {
      const idx = rowOff + x;
      const p = idx * 4;
      const r = (rgba[p] - 127.5) / 127.5;
      const g = (rgba[p + 1] - 127.5) / 127.5;
      const bl = (rgba[p + 2] - 127.5) / 127.5;

      tOrig[idx] = r;
      tOrig[area + idx] = g;
      tOrig[2 * area + idx] = bl;

      const fx = rowOff + (111 - x);
      tFlip[fx] = r;
      tFlip[area + fx] = g;
      tFlip[2 * area + fx] = bl;
    }
  }

  const inName = models.webfaceInputName;
  const out1 = await models.webfaceSession.run({ [inName]: new ort.Tensor('float32', tOrig, [1, 3, 112, 112]) });
  const out2 = await models.webfaceSession.run({ [inName]: new ort.Tensor('float32', tFlip, [1, 3, 112, 112]) });
  const v1 = out1[Object.keys(out1)[0]].data;
  const v2 = out2[Object.keys(out2)[0]].data;

  const emb = new Float64Array(v1.length);
  let normSq = 0;
  for (let i = 0; i < v1.length; i++) {
    const s = v1[i] + v2[i];
    emb[i] = s;
    normSq += s * s;
  }
  const invNorm = 1.0 / Math.max(1e-8, Math.sqrt(normSq));
  for (let i = 0; i < emb.length; i++) emb[i] *= invNorm;
  return emb;
}

/**
 * Extract roll-rectified 224x224 holistic portrait crop (exact bit-parity with
 * extract_v4_foundation.py::make_holistic_crop_224 for OpenAI CLIP ViT-B/32 & Meta DINOv2-Small).
 */
function makeHolisticCrop224(canvas, lms) {
  const w = canvas.width;
  const h = canvas.height;
  const lx = 0.5 * (lms[33].x + lms[133].x) * w;
  const ly = 0.5 * (lms[33].y + lms[133].y) * h;
  const rx = 0.5 * (lms[362].x + lms[263].x) * w;
  const ry = 0.5 * (lms[362].y + lms[263].y) * h;
  const midX = 0.5 * (lx + rx);
  const midY = 0.5 * (ly + ry);
  const dx = rx - lx;
  const dy = ry - ly;
  const iod = Math.max(12.0, Math.hypot(dx, dy));
  const rollRad = Math.atan2(dy, dx);
  const cosR = Math.cos(rollRad);
  const sinR = Math.sin(rollRad);
  const cx = midX - sinR * (0.28 * iod);
  const cy = midY + cosR * (0.28 * iod);
  const sc = 224.0 / (3.65 * iod);

  const crop = document.createElement('canvas');
  crop.width = 224;
  crop.height = 224;
  const ctx = crop.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = '#808080';
  ctx.fillRect(0, 0, 224, 224);
  ctx.translate(112, 112);
  ctx.scale(sc, sc);
  ctx.rotate(-rollRad);
  ctx.translate(-cx, -cy);
  ctx.drawImage(canvas, 0, 0);
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  return ctx.getImageData(0, 0, 224, 224).data;
}

/**
 * Extract 512-D OpenAI CLIP ViT-B/32 (INT8 ONNX WASM) holistic visual-semantic embedding.
 */
async function extractClipB32Embedding(models, cropRgba) {
  const area = 224 * 224;
  const tensorData = new Float32Array(3 * area);
  const inv255 = 1.0 / 255.0;
  const m0 = 0.48145466, m1 = 0.4578275, m2 = 0.40821073;
  const s0 = 1.0 / 0.26862954, s1 = 1.0 / 0.26130258, s2 = 1.0 / 0.27577711;
  for (let i = 0; i < area; i++) {
    const p = i * 4;
    tensorData[i] = (cropRgba[p] * inv255 - m0) * s0;
    tensorData[area + i] = (cropRgba[p + 1] * inv255 - m1) * s1;
    tensorData[2 * area + i] = (cropRgba[p + 2] * inv255 - m2) * s2;
  }
  const out = await models.clipSession.run({
    [models.clipInputName]: new ort.Tensor('float32', tensorData, [1, 3, 224, 224]),
  });
  const vec = out[Object.keys(out)[0]].data;
  const emb = new Float64Array(vec.length);
  let normSq = 0;
  for (let i = 0; i < vec.length; i++) {
    emb[i] = vec[i];
    normSq += vec[i] * vec[i];
  }
  const invNorm = 1.0 / Math.max(1e-8, Math.sqrt(normSq));
  for (let i = 0; i < emb.length; i++) emb[i] *= invNorm;
  return emb;
}

/**
 * Extract 768-D Meta DINOv2-Small (INT8 ONNX WASM) CLS + PatchMean 3D/texture embedding.
 */
async function extractDinoV2SmallEmbedding(models, cropRgba) {
  const area = 224 * 224;
  const tensorData = new Float32Array(3 * area);
  const inv255 = 1.0 / 255.0;
  const m0 = 0.485, m1 = 0.456, m2 = 0.406;
  const s0 = 1.0 / 0.229, s1 = 1.0 / 0.224, s2 = 1.0 / 0.225;
  for (let i = 0; i < area; i++) {
    const p = i * 4;
    tensorData[i] = (cropRgba[p] * inv255 - m0) * s0;
    tensorData[area + i] = (cropRgba[p + 1] * inv255 - m1) * s1;
    tensorData[2 * area + i] = (cropRgba[p + 2] * inv255 - m2) * s2;
  }
  const out = await models.dinoSession.run({
    [models.dinoInputName]: new ort.Tensor('float32', tensorData, [1, 3, 224, 224]),
  });
  const tOut = out[Object.keys(out)[0]];
  const data = tOut.data;
  const nTokens = tOut.dims?.[1] || Math.floor(data.length / 384);
  const hidden = tOut.dims?.[2] || 384;
  const nPatches = Math.max(1, nTokens - 1);

  const emb = new Float64Array(hidden * 2);
  for (let c = 0; c < hidden; c++) emb[c] = data[c]; // CLS token
  for (let t = 1; t < nTokens; t++) {
    const off = t * hidden;
    for (let c = 0; c < hidden; c++) emb[hidden + c] += data[off + c];
  }
  const invP = 1.0 / nPatches;
  for (let c = 0; c < hidden; c++) emb[hidden + c] *= invP;

  let normSq = 0;
  for (let i = 0; i < emb.length; i++) normSq += emb[i] * emb[i];
  const invNorm = 1.0 / Math.max(1e-8, Math.sqrt(normSq));
  for (let i = 0; i < emb.length; i++) emb[i] *= invNorm;
  return emb;
}

/**
 * Compute continuous Valentine (1991) / Golby (2001) visual-diet face-space affinities,
 * race-invariant facial-dimorphism score, and empirical MEBeauty per-rater observer preference shifts.
 */
function computeObserverFaceSpaceCoords(w600k, clipB32, dino256, xRawU, ofs) {
  const dietAffinities = {};
  const obsPrefShifts = {};
  let femScore = 0.0;
  if (!ofs || !w600k) {
    return { diet_affinities: dietAffinities, fem_score: femScore, obs_pref_shifts: obsPrefShifts };
  }

  // 1. Continuous 6-race Visual-Diet Prototypes in L2-normalized [w600k, clip_b32 * diet_clip_weight]
  const races = ofs.diet_races || [];
  const protos = ofs.diet_prototypes;
  if (protos && races.length === protos.rows && clipB32) {
    const cW = ofs.diet_clip_weight ?? 0.65;
    const dLen = w600k.length + clipB32.length;
    const dietVec = new Float64Array(dLen);
    let dNormSq = 0;
    for (let i = 0; i < w600k.length; i++) {
      dietVec[i] = w600k[i];
      dNormSq += w600k[i] * w600k[i];
    }
    for (let i = 0; i < clipB32.length; i++) {
      const v = clipB32[i] * cW;
      dietVec[w600k.length + i] = v;
      dNormSq += v * v;
    }
    const dInv = 1.0 / Math.max(1e-8, Math.sqrt(dNormSq));
    for (let i = 0; i < dLen; i++) dietVec[i] *= dInv;

    const cols = Math.min(dLen, protos.cols);
    for (let r = 0; r < races.length; r++) {
      const rKey = races[r];
      let dot = 0;
      const off = r * protos.cols;
      for (let c = 0; c < cols; c++) dot += dietVec[c] * protos.data[off + c];
      const st = ofs.diet_stats?.[rKey] || { mean: 0, std: 1 };
      const z = (dot - st.mean) / Math.max(1e-4, st.std);
      dietAffinities[rKey] = round3(Math.tanh(z * 0.65));
    }
  }

  // 2. Race-invariant Facial Dimorphism Axis in [w600k, clip_b32 * 0.65, dino_256 * 0.45]
  const axis = ofs.dimorphism_axis;
  if (axis && clipB32 && dino256) {
    const cW = ofs.dimorphism_clip_weight ?? 0.65;
    const dW = ofs.dimorphism_dino_weight ?? 0.45;
    let dot = 0;
    const nW = Math.min(w600k.length, 512);
    for (let i = 0; i < nW; i++) dot += w600k[i] * axis[i];
    const nC = Math.min(clipB32.length, Math.max(0, axis.length - 512));
    for (let i = 0; i < nC; i++) dot += clipB32[i] * cW * axis[512 + i];
    const nD = Math.min(dino256.length, Math.max(0, axis.length - 1024));
    for (let i = 0; i < nD; i++) dot += dino256[i] * dW * axis[1024 + i];
    const zFem = (dot - (ofs.dimorphism_mean ?? 0)) / Math.max(1e-4, ofs.dimorphism_std ?? 1);
    femScore = round3(Math.tanh(zFem * 0.65));
  }

  // 3. Empirical MEBeauty per-rater demographic preference residual heads (zero for Typical Brain!)
  const prefHeads = ofs.preference_heads || {};
  if (xRawU) {
    for (const [cohort, hd] of Object.entries(prefHeads)) {
      if (!hd?.w || !hd.gain) continue;
      let dot = hd.bias || 0;
      const len = Math.min(xRawU.length, hd.w.length);
      for (let i = 0; i < len; i++) dot += xRawU[i] * hd.w[i];
      obsPrefShifts[cohort] = round4(hd.gain * Math.tanh(dot * 0.75));
    }
  }

  return { diet_affinities: dietAffinities, fem_score: femScore, obs_pref_shifts: obsPrefShifts };
}

/**
 * Run Perception v4.0 Invariant 4-Head Tri-Stream Spherical Full-Rank RBF Kernel (`PFK3`)
 * (Tri-1302 + ViT-768 + Pure-FFA-512 + Fisher-Untangled Linear) + 19-D Post-Kernel Fairness Debiasing.
 * Also projects continuous Valentine/Golby visual-diet, dimorphism, and empirical MEBeauty observer heads.
 */
function predictFfaNeuralCore(w600k, clipB32, dinoS, geomVec, corticalModel) {
  const ffaEncoder = corticalModel?.ffa_encoder;
  if (!ffaEncoder || !w600k || !clipB32 || !dinoS || ffaEncoder.kernel?.magic !== 'PFK3') {
    return {
      z_ffa: 0.0,
      ffa_core_100: 58.0,
      lin_z: 0.0,
      rbf_tri_z: 0.0,
      rbf_vit_z: 0.0,
      rbf_pure_z: 0.0,
      diet_affinities: {},
      fem_score: 0.0,
      obs_pref_shifts: {},
    };
  }

  const fw = ffaEncoder.feature_weights;
  const nW = w600k.length; // 512
  const nC = clipB32.length; // 512
  const pcaComp = ffaEncoder.dino_pca_components; // [256, 768]
  const pcaMean = ffaEncoder.dino_pca_mean;
  const nD = pcaComp.rows; // 256
  const nDRaw = Math.min(dinoS.length, pcaComp.cols);

  // 1. PCA-256 compress & L2-normalize Meta DINOv2-Small stream
  const dinoCentered = new Float64Array(nDRaw);
  for (let i = 0; i < nDRaw; i++) dinoCentered[i] = dinoS[i] - pcaMean[i];
  const dino256 = new Float64Array(nD);
  let dNormSq = 0;
  for (let r = 0; r < nD; r++) {
    let acc = 0;
    const off = r * pcaComp.cols;
    for (let c = 0; c < nDRaw; c++) acc += dinoCentered[c] * pcaComp.data[off + c];
    dino256[r] = acc;
    dNormSq += acc * acc;
  }
  const dInvNorm = 1.0 / Math.max(1e-8, Math.sqrt(dNormSq));
  for (let r = 0; r < nD; r++) dino256[r] *= dInvNorm;

  // 2. Assemble 1,302-D Tri-Stream feature vector X = [w600k(512), clip(512), dino256(256), geom_z(22)]
  const nG = geomVec.length; // 22
  const D = nW + nC + nD + nG;
  const X = new Float64Array(D);
  const wW = fw.w600k ?? 1.0;
  const wC = fw.clip_b32 ?? 0.88;
  const wD = fw.dino_256 ?? 0.72;
  const wG = fw.geom_z ?? 0.028;
  for (let i = 0; i < nW; i++) X[i] = w600k[i] * wW;
  for (let i = 0; i < nC; i++) X[nW + i] = clipB32[i] * wC;
  for (let i = 0; i < nD; i++) X[nW + nC + i] = dino256[i] * wD;
  const gMean = ffaEncoder.geom_mean;
  const gStd = ffaEncoder.geom_std;
  for (let i = 0; i < nG; i++) {
    X[nW + nC + nD + i] = clamp((geomVec[i] - gMean[i]) / Math.max(1e-4, gStd[i]), -3.5, 3.5) * wG;
  }

  // Unit-normalized X_raw_u (preserves demographic/visual cues solely for empirical observer preference heads)
  let xRawNormSq = 0;
  for (let c = 0; c < D; c++) xRawNormSq += X[c] * X[c];
  const xRawInv = 1.0 / Math.max(1e-8, Math.sqrt(xRawNormSq));
  const xRawU = new Float64Array(D);
  for (let c = 0; c < D; c++) xRawU[c] = X[c] * xRawInv;

  // 3. Project out 19-D unified invariance basis Q_inv and record bFeat for post-kernel fairness debiasing
  const Q = ffaEncoder.q_inv; // [19, 1302]
  const nQ = Q.rows;
  const bFeat = new Float64Array(nQ);
  for (let r = 0; r < nQ; r++) {
    let dot = 0;
    const off = r * Q.cols;
    for (let c = 0; c < D; c++) dot += X[c] * Q.data[off + c];
    bFeat[r] = dot;
  }
  const xInvRaw = new Float64Array(D);
  for (let c = 0; c < D; c++) {
    let sub = 0;
    for (let r = 0; r < nQ; r++) sub += bFeat[r] * Q.data[r * Q.cols + c];
    xInvRaw[c] = X[c] - sub;
  }

  // 4. Unit-sphere normalize Tri-1302 (xInv), ViT-768 (vInv, cols 512..1280), and Pure-FFA-512 (wInv, cols 0..512)
  const K = ffaEncoder.kernel;
  const vitStart = K.dVitStart || 512;
  const vitEnd = K.dVitEnd || 1280;
  const pureEnd = K.dW600k || 512;

  let normSqPure = 0;
  for (let c = 0; c < pureEnd; c++) normSqPure += xInvRaw[c] * xInvRaw[c];
  let normSqVit = 0;
  for (let c = vitStart; c < vitEnd; c++) normSqVit += xInvRaw[c] * xInvRaw[c];
  let normSqTri = 0;
  for (let c = 0; c < D; c++) normSqTri += xInvRaw[c] * xInvRaw[c];

  const invNormTri = 1.0 / Math.max(1e-8, Math.sqrt(normSqTri));
  const invNormVit = 1.0 / Math.max(1e-8, Math.sqrt(normSqVit));
  const invNormPure = 1.0 / Math.max(1e-8, Math.sqrt(normSqPure));

  const xInv = new Float32Array(D);
  const vInv = new Float32Array(vitEnd - vitStart);
  const wInv = new Float32Array(pureEnd);
  for (let c = 0; c < D; c++) xInv[c] = xInvRaw[c] * invNormTri;
  for (let c = 0; c < pureEnd; c++) wInv[c] = xInvRaw[c] * invNormPure;
  for (let c = vitStart; c < vitEnd; c++) vInv[c - vitStart] = xInvRaw[c] * invNormVit;

  // 5. Single-pass PFK3 Shared-Bank Full-Rank Spherical RBF evaluation (~8ms in V8 JIT!)
  const S = K.S;
  const Sq = K.S_q;
  const rowScales = K.row_scales;
  const sNormTri = K.s_norm_tri;
  const sNormVit = K.s_norm_vit;
  const sNormPure = K.s_norm_pure;
  const alphaTri = K.alpha_tri;
  const alphaVit = K.alpha_vit;
  const alphaPure = K.alpha_pure;
  const gTri = ffaEncoder.gamma_tri;
  const gVit = ffaEncoder.gamma_vit;
  const gPure = ffaEncoder.gamma_pure;
  const inv127 = 1.0 / 127.0;

  let rawTri = 0;
  let rawVit = 0;
  let rawPure = 0;
  for (let s = 0; s < S; s++) {
    const off = s * D;
    let dotP = 0;
    let dotV = 0;
    let dotT = 0;
    for (let c = 0; c < pureEnd; c++) {
      const sv = Sq[off + c];
      dotP += wInv[c] * sv;
      dotT += xInv[c] * sv;
    }
    for (let c = vitStart; c < vitEnd; c++) {
      const sv = Sq[off + c];
      dotV += vInv[c - vitStart] * sv;
      dotT += xInv[c] * sv;
    }
    for (let c = vitEnd; c < D; c++) {
      dotT += xInv[c] * Sq[off + c];
    }
    const sc = rowScales[s] * inv127;
    const d2Tri = Math.max(0.0, 2.0 - 2.0 * ((dotT * sc) / sNormTri[s]));
    const d2Vit = Math.max(0.0, 2.0 - 2.0 * ((dotV * sc) / sNormVit[s]));
    const d2Pure = Math.max(0.0, 2.0 - 2.0 * ((dotP * sc) / sNormPure[s]));
    rawTri += Math.exp(-gTri * d2Tri) * alphaTri[s];
    rawVit += Math.exp(-gVit * d2Vit) * alphaVit[s];
    rawPure += Math.exp(-gPure * d2Pure) * alphaPure[s];
  }

  const zTri = (rawTri - ffaEncoder.norm_tri.mean) / Math.max(1e-4, ffaEncoder.norm_tri.std);
  const zVit = (rawVit - ffaEncoder.norm_vit.mean) / Math.max(1e-4, ffaEncoder.norm_vit.std);
  const zPure = (rawPure - ffaEncoder.norm_pure.mean) / Math.max(1e-4, ffaEncoder.norm_pure.std);

  // 6. Fisher-Untangled Invariant Linear Head + 19-D Post-Kernel Debiasing
  let zLin = ffaEncoder.b_lin;
  const wLin = ffaEncoder.w_lin;
  for (let c = 0; c < D; c++) zLin += xInv[c] * wLin[c];

  let debias = 0;
  const wDeb = ffaEncoder.post_debias_w;
  for (let r = 0; r < nQ; r++) debias += bFeat[r] * wDeb[r];

  const betas = ffaEncoder.ensemble_betas || { tri: 0.42, vit: 0.28, pure: 0.18, lin: 0.12 };
  const blend = betas.tri * zTri + betas.vit * zVit + betas.pure * zPure + betas.lin * zLin - debias;
  const zRaw = (blend - ffaEncoder.ens_norm.mean) / Math.max(1e-4, ffaEncoder.ens_norm.std);
  const zFfa = Math.tanh(zRaw / 2.8) * 2.8;
  const cal = ffaEncoder.calibration || { center_100: 58.0, scale_100: 15.5 };
  const ffaCore100 = clamp(cal.center_100 + cal.scale_100 * zFfa, 18.0, 96.0);

  // 7. Continuous Observer Face-Space Coordinates + Empirical MEBeauty Observer Preference Shifts
  const obsCoords = computeObserverFaceSpaceCoords(w600k, clipB32, dino256, xRawU, corticalModel.observer_face_space);

  return {
    z_ffa: round4(zFfa),
    ffa_core_100: round1(ffaCore100),
    lin_z: round4(zLin),
    rbf_tri_z: round4(zTri),
    rbf_vit_z: round4(zVit),
    rbf_pure_z: round4(zPure),
    diet_affinities: obsCoords.diet_affinities,
    fem_score: obsCoords.fem_score,
    obs_pref_shifts: obsCoords.obs_pref_shifts,
  };
}

function computeBiometricsFromModels(work, naturalWidth, naturalHeight, flRes, segMask, segW, segH) {
  const faces = flRes.faceLandmarks || [];
  if (faces.length === 0) {
    throw new Error(
      'No clear human face detected. Upload an unobstructed front or 3/4 portrait with visible eyes and face.'
    );
  }

  // Pick the primary (largest + most centered) face if multiple are present
  let primaryIdx = 0;
  let bestScore = -1;
  for (let f = 0; f < faces.length; f++) {
    const lms = faces[f];
    let x0 = 1, x1 = 0, y0 = 1, y1 = 0;
    for (let i = 0; i < Math.min(468, lms.length); i++) {
      if (lms[i].x < x0) x0 = lms[i].x;
      if (lms[i].x > x1) x1 = lms[i].x;
      if (lms[i].y < y0) y0 = lms[i].y;
      if (lms[i].y > y1) y1 = lms[i].y;
    }
    const area = (x1 - x0) * (y1 - y0);
    const centerDist = Math.hypot((x0 + x1) * 0.5 - 0.5, (y0 + y1) * 0.5 - 0.42);
    const score = area * (1.2 - centerDist * 0.5);
    if (score > bestScore) {
      bestScore = score;
      primaryIdx = f;
    }
  }

  const lms = faces[primaryIdx];
  const bsList = flRes.faceBlendshapes?.[primaryIdx]?.categories || [];
  const bs = {};
  for (const c of bsList) bs[c.categoryName] = c.score;

  const matData = flRes.facialTransformationMatrixes?.[primaryIdx]?.data || null;
  const { R, yaw, pitch, roll } = extractRotationAndPose(matData);

  const { canvas, w, h, imgData } = work;
  const rgba = imgData.data;
  const nPix = w * h;

  // Exact 3D pose-rectified geometry & symmetry (y_up_RT — invariant to 3/4 head turns!)
  const { geomVec, sym3dErr } = extract3DGeomFeatures(lms, R, yaw, w, h);

  // Compute CIE L*, a*, b* arrays once + whole-image luminance histogram for skin-tone-invariant exposure
  const L = new Float32Array(nPix);
  const A = new Float32Array(nPix);
  const B = new Float32Array(nPix);
  const imgSampleL = [];
  for (let i = 0; i < nPix; i++) {
    const p = i * 4;
    const lab = srgbToLab(rgba[p], rgba[p + 1], rgba[p + 2]);
    L[i] = lab[0];
    A[i] = lab[1];
    B[i] = lab[2];
    if ((i & 3) === 0) imgSampleL.push(lab[0]);
  }
  imgSampleL.sort((a, b) => a - b);
  const imgP95L = imgSampleL[Math.floor(imgSampleL.length * 0.95)] ?? 75;
  const imgMedL = imgSampleL[Math.floor(imgSampleL.length * 0.50)] ?? 50;

  // Resample selfie segmentation confidence mask onto canvas grid
  const personConf = new Float32Array(nPix);
  if (segMask && segW > 0 && segH > 0) {
    for (let y = 0; y < h; y++) {
      const sy = Math.min(segH - 1, Math.floor((y / h) * segH));
      const rowOff = sy * segW;
      const dstOff = y * w;
      for (let x = 0; x < w; x++) {
        const sx = Math.min(segW - 1, Math.floor((x / w) * segW));
        personConf[dstOff + x] = segMask[rowOff + sx];
      }
    }
  } else {
    personConf.fill(0.5);
  }

  // Face bounding box & landmark geometry
  let minX = 1, maxX = 0, minY = 1, maxY = 0;
  for (let i = 0; i < Math.min(468, lms.length); i++) {
    if (lms[i].x < minX) minX = lms[i].x;
    if (lms[i].x > maxX) maxX = lms[i].x;
    if (lms[i].y < minY) minY = lms[i].y;
    if (lms[i].y > maxY) maxY = lms[i].y;
  }
  const faceW = maxX - minX;
  const faceH = maxY - minY;
  const facePxW = faceW * naturalWidth;
  const faceCx = (minX + maxX) * 0.5;
  const faceAreaRatio = faceW * faceH;
  const faceClipped = minX < 0.012 || maxX > 0.988 || minY < 0.01 || maxY > 0.99;

  const pt = (idx) => ({ x: lms[idx].x * w, y: lms[idx].y * h, z: lms[idx].z * w });
  const lOut = pt(33), lIn = pt(133), rIn = pt(362), rOut = pt(263);
  const lTop = pt(159), lBot = pt(145), rTop = pt(386), rBot = pt(374);
  const lEyeCx = (lOut.x + lIn.x) * 0.5;
  const lEyeCy = (lTop.y + lBot.y) * 0.5;
  const rEyeCx = (rIn.x + rOut.x) * 0.5;
  const rEyeCy = (rTop.y + rBot.y) * 0.5;
  const eyeLineY = ((lEyeCy + rEyeCy) * 0.5) / h;
  const iod = Math.max(12, Math.hypot(rEyeCx - lEyeCx, rEyeCy - lEyeCy));

  // Eye Aspect Ratio (EAR) & openness
  const lEyeW = Math.max(4, Math.hypot(lIn.x - lOut.x, lIn.y - lOut.y));
  const rEyeW = Math.max(4, Math.hypot(rOut.x - rIn.x, rOut.y - rIn.y));
  const lEar = Math.hypot(lTop.x - lBot.x, lTop.y - lBot.y) / lEyeW;
  const rEar = Math.hypot(rTop.x - rBot.x, rTop.y - rBot.y) / rEyeW;
  const meanEar = 0.5 * (lEar + rEar);
  const avgBlink = 0.5 * ((bs.eyeBlinkLeft || 0) + (bs.eyeBlinkRight || 0));
  const eyeOpenness = clamp((meanEar / 0.27) * (1 - avgBlink * 0.6), 0.2, 1.0);

  // TRUE 3D-Pose-Compensated ARKit + Iris Gaze Directness (fixes 3/4 direct-gaze false positives!)
  const bsGazeRight =
    0.5 *
    (((bs.eyeLookInLeft || 0) - (bs.eyeLookOutLeft || 0)) +
      ((bs.eyeLookOutRight || 0) - (bs.eyeLookInRight || 0)));
  const bsLookDown = 0.5 * ((bs.eyeLookDownLeft || 0) + (bs.eyeLookDownRight || 0));
  const bsLookUp = 0.5 * ((bs.eyeLookUpLeft || 0) + (bs.eyeLookUpRight || 0));

  let irisVertDeg = 0;
  if (lms.length >= 478) {
    const lIris = pt(468);
    const rIris = pt(473);
    const lRatioY = (lIris.y - lTop.y) / Math.max(2, lBot.y - lTop.y);
    const rRatioY = (rIris.y - rTop.y) / Math.max(2, rBot.y - rTop.y);
    irisVertDeg = 0.5 * ((lRatioY - 0.5) + (rRatioY - 0.5)) * 28;
  }

  // Compensate head yaw by horizontal eyeball rotation (e.g., yaw=-23° + bsGazeRight=+0.89 -> ~0° direct!)
  const effectiveGazeHorizDeg = Math.abs(yaw + bsGazeRight * 26.0);
  // Dampen bsLookDown baseline below 0.28 so glasses rims / hooded lids never falsely read as looking down
  const effLookVert = (Math.max(0, bsLookDown - 0.28) - Math.max(0, bsLookUp - 0.14)) * 18.0;
  const effectiveGazeVertDeg = Math.abs(pitch * 0.45 + irisVertDeg * 0.45 + effLookVert);
  const totalGazeDevDeg = Math.hypot(effectiveGazeHorizDeg, effectiveGazeVertDeg * 0.78);
  const gazeDirectness = clamp(1.0 - Math.max(0, totalGazeDevDeg - 6.0) / 32.0, 0.18, 0.98);

  const noseTip = pt(1);
  const leftCheekEdge = pt(234);
  const rightCheekEdge = pt(454);
  const cheekSpan = Math.max(20, Math.abs(rightCheekEdge.x - leftCheekEdge.x));
  const faceTurnX = (noseTip.x - 0.5 * (leftCheekEdge.x + rightCheekEdge.x)) / cheekSpan;

  // Exact anatomical polygon masks
  const faceOvalMask = rasterizePolygonMask(w, h, lms, FACE_OVAL_IDX);
  const lEyeMask = rasterizePolygonMask(w, h, lms, LEFT_EYE_POLY);
  const rEyeMask = rasterizePolygonMask(w, h, lms, RIGHT_EYE_POLY);
  const lipsMask = rasterizePolygonMask(w, h, lms, LIPS_OUTER_POLY);
  const foreheadMask = rasterizePolygonMask(w, h, lms, FOREHEAD_POLY);
  const lCheekMask = rasterizePolygonMask(w, h, lms, LEFT_CHEEK_POLY);
  const rCheekMask = rasterizePolygonMask(w, h, lms, RIGHT_CHEEK_POLY);
  const lUnderMask = rasterizePolygonMask(w, h, lms, LEFT_UNDER_EYE_POLY);
  const rUnderMask = rasterizePolygonMask(w, h, lms, RIGHT_UNDER_EYE_POLY);

  // Collect CIE L*a*b* stats per anatomical zone
  const faceSkinL = [];
  const topBgL = [];
  let skinLSum = 0, skinASum = 0, skinBSum = 0, skinN = 0, specularClipN = 0;
  let fhdL = 0, fhdN = 0;
  let lcL = 0, lcN = 0, rcL = 0, rcN = 0;
  let uEyeL = 0, uEyeN = 0;
  let lipL = 0, lipN = 0;
  let skinGradSum = 0, skinGradN = 0;
  let lipLapSum = 0, lipLapSq = 0, lipLapN = 0;

  let bgEdgeHits = 0, bgN = 0, bgGradSum = 0, bgTopHotspots = 0, bgTopN = 0;
  let bgLSum = 0;
  let wardLSum = 0, wardN = 0;
  let personMinY = h;
  const chinY = lms[152].y * h;

  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const idx = row + x;
      const lVal = L[idx];
      const gx = Math.abs(L[idx + 1] - L[idx - 1]);
      const gy = Math.abs(L[idx + w] - L[idx - w]);
      const grad = gx + gy;

      if (personConf[idx] > 0.55 && y < personMinY) personMinY = y;

      if (faceOvalMask[idx]) {
        const isFeature = lEyeMask[idx] || rEyeMask[idx] || lipsMask[idx];
        if (!isFeature) {
          skinLSum += lVal;
          skinASum += A[idx];
          skinBSum += B[idx];
          skinN++;
          faceSkinL.push(lVal);
          if (lVal > 93.5) specularClipN++;
        }
        if (foreheadMask[idx]) { fhdL += lVal; fhdN++; }
        if (lCheekMask[idx]) {
          lcL += lVal; lcN++;
          skinGradSum += grad; skinGradN++;
        }
        if (rCheekMask[idx]) {
          rcL += lVal; rcN++;
          skinGradSum += grad; skinGradN++;
        }
        if ((lUnderMask[idx] || rUnderMask[idx]) && !lEyeMask[idx] && !rEyeMask[idx]) {
          uEyeL += lVal; uEyeN++;
        }
        if (lipsMask[idx]) {
          lipL += lVal; lipN++;
          const lap = Math.abs(4 * lVal - L[idx - 1] - L[idx + 1] - L[idx - w] - L[idx + w]);
          lipLapSum += lap;
          lipLapSq += lap * lap;
          lipLapN++;
        }
      } else if (personConf[idx] < 0.25) {
        bgN++;
        bgLSum += lVal;
        bgGradSum += grad;
        if (grad > 7.5) bgEdgeHits++;
        if (y < h * 0.28) {
          bgTopN++;
          if ((idx & 3) === 0) topBgL.push(lVal);
          if (lVal > 90.0) bgTopHotspots++;
        }
      } else if (personConf[idx] > 0.65 && y > chinY + 4) {
        wardLSum += lVal;
        wardN++;
      }
    }
  }

  topBgL.sort((a, b) => a - b);
  const topBgMedL = topBgL[Math.floor(topBgL.length * 0.50)] ?? 60;
  const rawTopHotspotRatio = bgTopN > 0 ? bgTopHotspots / bgTopN : 0;
  const ceilingFixtureGlare =
    topBgMedL < 53.5 && rawTopHotspotRatio > 0.02 && rawTopHotspotRatio < 0.22
      ? clamp((rawTopHotspotRatio - 0.015) * 4.5, 0, 0.35)
      : 0;

  const avgSkinL = skinLSum / Math.max(1, skinN);
  const avgSkinA = skinASum / Math.max(1, skinN);
  const avgSkinB = skinBSum / Math.max(1, skinN);
  const lCheekAvg = lcL / Math.max(1, lcN);
  const rCheekAvg = rcL / Math.max(1, rcN);
  const cheekAvg = Math.max(14, 0.5 * (lCheekAvg + rCheekAvg));
  const fhdAvg = Math.max(16, fhdL / Math.max(1, fhdN));
  const uEyeAvg = uEyeN > 0 ? uEyeL / uEyeN : cheekAvg;

  // 1. Lighting metrics (skin-tone-invariant CIE L*a*b* with V4 chromatic adaptation)
  const lrDiff = Math.abs(lCheekAvg - rCheekAvg) / Math.max(18, cheekAvg);
  const lightingSymmetry = clamp(1.0 - Math.max(0, lrDiff - 0.39) / 0.42, 0.20, 1.0);

  const fhdToOrbitDrop = (fhdAvg - uEyeAvg) / Math.max(18, fhdAvg);
  const cheekToOrbitDrop = (cheekAvg - uEyeAvg) / Math.max(18, cheekAvg);
  const overheadShadow = clamp(
    Math.max(0, fhdToOrbitDrop - 0.075) * 2.45 +
      Math.max(0, cheekToOrbitDrop - 0.07) * 1.95 +
      ceilingFixtureGlare * 1.15,
    0,
    1.0
  );

  const faceBrightness = avgSkinL / 100;
  const specularRatio = specularClipN / Math.max(1, skinN);
  const sceneUnderexposurePenalty = Math.max(0, 64 - imgP95L) * 1.9 + Math.max(0, 26 - imgMedL) * 1.4;
  const overexposurePenalty = Math.max(0, avgSkinL - 81) * 4.2 + Math.max(0, specularRatio - 0.016) * 360;
  const exposureBalance = clamp(
    100 - sceneUnderexposurePenalty - Math.max(0, 20 - avgSkinL) * 2.5 - overexposurePenalty,
    14,
    100
  );

  faceSkinL.sort((a, b) => a - b);
  const p10 = faceSkinL[Math.floor(faceSkinL.length * 0.10)] ?? 25;
  const p90 = faceSkinL[Math.floor(faceSkinL.length * 0.90)] ?? 70;
  const skinSpread = p90 - p10;
  const dynamicRangeScore = clamp(
    94 -
      Math.max(0, 16 - skinSpread) * 2.6 -
      Math.max(0, skinSpread - 42) * 1.5,
    24,
    95
  );

  // V4 chromatic-adapted color balance (catches sickly green fluorescent casts without tanking cool indoor daylight!)
  const greenCastPenalty = Math.max(0, 5.2 - avgSkinA) * 5.2;
  const coldBlueCastPenalty = Math.max(0, 4.0 - avgSkinB) * 3.0;
  const magentaPenalty = Math.max(0, avgSkinA - 27) * 3.2;
  const warmthScore = clamp(94 - greenCastPenalty - coldBlueCastPenalty - magentaPenalty, 36, 95);

  // 2. Glasses-Aware Ocular & Facial Micro-Contrast Sharpness + Corneal Catchlights
  const measureEyeBox = (outPt, inPt, topPt, botPt, irisCenter) => {
    const padX = Math.max(4, Math.abs(inPt.x - outPt.x) * 0.15);
    const padY = Math.max(4, Math.abs(botPt.y - topPt.y) * 0.65);
    const x0 = Math.max(2, Math.floor(Math.min(outPt.x, inPt.x) - padX));
    const x1 = Math.min(w - 3, Math.ceil(Math.max(outPt.x, inPt.x) + padX));
    const y0 = Math.max(2, Math.floor(Math.min(topPt.y, botPt.y) - padY));
    const y1 = Math.min(h - 3, Math.ceil(Math.max(topPt.y, botPt.y) + padY));

    let lapSum = 0, lapSqSum = 0, lapN = 0;
    let darkSum = 0, darkN = 0;
    for (let y = y0; y <= y1; y++) {
      const row = y * w;
      for (let x = x0; x <= x1; x++) {
        const idx = row + x;
        const lap = Math.abs(4 * L[idx] - L[idx - 1] - L[idx + 1] - L[idx - w] - L[idx + w]);
        lapSum += lap;
        lapSqSum += lap * lap;
        lapN++;
        if (L[idx] < avgSkinL * 0.72) {
          darkSum += avgSkinL - L[idx];
          darkN++;
        }
      }
    }
    const lapMean = lapSum / Math.max(1, lapN);
    const lapVar = Math.max(0, lapSqSum / Math.max(1, lapN) - lapMean * lapMean);

    const irisVals = [];
    if (irisCenter) {
      const rad = Math.max(2.5, Math.abs(inPt.x - outPt.x) * 0.24);
      const ix0 = Math.max(1, Math.floor(irisCenter.x - rad));
      const ix1 = Math.min(w - 2, Math.ceil(irisCenter.x + rad));
      const iy0 = Math.max(1, Math.floor(irisCenter.y - rad));
      const iy1 = Math.min(h - 2, Math.ceil(irisCenter.y + rad));
      for (let y = iy0; y <= iy1; y++) {
        for (let x = ix0; x <= ix1; x++) {
          if (Math.hypot(x - irisCenter.x, y - irisCenter.y) <= rad) {
            irisVals.push(L[y * w + x]);
          }
        }
      }
    }
    irisVals.sort((a, b) => a - b);
    const irisMed = irisVals[Math.floor(irisVals.length * 0.5)] ?? 20;
    const irisMax = irisVals[irisVals.length - 1] ?? irisMed;
    const catchlightDelta = Math.max(0, irisMax - irisMed);

    return {
      lapVar,
      catchlightDelta,
      darkDepth: darkN > 0 ? darkSum / darkN : 0,
    };
  };

  const lEyeStats = measureEyeBox(lOut, lIn, lTop, lBot, lms.length >= 478 ? pt(468) : null);
  const rEyeStats = measureEyeBox(rIn, rOut, rTop, rBot, lms.length >= 478 ? pt(473) : null);
  const eyeLapVar = 0.5 * (lEyeStats.lapVar + rEyeStats.lapVar);
  const lipLapMean = lipLapSum / Math.max(1, lipLapN);
  const lipLapVar = Math.max(0, lipLapSq / Math.max(1, lipLapN) - lipLapMean * lipLapMean);
  // Multi-region sharpness blends eye box + lip boundary so eyeglass reflections don't mimic severe lens blur
  const effSharpLapVar = Math.max(eyeLapVar, lipLapVar * 0.85);
  const catchlightDelta = 0.5 * (lEyeStats.catchlightDelta + rEyeStats.catchlightDelta);

  const minDim = Math.min(naturalWidth, naturalHeight);
  const resPenalty = Math.max(0, (300 - minDim) / 300) * 22 + Math.max(0, (90 - facePxW) / 90) * 18;
  const sharpnessScore = clamp(
    22 + (1 - Math.exp(-effSharpLapVar / 52)) * 74 - resPenalty,
    18,
    96
  );
  const catchlightScore = clamp(32 + catchlightDelta * 1.38, 24, 95);
  const ocularClarityRaw = 0.58 * sharpnessScore + 0.27 * catchlightScore + 0.15 * (eyeOpenness * 100);
  const ocularClarityScore = clamp(
    Math.min(ocularClarityRaw, sharpnessScore * 0.82 + 28),
    22,
    96
  );

  // 3. Background Separation, Bokeh & Clutter (TRUE background pixels only)
  const bgEdgeDensity = bgN > 0 ? bgEdgeHits / bgN : 0.08;
  const bgMeanGrad = bgN > 0 ? bgGradSum / bgN : 3.0;
  const eyeSharpGrad = Math.sqrt(Math.max(1, effSharpLapVar));
  const bokehRatio = eyeSharpGrad / Math.max(0.6, bgMeanGrad);
  const sharpnessGate = clamp((sharpnessScore - 18) / 42, 0.35, 1.0);
  const bokehScore = clamp((26 + Math.min(68, bokehRatio * 14.0)) * sharpnessGate, 20, 96);
  const bgClutterScore = clamp(
    96 - Math.max(0, bgEdgeDensity - 0.025) * 340 - ceilingFixtureGlare * 95,
    16,
    96
  );
  const bgSeparationScore = clamp(0.60 * bgClutterScore + 0.40 * bokehScore, 18, 96);

  // 4. Skin-Tone-Invariant Anthropological & Neuroscience Cues (Porcheron 2013/2017; Matts & Fink 2007; Stephen/Perrett 2009/2011)
  const sampleLabPatch = (idxList, rad) => {
    let sumL = 0, sumA = 0, sumB = 0, cnt = 0;
    let patchHomSum = 0, patchHomN = 0;
    for (let k = 0; k < idxList.length; k++) {
      const lm = lms[idxList[k]];
      if (!lm) continue;
      const px = Math.round(lm.x * w);
      const py = Math.round(lm.y * h);
      const x0 = Math.max(0, px - rad);
      const x1 = Math.min(w - 1, px + rad);
      const y0 = Math.max(0, py - rad);
      const y1 = Math.min(h - 1, py + rad);
      let pL = 0, pA = 0, pB = 0, pSqL = 0, pSqA = 0, pSqB = 0, pCnt = 0;
      for (let yy = y0; yy <= y1; yy++) {
        const row = yy * w;
        for (let xx = x0; xx <= x1; xx++) {
          const id = row + xx;
          const lv = L[id], av = A[id], bv = B[id];
          pL += lv; pA += av; pB += bv;
          pSqL += lv * lv; pSqA += av * av; pSqB += bv * bv;
          pCnt++;
        }
      }
      if (pCnt > 0) {
        sumL += pL; sumA += pA; sumB += pB; cnt += pCnt;
        const mL = pL / pCnt, mA = pA / pCnt, mB = pB / pCnt;
        const vL = Math.max(0, pSqL / pCnt - mL * mL);
        const vA = Math.max(0, pSqA / pCnt - mA * mA);
        const vB = Math.max(0, pSqB / pCnt - mB * mB);
        patchHomSum += Math.sqrt(vL + 0.6 * vA + 0.6 * vB);
        patchHomN++;
      }
    }
    if (cnt === 0) return { l: 55, a: 10, b: 14, hom: 4.0 };
    return {
      l: sumL / cnt,
      a: sumA / cnt,
      b: sumB / cnt,
      hom: patchHomN > 0 ? patchHomSum / patchHomN : 4.0,
    };
  };

  const rSkinPatch = Math.max(3, Math.round(iod * 0.10));
  const rFeatPatch = Math.max(2, Math.round(iod * 0.06));
  const pCheek = sampleLabPatch([117, 118, 346, 347, 50, 280], rSkinPatch);
  const pFhd = sampleLabPatch([10, 151, 67, 297], rSkinPatch);
  const pEye = sampleLabPatch([159, 145, 386, 374, 33, 263], rFeatPatch);
  const pBrow = sampleLabPatch([70, 105, 107, 300, 334, 336], rFeatPatch);
  const pLip = sampleLabPatch([13, 14, 0, 17, 78, 308], rFeatPatch);

  const refSkinL = 0.65 * pCheek.l + 0.35 * pFhd.l;
  const refSkinA = 0.65 * pCheek.a + 0.35 * pFhd.a;
  const refSkinB = 0.65 * pCheek.b + 0.35 * pFhd.b;
  const fitzpatrickItaDeg = (Math.atan2(refSkinL - 50.0, Math.max(1.0, Math.abs(refSkinB))) * 180) / Math.PI;
  const denomSkinL = Math.max(18.0, refSkinL + 15.0);
  const eyeLumContrast = (refSkinL - pEye.l) / denomSkinL;
  const lipRedContrast = (pLip.a - refSkinA) / 25.0;
  const browLumContrast = (refSkinL - pBrow.l) / denomSkinL;
  const skinLabHomogeneity = clamp(1.0 - (0.65 * pCheek.hom + 0.35 * pFhd.hom) / 14.0, 0.0, 1.0);
  const cheekOxygenationDelta = (pCheek.a - pFhd.a) / 10.0;
  const carotenoidVitalityZ = (pCheek.b - Math.max(6.0, 18.0 - 0.12 * fitzpatrickItaDeg)) / 12.0;

  // Feature-to-Skin Contrast & Wardrobe / Neckline Definition (skin-tone invariant)
  const eyeDarkDepth = 0.5 * (lEyeStats.darkDepth + rEyeStats.darkDepth);
  const lipAvgL = lipN > 0 ? lipL / lipN : avgSkinL;
  const featContrastRatio = clamp(
    (eyeDarkDepth * 0.72 + Math.abs(avgSkinL - lipAvgL) * 0.28) / Math.max(20, avgSkinL),
    0.08,
    0.80
  );
  const facialContrastScore = clamp(
    32 +
      featContrastRatio * 108 +
      clamp(eyeLumContrast, 0, 0.60) * 32 +
      clamp(lipRedContrast, -0.05, 0.70) * 24 +
      clamp(browLumContrast, 0, 0.50) * 14,
    26,
    95
  );
  const wardAvgL = wardN > 0 ? wardLSum / wardN : avgSkinL;
  const bgAvgL = bgN > 0 ? bgLSum / bgN : 50;
  const subjectBgContrast = Math.abs(avgSkinL - bgAvgL);
  const wardrobeContrast = wardN > 40 ? Math.abs(avgSkinL - wardAvgL) : 16;
  const presentationContrastScore = clamp(
    0.52 * facialContrastScore +
      0.26 * clamp(44 + subjectBgContrast * 1.4, 30, 94) +
      0.22 * clamp(40 + wardrobeContrast * 1.6, 30, 94),
    24,
    95
  );

  // 5. Pose-Invariant 3D Structural Symmetry & Racially Unbiased Perspective Optics (Ward et al., 2018)
  const facialSymmetryScore = clamp(96 - Math.max(0, sym3dErr - 0.042) * 260, 40, 96);

  // Racially unbiased wide-angle selfie distortion (strictly camera proximity + depth foreshortening — NO nasal-width bias!)
  const cheekZ = 0.5 * (leftCheekEdge.z + rightCheekEdge.z);
  const noseProtrusion = (cheekZ - noseTip.z) / iod;
  const selfieDistortionIndex = clamp(
    Math.max(0, faceH - 0.48) * 1.15 + Math.max(0, noseProtrusion - 0.80) * 0.45,
    0,
    1.0
  );

  const pitchRatio = geomVec[10]; // 3D pose-rectified mid_third / lower_third!
  const proportionPerspectiveScore = clamp(
    94 -
      Math.abs(pitchRatio - 0.96) * 32 -
      selfieDistortionIndex * 36 -
      Math.max(0, Math.abs(pitch) - 9.0) * 1.3,
    38,
    95
  );

  // Skin homogeneity & ITA°-normalized chromatic vitality (Matts & Fink 2007; Stephen et al. 2009/2011)
  const cheekTextureGrad = skinGradSum / Math.max(1, skinGradN);
  const underEyeDarkContrast = Math.max(0, cheekAvg - uEyeAvg - 3.5);
  const macroSkinEvenness = clamp(
    93 -
      Math.max(0, cheekTextureGrad - 4.4) * 3.4 -
      underEyeDarkContrast * 2.0 -
      Math.max(0, specularRatio - 0.018) * 260,
    28,
    95
  );
  const labHomScore = clamp(32 + skinLabHomogeneity * 63, 28, 95);
  const skinEvenness = clamp(0.72 * macroSkinEvenness + 0.28 * labHomScore, 28, 95);
  const skinVitalityRaw = 0.42 * skinEvenness + 0.34 * exposureBalance + 0.24 * warmthScore;
  const skinVitalityScore = clamp(
    Math.min(skinVitalityRaw, exposureBalance * 0.65 + 32, warmthScore * 0.70 + 30),
    26,
    95
  );

  // 6. Real Expression & Affect Metrics (Ekman FACS-accurate + Duchenne ratio, zero arched-brow or glasses bias!)
  const smileL = bs.mouthSmileLeft || 0;
  const smileR = bs.mouthSmileRight || 0;
  const rawSmile = 0.5 * (smileL + smileR);
  const smileAsym = Math.abs(smileL - smileR);
  const eyeSquint = 0.5 * ((bs.eyeSquintLeft || 0) + (bs.eyeSquintRight || 0));
  const cheekSquint = 0.5 * ((bs.cheekSquintLeft || 0) + (bs.cheekSquintRight || 0));
  const duchenneRatio = rawSmile > 0.08 ? clamp((cheekSquint * 0.6 + eyeSquint * 0.4) / Math.max(0.15, rawSmile), 0, 1.5) : 0;
  const duchenneBonus = rawSmile > 0.12 ? Math.min(0.18, (eyeSquint * 0.35 + cheekSquint * 0.55) * rawSmile) : 0;
  const smileWarmth = clamp(rawSmile * 0.92 + duchenneBonus - smileAsym * 0.18, 0, 1.0);

  const frown = 0.5 * ((bs.mouthFrownLeft || 0) + (bs.mouthFrownRight || 0));
  const lipPress = 0.5 * ((bs.mouthPressLeft || 0) + (bs.mouthPressRight || 0));
  const browDown = 0.5 * ((bs.browDownLeft || 0) + (bs.browDownRight || 0));
  const browInnerUp = bs.browInnerUp || 0;
  const noseSneer = 0.5 * ((bs.noseSneerLeft || 0) + (bs.noseSneerRight || 0));

  // Only count antagonistic tension (AU4 brow furrow, AU1+AU4 distress knit, AU15 frown, AU23 lip press, AU9 sneer).
  // Never penalize naturally high-arched inner brows (solo AU1) or glasses-induced eyeLookDown!
  const effectiveBrowFurrow =
    rawSmile > 0.14 && frown < 0.03
      ? Math.max(0, browDown - 0.26) * 0.60
      : Math.max(0, browDown - 0.14) * 0.95;
  const distressKnit = browDown > 0.08 || frown > 0.04 ? Math.max(0, browInnerUp - 0.25) * 0.65 : 0;
  const effectiveLipTension =
    rawSmile > 0.14
      ? Math.max(0, lipPress - 0.24) * 0.45
      : Math.max(0, lipPress - 0.14) * 0.90;
  const facialTensionIndex = clamp(
    effectiveBrowFurrow +
      distressKnit +
      Math.max(0, frown - 0.03) * 1.7 +
      effectiveLipTension +
      Math.max(0, noseSneer - 0.05) * 0.85 +
      Math.max(0, avgBlink - 0.24) * 0.70,
    0,
    1.0
  );
  const browRelaxation = clamp(1.0 - facialTensionIndex, 0.22, 0.98);

  // 7. Smooth, Continuous Presentation Subscores (0 – 96)
  const lightingLinear =
    0.34 * ((1 - overheadShadow) * 100) +
    0.14 * (lightingSymmetry * 100) +
    0.26 * exposureBalance +
    0.12 * dynamicRangeScore +
    0.14 * warmthScore -
    ceilingFixtureGlare * 72;
  const lightingScore = clamp(
    Math.min(
      lightingLinear,
      exposureBalance < 84 ? exposureBalance * 0.80 + 20 : 95,
      warmthScore < 68 ? warmthScore * 0.85 + 22 : 95
    ),
    18,
    95
  );

  // Framing: editorial 3/4 turns (up to 16° yaw) with direct eye contact are NOT penalized!
  const absYaw = Math.abs(yaw);
  const absPitch = Math.abs(pitch);
  const absRoll = Math.abs(roll);
  const headroom = personMinY / h;
  const yawAllowance = gazeDirectness >= 0.82 ? 16.5 : 11.0;
  const posePenalty =
    Math.max(0, absYaw - yawAllowance) * 1.45 +
    Math.max(0, absPitch - 10.0) * 1.85 +
    Math.max(0, absRoll - 4.2) * 3.2;
  const compositionPenalty =
    Math.max(0, Math.abs(faceCx - 0.5) - 0.10) * 85 +
    Math.max(0, Math.abs(eyeLineY - 0.39) - 0.11) * 85 +
    Math.max(0, 0.16 - faceH) * 140 +
    Math.max(0, faceH - 0.54) * 95 +
    Math.max(0, headroom - 0.24) * 75 +
    Math.max(0, 0.02 - headroom) * 160 +
    (faceClipped ? 14 : 0) +
    (faces.length > 1 ? 6 : 0) +
    selfieDistortionIndex * 24;
  const poseFramingCore = clamp(96 - posePenalty - compositionPenalty, 22, 96);
  const framingScore = clamp(
    Math.min(
      0.62 * poseFramingCore + 0.38 * bgSeparationScore,
      absRoll > 11 ? 96 - absRoll * 3.4 : 95
    ),
    20,
    95
  );

  // Smooth continuous expression curve (eliminates cliffs at rawSmile 0.04 & 0.15!)
  const smileComponent = clamp(48 + 47 * Math.tanh(smileWarmth * 2.1 + rawSmile * 1.15), 46, 95);
  const gazeComponent = gazeDirectness * 100;
  const expressionScore = clamp(
    0.42 * gazeComponent +
      0.28 * smileComponent +
      0.16 * (eyeOpenness * 100) +
      0.14 * (browRelaxation * 100) -
      (gazeDirectness < 0.70 ? (0.70 - gazeDirectness) * 58 : 0),
    18,
    95
  );

  const clarityLinear =
    0.46 * ocularClarityScore +
    0.32 * bgSeparationScore +
    0.22 * presentationContrastScore;
  const clarityContrastScore = clamp(
    Math.min(clarityLinear, sharpnessScore < 55 ? sharpnessScore * 0.85 + 24 : 95),
    18,
    95
  );

  const facialVitalityScore = clamp(
    0.28 * facialSymmetryScore +
      0.30 * skinVitalityScore +
      0.24 * ocularClarityScore +
      0.18 * proportionPerspectiveScore,
    24,
    95
  );

  // Real diagnostic warnings ONLY when genuine measurable defects exist
  const warnings = [];
  if (faces.length > 1) {
    warnings.push(`${faces.length} faces detected — auditing primary foreground subject; group crops reduce visual fluency.`);
  }
  if (faceClipped) {
    warnings.push('Face boundary is clipped at the frame edge — step back to preserve full head-and-shoulders framing.');
  }
  if (minDim < 280 || facePxW < 85) {
    warnings.push(`Low effective face resolution (${Math.round(facePxW)}px face width) — upload a sharper, higher-resolution portrait.`);
  }
  if (gazeDirectness < 0.68) {
    warnings.push(`Averted camera gaze (~${Math.round(totalGazeDevDeg)}° off-lens) strongly suppresses 100ms pSTS trust & rapport.`);
  }
  if (ceilingFixtureGlare > 0.06 || overheadShadow > 0.42) {
    warnings.push('Harsh overhead illumination / ceiling glare casts orbital shadows across the eyes.');
  }
  if (imgP95L < 54) {
    warnings.push('Portrait is severely underexposed — step toward natural window light or raise exposure.');
  }
  if (overexposurePenalty > 28) {
    warnings.push('Blown highlights / severe overexposure washes out facial modeling and skin texture.');
  }
  if (warmthScore < 58) {
    warnings.push('Unnatural green or strong artificial light cast detected — move to balanced natural daylight.');
  }
  if (effSharpLapVar < 20) {
    warnings.push('Noticeable defocus or motion softness detected across the facial features.');
  }
  if (absRoll > 8.5) {
    warnings.push(`Camera or head tilt of ${roll >= 0 ? '+' : ''}${round1(roll)}° breaks horizontal composure.`);
  }

  return {
    canvas,
    lms,
    geomVec,
    faceBBox: { minX, maxX, minY, maxY },
    faceCount: faces.length,
    warnings,
    subscores: {
      lighting: round1(lightingScore),
      framing: round1(framingScore),
      expression: round1(expressionScore),
      clarity_contrast: round1(clarityContrastScore),
      facial_vitality: round1(facialVitalityScore),
    },
    metrics: {
      lighting_symmetry: round2(lightingSymmetry),
      overhead_shadow_severity: round2(overheadShadow),
      bg_top_hotspot_ratio: round4(ceilingFixtureGlare),
      scene_highlight_l95: round1(imgP95L),
      face_brightness: round2(faceBrightness),
      exposure_balance: round1(exposureBalance),
      dynamic_range_score: round1(dynamicRangeScore),
      warmth_score: round1(warmthScore),
      face_height_ratio: round3(faceH),
      face_area_ratio: round3(faceAreaRatio),
      eye_line_y: round3(eyeLineY),
      headroom_ratio: round3(headroom),
      head_pitch_deg: round1(pitch),
      head_yaw_deg: round1(yaw),
      head_roll_deg: round1(roll),
      head_yaw_proxy: round2(Math.abs(faceTurnX)),
      pitch_ratio: round3(pitchRatio),
      smile_warmth: round2(smileWarmth),
      raw_smile: round3(rawSmile),
      duchenne_ratio: round2(duchenneRatio),
      eye_openness: round2(eyeOpenness),
      gaze_directness: round2(gazeDirectness),
      gaze_deviation_deg: round1(totalGazeDevDeg),
      brow_relaxation: round2(browRelaxation),
      facial_tension_index: round2(facialTensionIndex),
      facial_symmetry_score: round1(facialSymmetryScore),
      proportion_perspective_score: round1(proportionPerspectiveScore),
      selfie_distortion_index: round3(selfieDistortionIndex),
      skin_lab_homogeneity: round3(skinLabHomogeneity),
      skin_vitality_score: round1(skinVitalityScore),
      fitzpatrick_ita_deg: round1(fitzpatrickItaDeg),
      cheek_oxygenation_delta: round3(cheekOxygenationDelta),
      carotenoid_vitality_z: round3(carotenoidVitalityZ),
      eye_luminance_contrast: round3(eyeLumContrast),
      lip_redness_contrast: round3(lipRedContrast),
      brow_luminance_contrast: round3(browLumContrast),
      ocular_clarity_score: round1(ocularClarityScore),
      catchlight_score: round1(catchlightScore),
      facial_contrast_ratio: round3(featContrastRatio),
      facial_contrast_score: round1(facialContrastScore),
      eye_laplacian_var: round1(effSharpLapVar),
      sharpness_score: round1(sharpnessScore),
      bg_edge_density: round4(bgEdgeDensity),
      bg_bokeh_ratio: round2(bokehRatio),
      bg_separation_score: round1(bgSeparationScore),
    },
  };
}

function projectEmbeddingToTribeModes(embedding, corticalModel) {
  const nModes = (corticalModel.eigenmodes || []).length;
  const modeWeights = new Float32Array(nModes);
  if (!embedding || !corticalModel.visual_prototypes || nModes === 0) return Array.from(modeWeights);

  const names = Object.keys(corticalModel.visual_prototypes);
  if (names.length === 0) return Array.from(modeWeights);

  const sims = [];
  let maxSim = -Infinity;
  for (const name of names) {
    const proto = corticalModel.visual_prototypes[name];
    let dot = 0;
    const len = Math.min(embedding.length, proto.length);
    for (let i = 0; i < len; i++) dot += embedding[i] * proto[i];
    sims.push({ name, sim: dot });
    if (dot > maxSim) maxSim = dot;
  }

  const temp = 0.08;
  let wSum = 0;
  const weights = sims.map((s) => {
    const w = Math.exp((s.sim - maxSim) / temp);
    wSum += w;
    return { name: s.name, w };
  });

  for (const { name, w } of weights) {
    const p = w / Math.max(1e-8, wSum);
    const coords = corticalModel.sample_mode_coords?.[name] || [];
    for (let m = 0; m < nModes; m++) {
      modeWeights[m] += p * (coords[m] || 0);
    }
  }
  return Array.from(modeWeights, (x) => round4(x));
}

function buildCorticalMapAndWave(meshData, corticalModel, roiByKey, emotionMap, modeWeights, ffaLateralization = 0.0) {
  const nVerts = meshData.n_vertices || 20484;
  const halfVerts = Math.floor(nVerts / 2); // 0..10241 = Left Hemisphere, 10242..20483 = Right Hemisphere
  const sulc = meshData.sulcal_depth || [];
  const roiIndices = meshData.roi_indices || {};
  const emotionIndices = meshData.emotion_indices || {};

  const peak = new Float32Array(nVerts);
  const meanBold = corticalModel.mean_bold;

  for (let i = 0; i < nVerts; i++) {
    peak[i] = meanBold ? meanBold[i] : 0;
  }
  const modes = corticalModel.eigenmodes || [];
  for (let m = 0; m < modes.length; m++) {
    const mw = (modeWeights[m] || 0) * 0.85;
    if (Math.abs(mw) < 1e-6) continue;
    const u = modes[m];
    for (let i = 0; i < nVerts; i++) {
      peak[i] += mw * u[i];
    }
  }

  // Modulate each of the 6 Destrieux functional networks + anatomical LH/RH FFA lateralization (Goh et al., 2010)
  const latClamped = clamp(ffaLateralization || 0, -0.25, 0.25);
  for (const [key, rCard] of Object.entries(roiByKey)) {
    const idxs = roiIndices[key];
    if (!idxs || idxs.length === 0) continue;
    const zDelta = rCard.z_score * 0.068;
    const isFfa = key === 'face_cortex';
    for (let i = 0; i < idxs.length; i++) {
      const vi = idxs[i];
      if (vi < nVerts) {
        const sVal = vi < sulc.length ? sulc[vi] : 0.5;
        let hemiGain = 1.0;
        let hemiShift = 0.0;
        if (isFfa && Math.abs(latClamped) > 0.005) {
          const isRight = vi >= halfVerts;
          hemiGain = isRight ? 1.0 + latClamped * 1.4 : 1.0 - latClamped * 1.4;
          hemiShift = (isRight ? 1 : -1) * latClamped * 0.035;
        }
        peak[vi] += (zDelta * hemiGain + hemiShift) * (1.08 - sVal * 0.24);
      }
    }
  }

  for (const emo of emotionMap) {
    const idxs = emotionIndices[emo.key];
    if (!idxs || idxs.length === 0) continue;
    const sign = emo.is_caution ? -0.45 : 1.0;
    const amp = sign * ((emo.intensity_pct - 50) / 50) * 0.028;
    for (let i = 0; i < idxs.length; i++) {
      const vi = idxs[i];
      if (vi < nVerts) {
        const sVal = vi < sulc.length ? sulc[vi] : 0.5;
        peak[vi] += amp * (1.05 - sVal * 0.20);
      }
    }
  }

  // Dynamic top-8 activated Destrieux parcels
  const parcelIndices = meshData.parcel_indices || {};
  const parcelCatalog = meshData.parcel_catalog || {};
  const catalogByCode = {};
  for (const entry of Object.values(parcelCatalog)) {
    const code = entry?.code || entry?.parcel;
    if (code) catalogByCode[code] = entry;
  }

  const parcelScores = [];
  for (const [pCode, idxs] of Object.entries(parcelIndices)) {
    if (!idxs || idxs.length < 15) continue;
    let sum = 0;
    for (let i = 0; i < idxs.length; i++) sum += peak[idxs[i]];
    const meanVal = sum / idxs.length;
    const meta = catalogByCode[pCode] || {};
    parcelScores.push({
      parcel: pCode,
      name: meta.name || pCode.replace(/_/g, ' '),
      lobe: meta.lobe || 'Association Cortex',
      system: meta.system || 'Cortical Parcel',
      mean_bold: round4(meanVal),
    });
  }
  parcelScores.sort((a, b) => b.mean_bold - a.mean_bold);
  const topParcels = parcelScores.slice(0, 8);

  for (const [key, rCard] of Object.entries(roiByKey)) {
    const idxs = roiIndices[key];
    if (!idxs || idxs.length === 0) continue;
    let sum = 0;
    for (let i = 0; i < idxs.length; i++) sum += peak[idxs[i]];
    rCard.raw_bold = round4(sum / idxs.length);
  }

  // Physiological 12-TR double-gamma hemodynamic wave (t = 0..11s)
  const peakTimes = [4.2, 2.3, 3.4, 3.8, 4.5, 5.2, 5.7];
  const slotByRoi = {
    visual_fluency: 1,
    face_cortex: 2,
    salience_attention: 3,
    social_perception: 4,
    executive_poise: 5,
    aesthetic_valuation: 6,
  };

  const vertSlot = new Uint8Array(nVerts);
  for (const [roiKey, idxs] of Object.entries(roiIndices)) {
    const slot = slotByRoi[roiKey] || 0;
    if (slot === 0) continue;
    for (let i = 0; i < idxs.length; i++) {
      const vi = idxs[i];
      if (vi < nVerts) vertSlot[vi] = slot;
    }
  }

  const nFrames = 12;
  const envLut = new Float32Array(nFrames * peakTimes.length);
  for (let t = 0; t < nFrames; t++) {
    const onset = t === 0 ? 0.08 : 1.0;
    for (let s = 0; s < peakTimes.length; s++) {
      const ct = peakTimes[s];
      const rise = Math.exp(-Math.pow((t - ct) / 2.15, 2));
      const undershoot = -0.24 * Math.exp(-Math.pow((t - (ct + 5.2)) / 1.85, 2));
      envLut[t * peakTimes.length + s] = onset * (0.08 + 0.96 * rise + undershoot);
    }
  }

  const frameBuf = new Float32Array(nFrames * nVerts);
  const timeline = { times_s: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] };
  for (const roiKey of Object.keys(roiByKey)) timeline[roiKey] = [];

  for (let t = 0; t < nFrames; t++) {
    const off = t * nVerts;
    const lutOff = t * peakTimes.length;
    for (let i = 0; i < nVerts; i++) {
      frameBuf[off + i] = peak[i] * envLut[lutOff + vertSlot[i]];
    }
    for (const [roiKey, idxs] of Object.entries(roiIndices)) {
      if (!timeline[roiKey]) continue;
      let sum = 0;
      for (let i = 0; i < idxs.length; i++) sum += frameBuf[off + idxs[i]];
      timeline[roiKey].push(round4(sum / Math.max(1, idxs.length)));
    }
  }

  let maxAbs = 0.12;
  for (let i = 0; i < frameBuf.length; i++) {
    const a = Math.abs(frameBuf[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const scale = round4(maxAbs);
  const int8 = new Int8Array(frameBuf.length);
  for (let i = 0; i < frameBuf.length; i++) {
    int8[i] = Math.max(-127, Math.min(127, Math.round((frameBuf[i] / scale) * 127)));
  }

  return {
    vertices: Array.from(peak, (x) => round4(x)),
    top_parcels: topParcels,
    timeline,
    keyframes: {
      times_s: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
      scale,
      data_b64: encodeUint8ToBase64Chunked(new Uint8Array(int8.buffer)),
    },
  };
}

function computeObserverScalarCore(baseSignals, profile, meshRoiMeta = {}) {
  const cg = profile.cue_gains || DEFAULT_OBSERVER_PROFILE.cue_gains;
  const rw = profile.roi_weights || DEFAULT_OBSERVER_PROFILE.roi_weights;
  const m = baseSignals.metrics;
  const sub = baseSignals.subscores;
  const ffaCore100 = baseSignals.ffa_core_100;
  const modeWeights = baseSignals.mode_weights || [0, 0, 0, 0, 0];

  const visualPriorShift = clamp(-modeWeights[0] * 120, -3.0, 3.0);

  const valuesComposedNeutral = (cg.neutral_composure_bonus || 0) >= 0.45;
  const isComposedNeutral = m.raw_smile < 0.14 && m.facial_tension_index < 0.28 && m.gaze_directness >= 0.78;
  const composedBonus = isComposedNeutral ? (cg.neutral_composure_bonus || 0) * 8.5 : 0;

  const smileBase = clamp(48 + 47 * Math.tanh(m.smile_warmth * 2.1 + m.raw_smile * 1.15), 46, 95);
  const smileObserved = clamp(54 + (smileBase - 54) * (1.0 + ((cg.smile_expressive || 1.0) - 1.0) * 1.55) + composedBonus, 32, 96);

  const ocularObserved = clamp(56 + (m.ocular_clarity_score - 56) * (1.0 + ((cg.ocular_symmetry || 1.0) - 1.0) * 1.45), 22, 96);
  const skinObserved = clamp(56 + (m.skin_vitality_score - 56) * (1.0 + ((cg.skin_radiance || 1.0) - 1.0) * 1.45), 24, 96);
  const poiseObserved = clamp(
    56 +
      (sub.framing - 56) * (1.0 + ((cg.poise_composure || 1.0) - 1.0) * 1.35) +
      (m.facial_contrast_score - 58) * ((cg.dominance_structure || 1.0) - 1.0) * 0.65,
    22,
    96
  );
  const salienceObserved = clamp(
    56 + (m.facial_contrast_score - 56) * (1.0 + ((cg.distinctive_salience || 1.0) - 1.0) * 1.45),
    24,
    96
  );

  // Continuous Valentine (1991) / Golby (2001) Visual-Diet Familiarity Fluency in Ventral FFA (strictly 0 for Typical Brain!)
  const dietRace = profile.diet_race || null;
  const dietGain = dietRace ? (profile.diet_gain || 0) : 0;
  const dietAff = dietRace ? clamp(baseSignals.diet_affinities?.[dietRace] ?? 0, -1.0, 1.0) : 0;
  const dietFfaShift = clamp(dietAff * dietGain * 26.0, -4.4, 4.4);
  const dietPstsShift = clamp(dietAff * dietGain * 14.0, -2.4, 2.4);
  const dietMofcShift = clamp(dietAff * dietGain * 18.0, -3.0, 3.0);

  // Empirical MEBeauty Per-Rater Demographic Preference Residual Heads (strictly 0 for Typical Brain!)
  const prefMap = baseSignals.obs_pref_shifts || {};
  const pRace = profile.race && profile.race !== 'any' ? profile.race : null;
  const pGender = profile.gender && profile.gender !== 'any' ? profile.gender : null;
  const rPref = pRace && typeof prefMap[pRace] === 'number' ? prefMap[pRace] : null;
  const gPref = pGender && typeof prefMap[pGender] === 'number' ? prefMap[pGender] : null;
  let obsPrefShiftZ = 0.0;
  if (rPref !== null && gPref !== null) obsPrefShiftZ = 0.62 * rPref + 0.38 * gPref;
  else if (rPref !== null) obsPrefShiftZ = rPref;
  else if (gPref !== null) obsPrefShiftZ = gPref;
  const obsPrefFfaShift = clamp(obsPrefShiftZ * 14.5, -4.5, 4.5);
  const obsPrefMofcShift = clamp(obsPrefShiftZ * 16.0, -4.8, 4.8);
  const obsPrefPstsShift = clamp(obsPrefShiftZ * 8.5, -2.6, 2.6);

  // Continuous Empirical PSA001 Observer Gender x Stimulus Facial-Dimorphism Interaction (strictly 0 for Any Gender!)
  // Warm Duchenne smiles & direct gaze naturally ease women's initial safety scrutiny on neutral masculine-coded faces.
  const femScore = clamp(baseSignals.fem_score ?? 0, -1.0, 1.0);
  const warmthRelief = clamp(m.smile_warmth * 1.45 + Math.max(0, m.gaze_directness - 0.72) * 0.75, 0, 1);
  const femTrustEff = femScore >= 0 ? femScore : femScore * (1.0 - 0.55 * warmthRelief);
  const dimPstsShift = clamp((profile.fem_trust_gain || 0) * femTrustEff * 22.0, -3.5, 3.5);
  const dimMofcShift = clamp((profile.fem_attr_gain || 0) * femScore * 16.0, -2.4, 2.4);
  const dimPoiseShift = clamp((profile.masc_poise_gain || 0) * -femScore * 14.0, -2.2, 2.2);

  // Empirical PSA001 cross-cohort trust/valuation calibration shifts (bounded so stimulus always dominates!)
  const trustBaselineShift = clamp((profile.baseline_trust_shift || 0) * 2.5, -4.0, 5.0);
  const attrBaselineShift = clamp((profile.baseline_attr_shift || 0) * 2.9, -3.8, 3.8);

  const ffaPct = round1(
    clamp(
      0.54 * ffaCore100 +
        0.20 * ocularObserved +
        0.14 * m.facial_symmetry_score +
        0.12 * sub.lighting +
        ((cg.ocular_symmetry || 1.0) - 1.0) * 10.0 +
        dietFfaShift +
        obsPrefFfaShift +
        visualPriorShift * 0.35,
      14,
      96
    )
  );

  const guardPenalty =
    (m.gaze_directness < 0.78 ? (0.78 - m.gaze_directness) * 62 : 0) * (cg.guard_sensitivity || 1.0);
  const pstsPct = round1(
    clamp(
      0.34 * (m.gaze_directness * 100) +
        0.24 * smileObserved +
        0.20 * ffaCore100 +
        0.12 * ((1 - m.overhead_shadow_severity) * 100) +
        0.10 * (m.brow_relaxation * 100) +
        trustBaselineShift +
        dietPstsShift +
        obsPrefPstsShift +
        dimPstsShift -
        guardPenalty +
        visualPriorShift * 0.4,
      12,
      96
    )
  );

  const fluPct = round1(
    clamp(
      0.48 * m.bg_separation_score +
        0.28 * m.sharpness_score +
        0.14 * sub.framing +
        0.10 * ffaCore100 -
        m.bg_top_hotspot_ratio * 135 +
        visualPriorShift * 0.4,
      12,
      96
    )
  );

  const salPct = round1(
    clamp(
      0.32 * ocularObserved +
        0.24 * m.bg_separation_score +
        0.24 * salienceObserved +
        0.20 * ffaCore100 +
        ((cg.distinctive_salience || 1.0) - 1.0) * 12.0,
      14,
      96
    )
  );

  const poisePct = round1(
    clamp(
      0.36 * poiseObserved +
        0.24 * ffaCore100 +
        0.18 * m.proportion_perspective_score +
        0.14 * (m.gaze_directness * 100) +
        0.08 * sub.clarity_contrast +
        ((cg.dominance_structure || 1.0) - 1.0) * 11.0 +
        dimPoiseShift +
        composedBonus * 0.65,
      14,
      96
    )
  );

  const mofcPct = round1(
    clamp(
      0.50 * ffaCore100 +
        0.18 * sub.lighting +
        0.17 * skinObserved +
        0.15 * smileObserved +
        attrBaselineShift +
        dietMofcShift +
        obsPrefMofcShift +
        dimMofcShift +
        ((cg.skin_radiance || 1.0) - 1.0) * 10.0 +
        visualPriorShift * 0.45,
      14,
      96
    )
  );

  const pctMap = {
    face_cortex: ffaPct,
    social_perception: pstsPct,
    visual_fluency: fluPct,
    salience_attention: salPct,
    executive_poise: poisePct,
    aesthetic_valuation: mofcPct,
  };

  let weightedNeural = 0;
  for (const [k, fb] of Object.entries(FALLBACK_ROI_META)) {
    const meta = { ...fb, ...(meshRoiMeta[k] || {}) };
    const wObs = rw[k] ?? meta.weight;
    weightedNeural += wObs * pctMap[k];
  }
  const neuralPercentile = round1(weightedNeural);
  const presentationScore = round1(
    0.24 * sub.lighting +
      0.20 * poiseObserved +
      0.26 * (0.45 * sub.expression + 0.55 * smileObserved) +
      0.16 * (0.55 * sub.clarity_contrast + 0.45 * ocularObserved) +
      0.14 * (0.55 * sub.facial_vitality + 0.45 * skinObserved)
  );

  const criticalAxes = [sub.lighting, sub.framing, sub.expression, sub.clarity_contrast];
  const weakestAxis = Math.min(...criticalAxes);
  const secondWeakest = [...criticalAxes].sort((a, b) => a - b)[1];
  const softDefectDrag =
    (weakestAxis < 58 ? Math.pow(58 - weakestAxis, 1.06) * 0.24 : 0) +
    (secondWeakest < 52 ? Math.pow(52 - secondWeakest, 1.02) * 0.10 : 0) +
    (m.gaze_directness < 0.78 ? (0.78 - m.gaze_directness) * 34.0 * (cg.guard_sensitivity || 1.0) : 0) +
    (m.overhead_shadow_severity > 0.45 ? (m.overhead_shadow_severity - 0.45) * 18.0 : 0);

  const observerCohortCal = clamp(
    (profile.baseline_attr_shift || 0) * 2.4 + (profile.baseline_trust_shift || 0) * 1.0,
    -3.4,
    3.4
  );

  const rawBlend100 = 0.64 * neuralPercentile + 0.36 * presentationScore + observerCohortCal;
  const haloIndex100 = round1(clamp(rawBlend100 - softDefectDrag, 10, 97.0));
  const score10 = round1(clamp(1.25 + (haloIndex100 / 100) * 8.05, 1.5, 9.5));

  return {
    valuesComposedNeutral,
    smileObserved,
    ocularObserved,
    skinObserved,
    poiseObserved,
    salienceObserved,
    dietAff,
    femScore,
    obsPrefShiftZ: round4(obsPrefShiftZ),
    pctMap,
    neuralPercentile,
    presentationScore,
    haloIndex100,
    score10,
  };
}

/**
 * True Counterfactual Observer-Aware Coaching Engine (v4.0).
 * Simulates each controllable biometric fix directly through computeObserverScalarCore under the active
 * Gender/Race observer brain, ranking tips by exact simulated +pts lift and computing a grounded ceiling.
 */
function buildStrictTips(baseSignals, profile, meshRoiMeta, currentCore) {
  const m = baseSignals.metrics;
  const sub = baseSignals.subscores;
  const actions = [];
  const strengths = [];
  const cg = profile?.cue_gains || DEFAULT_OBSERVER_PROFILE.cue_gains;
  const valuesComposedNeutral = (cg.neutral_composure_bonus || 0) >= 0.45;
  const baseScore10 = currentCore.score10;

  const combinedMetrics = { ...m };
  const combinedSub = { ...sub };

  const simulateCounterfactualLift = (patchM, patchSub) => {
    const cfSignals = {
      ...baseSignals,
      metrics: { ...m, ...patchM },
      subscores: { ...sub, ...patchSub },
    };
    const cfCore = computeObserverScalarCore(cfSignals, profile, meshRoiMeta);
    return Math.max(0, cfCore.score10 - baseScore10);
  };

  const applyToCombined = (patchM, patchSub) => {
    for (const [k, v] of Object.entries(patchM)) {
      if (k === 'overhead_shadow_severity' || k === 'bg_top_hotspot_ratio' || k === 'facial_tension_index' || k === 'selfie_distortion_index') {
        combinedMetrics[k] = Math.min(combinedMetrics[k], v);
      } else {
        combinedMetrics[k] = Math.max(combinedMetrics[k], v);
      }
    }
    for (const [k, v] of Object.entries(patchSub)) {
      combinedSub[k] = Math.max(combinedSub[k], v);
    }
  };

  const pushAction = (spec, patchM, patchSub) => {
    const rawDelta = simulateCounterfactualLift(patchM, patchSub);
    applyToCombined(patchM, patchSub);
    const liftVal = round1(clamp(Math.max(0.1, rawDelta), 0.1, 2.2));
    actions.push({
      ...spec,
      cf_lift: round2(rawDelta),
      estimated_lift: `+${liftVal.toFixed(1)} pts`,
    });
  };

  // 1. Averted Gaze (Critical #1 100ms pSTS/TPJ trust bottleneck)
  if (m.gaze_directness < 0.76) {
    const gazeGain = 0.94 - m.gaze_directness;
    const patchM = { gaze_directness: 0.94, gaze_deviation_deg: 3.0 };
    const patchSub = { expression: round1(clamp(sub.expression + gazeGain * 54 + (m.gaze_directness < 0.70 ? (0.70 - m.gaze_directness) * 56 : 0), sub.expression, 92)) };
    pushAction(
      {
        priority: 1,
        kind: 'action',
        category: 'Eye Contact & Gaze',
        life_domain: 'Warmth & Trust · Social Magnetism',
        title: 'Lock eyes directly onto the camera lens',
        body: `Your 3D-compensated gaze sits ~${Math.round(m.gaze_deviation_deg)}° off-lens (${Math.round(m.gaze_directness * 100)}% directness). Looking away suppresses pSTS/TPJ trust mirroring within 100ms for ${profile.short_label} observers. Lock eyes into the lens even when angling your shoulders slightly.`,
        target_roi: 'pSTS / TPJ · aIns',
        measured: `Gaze directness ${Math.round(m.gaze_directness * 100)}% · Yaw ${m.head_yaw_deg >= 0 ? '+' : ''}${m.head_yaw_deg}°`,
      },
      patchM,
      patchSub
    );
  }

  // 2. Overhead Shadows / Ceiling Glare / Lighting Symmetry
  if (m.overhead_shadow_severity >= 0.24 || m.bg_top_hotspot_ratio > 0.025) {
    const patchM = { overhead_shadow_severity: 0.08, bg_top_hotspot_ratio: 0.0 };
    const patchSub = {
      lighting: round1(clamp(sub.lighting + m.overhead_shadow_severity * 34 + m.bg_top_hotspot_ratio * 95, sub.lighting, 92)),
    };
    pushAction(
      {
        priority: 1,
        kind: 'action',
        category: 'Lighting Direction',
        life_domain: 'Warmth & Trust · Social Magnetism',
        title: 'Kill harsh overhead lighting & eye-socket shadows',
        body:
          m.bg_top_hotspot_ratio > 0.025
            ? 'An overhead ceiling fixture is visible and casts orbital shadows beneath your brow ridge. Switch off ceiling overheads and face a large indirect window at 30–45° so soft light illuminates both eyes.'
            : 'Top-down illumination darkens the under-eye orbits and flattens corneal catchlights. Move to soft eye-level indirect window light for smooth facial modeling.',
        target_roi: 'FFA / OFA · pSTS / TPJ',
        measured: `Orbital shadow ${m.overhead_shadow_severity.toFixed(2)} · Lighting ${sub.lighting}/100`,
      },
      patchM,
      patchSub
    );
  } else if (m.lighting_symmetry < 0.72) {
    const patchM = { lighting_symmetry: 0.90 };
    const patchSub = { lighting: round1(clamp(sub.lighting + (0.90 - m.lighting_symmetry) * 28, sub.lighting, 92)) };
    pushAction(
      {
        priority: 2,
        kind: 'action',
        category: 'Lighting Balance',
        life_domain: 'Social Magnetism',
        title: 'Add soft fill light to the shadow cheek',
        body: 'Steep side-to-side luminance falloff leaves one cheek darker. Position a bright wall or open shade opposite your key light to restore balanced modeling.',
        target_roi: 'FFA / OFA · mOFC',
        measured: `Cheek balance ${Math.round(m.lighting_symmetry * 100)}% · Lighting ${sub.lighting}/100`,
      },
      patchM,
      patchSub
    );
  } else if (sub.lighting >= 82) {
    strengths.push({
      priority: 5,
      kind: 'strength',
      category: 'Lighting Strength',
      life_domain: 'Social Magnetism',
      estimated_lift: 'Active Strength',
      title: 'Clean, shadow-free directional light',
      body: 'Periorbital illumination and cheek modeling are well balanced with clean eye catchlights.',
      target_roi: 'FFA / OFA · mOFC',
      measured: `Lighting ${sub.lighting}/100 · Orbital shadow ${m.overhead_shadow_severity.toFixed(2)}`,
    });
  }

  // 3. Facial Expression / Duchenne Authenticity / Tension (Observer-Aware!)
  const politeSmileLowDuchenne = m.raw_smile >= 0.14 && typeof m.duchenne_ratio === 'number' && m.duchenne_ratio < 0.22;
  if (m.facial_tension_index > 0.30 || (!valuesComposedNeutral && m.raw_smile < 0.06) || politeSmileLowDuchenne) {
    const targetSmileWarmth = valuesComposedNeutral ? Math.max(m.smile_warmth, 0.10) : Math.max(m.smile_warmth, 0.44);
    const targetRawSmile = valuesComposedNeutral ? m.raw_smile : Math.max(m.raw_smile, 0.30);
    const patchM = {
      facial_tension_index: 0.10,
      brow_relaxation: Math.max(m.brow_relaxation, 0.90),
      smile_warmth: targetSmileWarmth,
      raw_smile: targetRawSmile,
    };
    const patchSub = {
      expression: round1(clamp(Math.max(sub.expression, 82), sub.expression, 92)),
    };
    pushAction(
      {
        priority: m.facial_tension_index > 0.30 ? 1 : 2,
        kind: 'action',
        category: 'Facial Expression',
        life_domain: 'Warmth & Trust',
        title:
          m.facial_tension_index > 0.30
            ? 'Release brow & lip tension before shooting'
            : politeSmileLowDuchenne
              ? 'Engage genuine Duchenne eye warmth with your smile'
              : 'Add a relaxed micro-smile for 100ms warmth',
        body:
          m.facial_tension_index > 0.30
            ? 'Measurable brow furrow or lip strain elevates threat-monitoring insula cues. Exhale, drop your shoulders, and soften your jaw before shooting.'
            : politeSmileLowDuchenne
              ? `Mouth corners are lifted with minimal orbicularis oculi engagement (Duchenne ratio ${m.duchenne_ratio.toFixed(2)}). Thinking of a real laugh softly lifts the lower eyelids, activating pSTS warmth for ${profile.short_label} observers.`
              : `For ${profile.short_label} observers, subtle mouth-corner warmth with soft eye engagement boosts pSTS approachability without looking forced.`,
        target_roi: 'pSTS / TPJ · mOFC',
        measured: `Smile warmth ${Math.round(m.smile_warmth * 100)}% · Duchenne ${(m.duchenne_ratio ?? 0).toFixed(2)} · Tension ${Math.round(m.facial_tension_index * 100)}%`,
      },
      patchM,
      patchSub
    );
  }

  // 4. Background Clutter & Optical Separation (V1–V4 Figure-Ground Fluency)
  if (m.bg_separation_score < 72) {
    const bgDelta = 86 - m.bg_separation_score;
    const patchM = { bg_separation_score: 86 };
    const patchSub = {
      framing: round1(clamp(sub.framing + bgDelta * 0.38, sub.framing, 92)),
      clarity_contrast: round1(clamp(sub.clarity_contrast + bgDelta * 0.32, sub.clarity_contrast, 92)),
    };
    pushAction(
      {
        priority: 1,
        kind: 'action',
        category: 'Background Fluency',
        life_domain: 'Attention & Memorability · Career Poise',
        title: 'Simplify busy background edges for instant focus',
        body: `Competing background edges (density ${m.bg_edge_density.toFixed(3)}, bokeh ${m.bg_bokeh_ratio.toFixed(1)}×) divide early V1–V4 visual cortex attention. Step 6+ feet away from busy walls or foliage and use portrait depth-of-field.`,
        target_roi: 'V1–V4 Selectivity · Salience',
        measured: `Background separation ${m.bg_separation_score}/100 · Bokeh ${m.bg_bokeh_ratio.toFixed(1)}×`,
      },
      patchM,
      patchSub
    );
  } else if (m.bg_separation_score >= 84) {
    strengths.push({
      priority: 5,
      kind: 'strength',
      category: 'Figure-Ground Fluency',
      life_domain: 'Attention & Memorability',
      estimated_lift: 'Active Strength',
      title: 'Clean optical background separation',
      body: 'Minimal competing background edges keep early visual attention locked squarely on your face.',
      target_roi: 'V1–V4 Selectivity',
      measured: `Background separation ${m.bg_separation_score}/100 · Bokeh ${m.bg_bokeh_ratio.toFixed(1)}×`,
    });
  }

  // 5. Camera Roll / 3D Pose / Ward (2018) Focal-Length Perspective / Headroom
  if (
    Math.abs(m.head_roll_deg) > 5.0 ||
    Math.abs(m.head_pitch_deg) > 10.5 ||
    Math.abs(m.head_yaw_deg) > 17.5 ||
    m.selfie_distortion_index > 0.24 ||
    m.headroom_ratio > 0.25 ||
    m.headroom_ratio < 0.02
  ) {
    const patchM = {
      selfie_distortion_index: 0.05,
      proportion_perspective_score: Math.max(m.proportion_perspective_score, 88),
    };
    const patchSub = {
      framing: round1(clamp(Math.max(sub.framing, 86), sub.framing, 92)),
      facial_vitality: round1(clamp(sub.facial_vitality + Math.max(0, 88 - m.proportion_perspective_score) * 0.18, sub.facial_vitality, 92)),
    };
    const issues = [];
    if (Math.abs(m.head_roll_deg) > 5.0) issues.push(`tilt (${m.head_roll_deg >= 0 ? '+' : ''}${m.head_roll_deg}° roll)`);
    if (Math.abs(m.head_yaw_deg) > 17.5) issues.push(`strong head turn (${m.head_yaw_deg >= 0 ? '+' : ''}${m.head_yaw_deg}° yaw)`);
    if (Math.abs(m.head_pitch_deg) > 10.5) issues.push(`off-level pitch (${m.head_pitch_deg >= 0 ? '+' : ''}${m.head_pitch_deg}°)`);
    if (m.selfie_distortion_index > 0.24) issues.push(`close-range wide-angle focal distortion (${m.selfie_distortion_index.toFixed(2)})`);
    if (m.headroom_ratio > 0.25) issues.push(`excessive empty headroom (${Math.round(m.headroom_ratio * 100)}%)`);
    if (m.headroom_ratio < 0.02) issues.push('tightly cropped forehead/crown');

    pushAction(
      {
        priority: 2,
        kind: 'action',
        category: 'Camera Optics & Pose',
        life_domain: 'Career & Competence · Poise',
        title: 'Refine eye-level framing, lens distance & horizon level',
        body: `Measured ${issues.join(', ')}. Place the lens at eye height, step back 4–5 feet using 2×–3× (50–85mm eq.) portrait focal length to remove close-up perspective distortion (Ward et al., 2018), and keep the horizon level.`,
        target_roi: 'dmPFC / IFG · FFA',
        measured: `Pose ${m.head_yaw_deg}° yaw / ${m.head_pitch_deg}° pitch / ${m.head_roll_deg}° roll · Framing ${sub.framing}/100`,
      },
      patchM,
      patchSub
    );
  }

  // 6. Ocular Sharpness & Corneal Catchlights
  if (m.ocular_clarity_score < 70) {
    const ocDelta = 86 - m.ocular_clarity_score;
    const patchM = {
      ocular_clarity_score: 86,
      sharpness_score: Math.max(m.sharpness_score, 84),
    };
    const patchSub = {
      clarity_contrast: round1(clamp(sub.clarity_contrast + ocDelta * 0.46, sub.clarity_contrast, 92)),
      facial_vitality: round1(clamp(sub.facial_vitality + ocDelta * 0.24, sub.facial_vitality, 92)),
    };
    pushAction(
      {
        priority: 1,
        kind: 'action',
        category: 'Ocular Focus & Catchlights',
        life_domain: 'Attention & Memorability · Magnetism',
        title: 'Sharpen eye focus & restore corneal catchlights',
        body: `Soft ocular detail (sharpness ${m.sharpness_score}/100, catchlight ${m.catchlight_score}/100) dampens ventral FFA encoding${profile.race === 'east_asian' || profile.race === 'south_asian' ? ` — especially salient for ${profile.short_label} eye-region fixation` : ''}. Clean the lens, angle glasses slightly away from direct glare if worn, face indirect light, and tap-focus on the eyes.`,
        target_roi: 'FFA / OFA · Salience',
        measured: `Ocular clarity ${m.ocular_clarity_score}/100 · Sharpness ${m.sharpness_score}/100`,
      },
      patchM,
      patchSub
    );
  }

  // 7. Skin Homogeneity (Matts & Fink 2007), Exposure & Chromatic Vitality (Stephen et al. 2009/2011)
  const lowLabHom = typeof m.skin_lab_homogeneity === 'number' && m.skin_lab_homogeneity < 0.50;
  if (m.exposure_balance < 78 || m.warmth_score < 70 || m.dynamic_range_score < 68 || lowLabHom) {
    const targetSkin = Math.max(m.skin_vitality_score, 84);
    const patchM = {
      exposure_balance: Math.max(m.exposure_balance, 88),
      warmth_score: Math.max(m.warmth_score, 86),
      skin_vitality_score: targetSkin,
    };
    const patchSub = {
      lighting: round1(clamp(sub.lighting + Math.max(0, 88 - m.exposure_balance) * 0.26 + Math.max(0, 86 - m.warmth_score) * 0.14, sub.lighting, 92)),
      facial_vitality: round1(clamp(sub.facial_vitality + Math.max(0, targetSkin - m.skin_vitality_score) * 0.30, sub.facial_vitality, 92)),
    };
    pushAction(
      {
        priority: 2,
        kind: 'action',
        category: 'Skin Vitality & Color Balance',
        life_domain: 'Warmth & Trust · Social Magnetism',
        title: 'Even skin luminance & remove mixed artificial color cast',
        body: `Mixed indoor light or patchy luminance (CIE L*a*b* homogeneity ${Math.round((m.skin_lab_homogeneity ?? 0.65) * 100)}%, balance ${m.warmth_score}/100) dampens healthy chromatic vitality across all skin tones. Step into diffused window daylight or open shade for smooth even tonal modeling.`,
        target_roi: 'mOFC · V1–V4',
        measured: `Exposure ${m.exposure_balance}/100 · Color ${m.warmth_score}/100 · Skin L*a*b* homogeneity ${Math.round((m.skin_lab_homogeneity ?? 0.65) * 100)}%`,
      },
      patchM,
      patchSub
    );
  }

  // Dynamically rank by true simulated counterfactual +pts lift under the active observer brain!
  actions.sort((a, b) => (b.cf_lift - a.cf_lift) || (a.priority - b.priority));
  const combined = [...actions.slice(0, 4)];
  if (combined.length < 4 && strengths.length > 0) {
    combined.push(strengths[0]);
  }
  if (combined.length === 0) {
    combined.push({
      priority: 3,
      kind: 'action',
      category: 'Fine Polish',
      life_domain: 'Magnetic Mastery',
      cf_lift: 0.2,
      estimated_lift: '+0.2 pts',
      title: 'Preserve studio light while refining micro-pose poise',
      body: `Core optical and cortical benchmarks are already strong for ${profile.short_label} perception. Subtle corneal catchlight brightness and relaxed shoulder alignment offer the final incremental polish.`,
      target_roi: 'FFA / OFA · mOFC',
      measured: `Presentation ${currentCore.presentationScore}/100 · Contrast ${m.facial_contrast_score}/100`,
    });
  }

  // Grounded combined ceiling: simulate applying all triggered fixes simultaneously through computeObserverScalarCore
  const combinedCf = computeObserverScalarCore(
    { ...baseSignals, metrics: combinedMetrics, subscores: combinedSub },
    profile,
    meshRoiMeta
  );
  const rawCombinedUpside = Math.max(0.1, combinedCf.score10 - baseScore10);
  const upside = round1(clamp(rawCombinedUpside, actions.length > 0 ? 0.2 : 0.1, 2.8));

  return {
    tips: combined.slice(0, 5),
    upside,
  };
}

/**
 * Pure, fast (<5ms) Dual-Stream Cortical & Observer-Brain Projection!
 * Takes pre-extracted portrait signals (`baseSignals`) and projects them through
 * any chosen compositional Gender x Race/Culture observer brain profile (28 profiles).
 */
export function projectCorticalResult(baseSignals, meshData, corticalModel, observerProfileId = 'typical') {
  const profile = getObserverProfile(corticalModel, observerProfileId);
  const cg = profile.cue_gains || DEFAULT_OBSERVER_PROFILE.cue_gains;
  const rw = profile.roi_weights || DEFAULT_OBSERVER_PROFILE.roi_weights;

  const m = baseSignals.metrics;
  const sub = baseSignals.subscores;
  const ffaCore100 = baseSignals.ffa_core_100;
  const zFfa = baseSignals.z_ffa;
  const modeWeights = baseSignals.mode_weights || [0, 0, 0, 0, 0];
  const name = baseSignals.portrait_name || 'portrait.jpg';
  const meshRoiMeta = meshData.roi_meta || {};
  const meshRoiIdx = meshData.roi_indices || {};

  const core = computeObserverScalarCore(baseSignals, profile, meshRoiMeta);
  const {
    valuesComposedNeutral,
    smileObserved,
    ocularObserved,
    skinObserved,
    salienceObserved,
    pctMap,
    neuralPercentile,
    presentationScore,
    haloIndex100,
    score10,
  } = core;

  const typicalProfile = getObserverProfile(corticalModel, 'typical');
  const typicalScore10 =
    profile.id === 'typical'
      ? score10
      : computeObserverScalarCore(baseSignals, typicalProfile, meshRoiMeta).score10;
  const vsTypicalDelta = round1(score10 - typicalScore10);

  const ffaPct = pctMap.face_cortex;
  const pstsPct = pctMap.social_perception;
  const fluPct = pctMap.visual_fluency;
  const salPct = pctMap.salience_attention;
  const poisePct = pctMap.executive_poise;
  const mofcPct = pctMap.aesthetic_valuation;

  const rois = [];
  const roiByKey = {};
  for (const [k, fb] of Object.entries(FALLBACK_ROI_META)) {
    const meta = { ...fb, ...(meshRoiMeta[k] || {}) };
    const wObs = rw[k] ?? meta.weight;
    const pct = pctMap[k];
    const z = round2((pct - 50) / 22);
    const card = {
      key: k,
      name: meta.name,
      region_code: meta.region_code,
      fidelity: meta.fidelity,
      fidelity_tier: meta.fidelity_tier,
      weight: round4(wObs),
      preset: meta.preset,
      color: meta.color,
      description: meta.description,
      n_vertices: (meshRoiIdx[k] || []).length || 1000,
      raw_bold: round4(z * 0.055),
      calibrated_signal: round4(z * 0.055),
      z_score: z,
      percentile: pct,
    };
    rois.push(card);
    roiByKey[k] = card;
  }

  const haloTier = classifyHaloTier(score10);
  const liftRaw = score10 >= 6.0 ? ((score10 - 6.0) / 3.5) * 23 : ((score10 - 6.0) / 4.5) * 12;
  const treatmentLiftPct = Math.round(clamp(liftRaw, -12, 23));

  // 4 Life-Benefit Domains (observer-profile modulated)
  const meshBenMeta = meshData.benefit_meta || {};
  const domainScores = {
    warmth_trust: round1(
      clamp(
        0.46 * pstsPct +
          0.24 * smileObserved +
          0.18 * ((1 - m.overhead_shadow_severity) * 100) +
          0.12 * m.warmth_score -
          (m.gaze_directness < 0.68 ? (0.68 - m.gaze_directness) * 38 : 0),
        12,
        96
      )
    ),
    career_competence: round1(
      clamp(
        0.46 * poisePct +
          0.22 * sub.framing +
          0.20 * sub.clarity_contrast +
          0.12 * (m.gaze_directness * 100),
        12,
        96
      )
    ),
    social_magnetism: round1(
      clamp(
        0.42 * ffaPct +
          0.26 * mofcPct +
          0.18 * skinObserved +
          0.14 * sub.lighting,
        12,
        96
      )
    ),
    memorable_presence: round1(
      clamp(
        0.38 * fluPct +
          0.32 * ocularObserved +
          0.30 * salPct,
        12,
        96
      )
    ),
  };

  const domainDrivers = {
    warmth_trust: `pSTS ${ordinal(pstsPct)} pct · Gaze ${Math.round(m.gaze_directness * 100)}% · Smile ${Math.round(m.smile_warmth * 100)}%`,
    career_competence: `dmPFC ${ordinal(poisePct)} pct · Pose ${m.head_yaw_deg}°/${m.head_roll_deg}° · Bg ${Math.round(m.bg_separation_score)}/100`,
    social_magnetism: `FFA ${ordinal(ffaPct)} pct · Core z=${zFfa >= 0 ? '+' : ''}${zFfa.toFixed(2)} · Light ${Math.round(sub.lighting)}/100`,
    memorable_presence: `Fluency ${ordinal(fluPct)} pct · Ocular ${Math.round(m.ocular_clarity_score)}/100 · Bokeh ${m.bg_bokeh_ratio.toFixed(1)}×`,
  };

  const domainEffect = (k, sc) => {
    if (k === 'warmth_trust') {
      return sc >= 75
        ? `Rapidly triggers 100ms trustworthiness & approachability for ${profile.short_label} observers.`
        : sc >= 60
          ? 'Reads reasonably approachable; softer lighting or relaxed warmth unlocks higher first-impression rapport.'
          : 'Averted gaze, orbital shadows, or strained tension create immediate 100ms trust friction.';
    }
    if (k === 'career_competence') {
      return sc >= 75
        ? 'Strong competence & executive halo — level eye-height poise and clear focus project authority.'
        : sc >= 60
          ? 'Projects solid competence; cleaner background separation and eye-level camera poise add polish.'
          : 'Cluttered background, horizon tilt, or casual framing visibly undercuts perceived authority.';
    }
    if (k === 'social_magnetism') {
      return sc >= 75
        ? 'Strong ventral FFA face-space fluency and vitality — activates positive attribution effortlessly.'
        : sc >= 60
          ? 'Solid structural face fluency with controllable upside from softer directional light and clarity.'
          : 'Harsh shadows, flat lighting, or softness dampen ventral FFA pull; indirect window light reverses this fast.';
    }
    return sc >= 75
      ? 'Instant first-glance capture and sticky recall — stands out cleanly in introductions and feeds.'
      : sc >= 60
        ? 'Adequate figure-ground presence; cleaner background bokeh and crisp eye focus increase recall.'
        : 'Busy background edges or soft eye focus dilute visual standout; isolate your face against a clean backdrop.';
  };

  const lifeBenefits = Object.entries(FALLBACK_BENEFIT_META).map(([k, fb]) => {
    const meta = { ...fb, ...(meshBenMeta[k] || {}) };
    const sc = domainScores[k];
    return {
      key: k,
      label: meta.label,
      short_tag: meta.short_tag,
      brain_regions: meta.brain_regions,
      color: meta.color,
      preset: meta.preset,
      score_100: sc,
      tier_label: domainTierLabel(sc),
      neural_pct: round1(
        pctMap[
          k === 'warmth_trust'
            ? 'social_perception'
            : k === 'career_competence'
              ? 'executive_poise'
              : k === 'social_magnetism'
                ? 'face_cortex'
                : 'visual_fluency'
        ]
      ),
      cv_pct: presentationScore,
      cortical_z: round2((sc - 50) / 22),
      real_world_effect: domainEffect(k, sc),
      neural_driver: domainDrivers[k],
      cv_driver: `${name} · ${profile.short_label} brain model`,
      research_ref: fb.research_ref,
    };
  });

  // 6 Emotion Insight Cards (observer-calibrated)
  const meshEmoMeta = meshData.emotion_meta || {};
  const emoRawScores = {
    warmth_joy: round1(
      clamp(
        0.34 * mofcPct +
          0.42 * smileObserved +
          0.24 * m.warmth_score,
        14,
        96
      )
    ),
    empathy_connection: round1(
      clamp(
        0.44 * pstsPct +
          0.38 * (m.gaze_directness * 100) +
          0.18 * (m.eye_openness * 100) -
          (m.gaze_directness < 0.68 ? 14 : 0),
        14,
        96
      )
    ),
    confidence_composure: round1(
      clamp(
        0.44 * poisePct +
          0.30 * sub.framing +
          0.26 * (m.gaze_directness * 100),
        14,
        96
      )
    ),
    intrigue_salience: round1(
      clamp(
        0.42 * salPct +
          0.34 * ocularObserved +
          0.24 * salienceObserved,
        14,
        96
      )
    ),
    calm_serenity: round1(
      clamp(
        0.38 * m.bg_separation_score +
          0.34 * ((1 - m.overhead_shadow_severity) * 100) +
          0.28 * (m.brow_relaxation * 100),
        14,
        96
      )
    ),
    guard_tension: round1(
      clamp(
        (8 +
          (1 - m.gaze_directness) * 50 +
          m.overhead_shadow_severity * 36 +
          m.facial_tension_index * 38 +
          Math.max(0, 0.22 - m.smile_warmth) * (valuesComposedNeutral ? 14 : 28) +
          (1 - m.bg_separation_score / 100) * 10) *
          (cg.guard_sensitivity || 1.0),
        6,
        90
      )
    ),
  };

  const emoDrivers = {
    warmth_joy: `Smile warmth ${Math.round(m.smile_warmth * 100)}% · Light balance ${Math.round(m.warmth_score)}/100`,
    empathy_connection: `Gaze ${Math.round(m.gaze_directness * 100)}% (${m.gaze_deviation_deg}° off) · Eye openness ${Math.round(m.eye_openness * 100)}%`,
    confidence_composure: `Pose ${m.head_yaw_deg}° yaw / ${m.head_roll_deg}° roll · Framing ${Math.round(sub.framing)}/100`,
    intrigue_salience: `Ocular clarity ${Math.round(m.ocular_clarity_score)}/100 · Catchlight ${Math.round(m.catchlight_score)}/100`,
    calm_serenity: `Bg separation ${Math.round(m.bg_separation_score)}/100 · Orbital clarity ${Math.round((1 - m.overhead_shadow_severity) * 100)}%`,
    guard_tension: `Gaze off ${m.gaze_deviation_deg}° · Orbital shadow ${m.overhead_shadow_severity.toFixed(2)} · Strain ${Math.round(m.facial_tension_index * 100)}%`,
  };

  const emotionMap = Object.entries(FALLBACK_EMOTION_META).map(([k, fb]) => {
    const meta = { ...fb, ...(meshEmoMeta[k] || {}) };
    const inten = emoRawScores[k];
    const z = round2((inten - 50) / 22);
    return {
      key: k,
      label: meta.label,
      brain_regions: meta.brain_regions,
      color: meta.color,
      preset: meta.preset,
      is_caution: Boolean(meta.is_caution),
      intensity_pct: inten,
      cortical_pct: inten,
      cortical_z: z,
      raw_bold: round4(z * 0.045),
      facial_driver: emoDrivers[k],
      insight: meta.insight,
    };
  });

  const positiveEmos = emotionMap.filter((e) => !e.is_caution);
  const topEmo = positiveEmos.reduce((a, b) => (b.intensity_pct > a.intensity_pct ? b : a), positiveEmos[0]);
  const guardEmo = emotionMap.find((e) => e.key === 'guard_tension');
  const dominantEmotion = {
    key: topEmo.key,
    label: topEmo.label,
    color: topEmo.color,
    intensity_pct: topEmo.intensity_pct,
    summary:
      guardEmo && guardEmo.intensity_pct >= 52
        ? `${profile.short_label} perspective: elevated Guardedness/Tension (${Math.round(guardEmo.intensity_pct)}%) dampens ${topEmo.label} (${Math.round(topEmo.intensity_pct)}%) across ${topEmo.brain_regions}.`
        : `${profile.short_label} perspective: primary response is ${topEmo.label} (${Math.round(topEmo.intensity_pct)}%) across ${topEmo.brain_regions}, with low tension (${Math.round(guardEmo?.intensity_pct ?? 0)}%).`,
  };

  const ffaLatNote =
    profile.ffa_lateralization >= 0.08
      ? 'right-lateralized holistic FFA'
      : profile.ffa_lateralization <= -0.04
        ? 'bilateral analytic FFA'
        : 'bilateral FFA';

  const stimulationPathway = [
    {
      step: '1',
      window: '0–100ms · Perceptual Fluency Filter',
      regions: 'V1–V4 Selectivity',
      intensity_pct: fluPct,
      detail: `Segmented background separation (${Math.round(m.bg_separation_score)}/100) and ${m.bg_bokeh_ratio.toFixed(1)}× bokeh yield ${ordinal(fluPct)} pct visual fluency.`,
    },
    {
      step: '2',
      window: '170ms · Invariant Face-Space Encoding',
      regions: 'FFA / OFA Cortex',
      intensity_pct: ffaPct,
      detail: `Viewpoint-invariant FFA face-space (z = ${zFfa >= 0 ? '+' : ''}${zFfa.toFixed(2)}) and 3D symmetry (${Math.round(m.facial_symmetry_score)}/100) recruit ${ffaLatNote} at ${ordinal(ffaPct)} pct.`,
    },
    {
      step: '3',
      window: '300–500ms · Trust & Competence Appraisal',
      regions: 'pSTS / TPJ & dmPFC',
      intensity_pct: round1(0.55 * pstsPct + 0.45 * poisePct),
      detail: `3D-compensated gaze (${Math.round(m.gaze_directness * 100)}%) and head poise (${m.head_yaw_deg}° yaw, ${m.head_roll_deg}° roll) drive pSTS (${ordinal(pstsPct)} pct) and dmPFC (${ordinal(poisePct)} pct).`,
    },
    {
      step: '4',
      window: '2–7s · Social Halo & Reward Peak',
      regions: topEmo.brain_regions,
      intensity_pct: topEmo.intensity_pct,
      detail: `${profile.short_label} valuation peaks in ${topEmo.label} (${Math.round(topEmo.intensity_pct)}%) with mOFC at ${ordinal(mofcPct)} pct and guardedness at ${Math.round(guardEmo?.intensity_pct ?? 0)}%.`,
    },
  ];

  const { tips, upside } = buildStrictTips(baseSignals, profile, meshRoiMeta, core);
  const potentialScore10 = round1(Math.min(9.3, score10 + upside));
  const controllableUpside = round1(Math.max(0, potentialScore10 - score10));
  const potentialTier = classifyHaloTier(potentialScore10);

  const { vertices, top_parcels, keyframes, timeline } = buildCorticalMapAndWave(
    meshData,
    corticalModel,
    roiByKey,
    emotionMap,
    modeWeights,
    profile.ffa_lateralization || 0.0
  );

  const strongestDomain = lifeBenefits.reduce((a, b) => (b.score_100 > a.score_100 ? b : a), lifeBenefits[0]);
  const weakestDomain = lifeBenefits.reduce((a, b) => (b.score_100 < a.score_100 ? b : a), lifeBenefits[0]);

  const verdictTitle =
    score10 < 5.3
      ? `${haloTier.label} — Clear Controllable Drag Detected`
      : score10 < 6.5
        ? `${haloTier.label} — High Controllable Upside`
        : score10 < 7.5
          ? `${haloTier.label} — Solid Foundation, Sharper Polish Available`
          : score10 < 8.4
            ? `${haloTier.label} — Strong Cortical Fluency & Poise`
            : `${haloTier.label} — Studio-Grade First-Impression Alignment`;

  const obsPrefix =
    profile.id !== 'typical'
      ? `Through ${profile.short_label} perception (${profile.halo_summary.replace(/\.$/, '')}): `
      : '';
  const verdictSummary =
    controllableUpside >= 0.4
      ? `${obsPrefix}${strongestDomain.label} leads (${Math.round(strongestDomain.score_100)}/100) while ${weakestDomain.label} is the main bottleneck (${Math.round(weakestDomain.score_100)}/100); addressing the presentation cues below unlocks up to +${controllableUpside.toFixed(1)} pts (${potentialScore10.toFixed(1)}/10 potential).`
      : `${obsPrefix}${strongestDomain.label} leads (${Math.round(strongestDomain.score_100)}/100) with balanced execution across all 6 cortical networks (${potentialScore10.toFixed(1)}/10 ceiling).`;

  return {
    score_10: score10,
    halo_index_100: haloIndex100,
    halo_tier: haloTier,
    treatment_lift_pct: treatmentLiftPct,
    potential_score_10: potentialScore10,
    potential_tier: potentialTier,
    controllable_upside: controllableUpside,
    typical_score_10: typicalScore10,
    vs_typical_delta: vsTypicalDelta,
    neural_percentile: neuralPercentile,
    presentation_score: presentationScore,
    ffa_core_z: zFfa,
    ffa_core_100: ffaCore100,
    observer_profile: {
      id: profile.id,
      gender: profile.gender || parseObserverProfileId(profile.id).gender,
      race: profile.race || parseObserverProfileId(profile.id).race,
      label: profile.label,
      short_label: profile.short_label,
      n_raters: profile.n_raters,
      ffa_lateralization: profile.ffa_lateralization,
      halo_summary: profile.halo_summary,
      citation: profile.citation,
    },
    verdict_title: verdictTitle,
    verdict_summary: verdictSummary,
    life_benefits: lifeBenefits,
    rois,
    emotion_map: emotionMap,
    dominant_emotion: dominantEmotion,
    stimulation_pathway: stimulationPathway,
    top_parcels,
    timeline,
    keyframes,
    vertices,
    cv_analysis: {
      face_detected: true,
      face_count: baseSignals.face_count,
      warnings: baseSignals.warnings,
      presentation_score: presentationScore,
      subscores: sub,
      metrics: m,
    },
    tips,
    base_signals: baseSignals,
    runtime: {
      device: 'webassembly-on-device',
      engine: 'perception-neural-v4.0',
      observer_profile: profile.id,
      models: [
        'insightface-webface600k-mbf-tta',
        'openai-clip-vit-b32-int8-wasm',
        'meta-dinov2-small-int8-pca256-wasm',
        'mediapipe-face-landmarker-478',
        'mediapipe-selfie-segmenter',
        'perception-ffa-v40-tri-stream-rbf',
        'tribev2-fsaverage5-psa001-mebeauty-28',
      ],
    },
  };
}

/**
 * Instantly re-projects an existing single-portrait result under a new observer demographic brain
 * (<16ms, zero WASM re-inference!). Works on BOTH live uploads AND precomputed v4.0 samples!
 */
export async function applyObserverProfile(result, meshData, observerProfileId = 'typical') {
  if (!result?.base_signals) return result;
  const corticalModel = await loadCorticalModel();
  return projectCorticalResult(result.base_signals, meshData, corticalModel, observerProfileId);
}

/**
 * Instantly re-projects an existing comparison under a new observer demographic brain.
 */
export async function applyObserverProfileToComparison(cmpResult, meshData, observerProfileId = 'typical') {
  if (!cmpResult?.result_a?.base_signals || !cmpResult?.result_b?.base_signals) return cmpResult;
  const corticalModel = await loadCorticalModel();
  const resA = projectCorticalResult(cmpResult.result_a.base_signals, meshData, corticalModel, observerProfileId);
  const resB = projectCorticalResult(cmpResult.result_b.base_signals, meshData, corticalModel, observerProfileId);
  return buildComparisonFromResults(resA, resB);
}

export async function analyzePortraitLocally(input, meshData, onProgress = null, observerProfileId = 'typical') {
  const models = await ensureModelsLoaded(onProgress);

  if (onProgress) {
    onProgress({ stage: 'cv', progress: 26, message: 'Running 478-landmark 3D face mesh, iris gaze & segmentation...' });
  }
  const { img, naturalWidth, naturalHeight, name } = await decodeImageInput(input);
  const work = drawAspectPreservedCanvas(img, 640);

  const flRes = models.faceLandmarker.detect(work.canvas);
  const segRes = models.imageSegmenter.segment(work.canvas);
  const segMaskObj = segRes?.confidenceMasks?.[0] || null;
  const segW = segMaskObj ? segMaskObj.width : 0;
  const segH = segMaskObj ? segMaskObj.height : 0;
  const segMask = segMaskObj ? new Float32Array(segMaskObj.getAsFloat32Array()) : null;
  segRes?.close?.();

  const cv = computeBiometricsFromModels(work, naturalWidth, naturalHeight, flRes, segMask, segW, segH);
  const cropRgba = makeHolisticCrop224(cv.canvas, cv.lms);

  if (onProgress) {
    onProgress({ stage: 'ffa', progress: 44, message: 'Encoding mirror-symmetric WebFace600K FFA identity geometry...' });
  }
  const w600k = await extractWebFace600kEmbedding(models, cv.canvas, cv.lms);

  if (onProgress) {
    onProgress({ stage: 'clip', progress: 60, message: 'Encoding OpenAI CLIP ViT-B/32 holistic social gestalt...' });
  }
  const clipB32 = await extractClipB32Embedding(models, cropRgba);

  if (onProgress) {
    onProgress({ stage: 'dino', progress: 74, message: 'Encoding Meta DINOv2-Small 3D structure & skin texture...' });
  }
  const dinoS = await extractDinoV2SmallEmbedding(models, cropRgba);

  const ffaPred = predictFfaNeuralCore(w600k, clipB32, dinoS, cv.geomVec, models.corticalModel);

  // L2-normalized [CLIP_512 + DINO_768] (1280-D) projection onto TRIBE v2 cortical eigenmodes
  const cd1280 = new Float64Array(clipB32.length + dinoS.length);
  let cdNormSq = 0;
  for (let i = 0; i < clipB32.length; i++) {
    cd1280[i] = clipB32[i];
    cdNormSq += clipB32[i] * clipB32[i];
  }
  for (let i = 0; i < dinoS.length; i++) {
    cd1280[clipB32.length + i] = dinoS[i];
    cdNormSq += dinoS[i] * dinoS[i];
  }
  const cdInv = 1.0 / Math.max(1e-8, Math.sqrt(cdNormSq));
  for (let i = 0; i < cd1280.length; i++) cd1280[i] *= cdInv;
  const modeWeights = projectEmbeddingToTribeModes(cd1280, models.corticalModel);

  const baseSignals = {
    portrait_name: name,
    face_count: cv.faceCount,
    warnings: cv.warnings,
    subscores: cv.subscores,
    metrics: cv.metrics,
    z_ffa: ffaPred.z_ffa,
    ffa_core_100: ffaPred.ffa_core_100,
    lin_z: ffaPred.lin_z,
    rbf_tri_z: ffaPred.rbf_tri_z,
    rbf_vit_z: ffaPred.rbf_vit_z,
    rbf_pure_z: ffaPred.rbf_pure_z,
    diet_affinities: ffaPred.diet_affinities,
    fem_score: ffaPred.fem_score,
    obs_pref_shifts: ffaPred.obs_pref_shifts,
    mode_weights: modeWeights,
  };

  if (onProgress) {
    onProgress({ stage: 'tribev2', progress: 88, message: 'Projecting 20,484-vertex fsaverage5 cortical topography & 12-TR wave...' });
  }
  const result = projectCorticalResult(baseSignals, meshData, models.corticalModel, observerProfileId);

  if (onProgress) onProgress({ stage: 'done', progress: 100, message: 'Perception simulation complete.' });
  return result;
}

export function buildComparisonFromResults(resA, resB) {
  const roiB = Object.fromEntries(resB.rois.map((r) => [r.key, r]));
  const roiDeltas = resA.rois.map((ra) => {
    const rb = roiB[ra.key];
    return {
      key: ra.key,
      name: ra.name,
      region_code: ra.region_code,
      fidelity: ra.fidelity,
      fidelity_tier: ra.fidelity_tier,
      color: ra.color,
      pct_a: ra.percentile,
      pct_b: rb.percentile,
      pct_delta: round1(rb.percentile - ra.percentile),
      bold_delta: round4(rb.raw_bold - ra.raw_bold),
      z_delta: round2(rb.z_score - ra.z_score),
    };
  });

  const benB = Object.fromEntries(resB.life_benefits.map((b) => [b.key, b]));
  const lifeBenefitDeltas = resA.life_benefits.map((ba) => {
    const bb = benB[ba.key];
    return {
      key: ba.key,
      label: ba.label,
      short_tag: ba.short_tag,
      color: ba.color,
      preset: ba.preset,
      score_a: ba.score_100,
      score_b: bb.score_100,
      delta: round1(bb.score_100 - ba.score_100),
    };
  });

  const emoB = Object.fromEntries(resB.emotion_map.map((e) => [e.key, e]));
  const emotionDeltas = resA.emotion_map.map((ea) => {
    const eb = emoB[ea.key];
    return {
      key: ea.key,
      label: ea.label,
      color: ea.color,
      is_caution: ea.is_caution,
      pct_a: ea.intensity_pct,
      pct_b: eb.intensity_pct,
      pct_delta: round1(eb.intensity_pct - ea.intensity_pct),
    };
  });

  const deltaVerts = resA.vertices.map((va, i) => round4((resB.vertices[i] || 0) - va));
  const scoreDelta = round1(resB.score_10 - resA.score_10);
  const neuralDelta = round1(resB.neural_percentile - resA.neural_percentile);
  const cvDelta = round1(resB.presentation_score - resA.presentation_score);
  const liftDelta = Math.round(resB.treatment_lift_pct - resA.treatment_lift_pct);
  const obs = resB.observer_profile || resA.observer_profile || DEFAULT_OBSERVER_PROFILE;

  let winner = 'tie';
  let verdictTitle = 'Closely Matched Perception Across Shots';
  if (scoreDelta >= 0.2 || (Math.abs(scoreDelta) < 0.2 && neuralDelta > 1.5)) {
    winner = 'B';
    verdictTitle = 'Shot B Unlocks a Stronger First Impression';
  } else if (scoreDelta <= -0.2 || (Math.abs(scoreDelta) < 0.2 && neuralDelta < -1.5)) {
    winner = 'A';
    verdictTitle = 'Shot A Retains the Stronger First Impression';
  }

  const dirSign = winner === 'A' ? -1 : 1;
  const topGain = lifeBenefitDeltas.reduce(
    (best, cur) => (cur.delta * dirSign > best.delta * dirSign ? cur : best),
    lifeBenefitDeltas[0]
  );

  const obsTag = obs.id !== 'typical' ? ` (${obs.short_label} perception)` : '';
  const verdictSummary = `Shot B vs Shot A shifts Impression Rating by ${scoreDelta >= 0 ? '+' : ''}${scoreDelta.toFixed(1)} pts${obsTag} (${resA.halo_tier.label} → ${resB.halo_tier.label}, ${liftDelta >= 0 ? '+' : ''}${liftDelta}% receptivity lift), led by ${topGain.label} (${topGain.delta >= 0 ? '+' : ''}${topGain.delta.toFixed(1)} pts).`;

  const ma = resA.cv_analysis.metrics;
  const mb = resB.cv_analysis.metrics;
  const drivers = [];

  const gazeDiff = mb.gaze_directness - ma.gaze_directness;
  if (Math.abs(gazeDiff) >= 0.08) {
    const better = gazeDiff > 0 ? 'Shot B' : 'Shot A';
    drivers.push({
      category: 'Gaze & Social Rapport',
      title: `${better} locks stronger direct camera eye contact`,
      body: `3D-compensated lens gaze shifted ${Math.round(ma.gaze_directness * 100)}% → ${Math.round(mb.gaze_directness * 100)}% (${ma.gaze_deviation_deg}° → ${mb.gaze_deviation_deg}° off-lens), directly lifting pSTS/TPJ trust engagement.`,
      target_roi: 'pSTS / TPJ · aIns',
      measured: `Expression ${resA.cv_analysis.subscores.expression} → ${resB.cv_analysis.subscores.expression}`,
    });
  }

  const ovhDiff = ma.overhead_shadow_severity - mb.overhead_shadow_severity;
  if (Math.abs(ovhDiff) >= 0.08) {
    const better = ovhDiff > 0 ? 'Shot B' : 'Shot A';
    drivers.push({
      category: 'Lighting & Orbital Clarity',
      title: `${better} eliminates harsh overhead orbital shadows`,
      body: `Orbital shadow severity shifted ${ma.overhead_shadow_severity.toFixed(2)} → ${mb.overhead_shadow_severity.toFixed(2)}, opening the eyes and cutting perceived fatigue.`,
      target_roi: 'FFA / OFA · pSTS / TPJ',
      measured: `Lighting ${resA.cv_analysis.subscores.lighting} → ${resB.cv_analysis.subscores.lighting}`,
    });
  }

  const bgDiff = mb.bg_separation_score - ma.bg_separation_score;
  if (Math.abs(bgDiff) >= 7) {
    const better = bgDiff > 0 ? 'Shot B' : 'Shot A';
    drivers.push({
      category: 'Visual Fluency & Bokeh',
      title: `${better} cuts competing background clutter`,
      body: `Segmented background separation moved ${bgDiff >= 0 ? '+' : ''}${Math.round(bgDiff)} pts (${Math.round(ma.bg_separation_score)} → ${Math.round(mb.bg_separation_score)}, bokeh ${ma.bg_bokeh_ratio.toFixed(1)}× → ${mb.bg_bokeh_ratio.toFixed(1)}×), freeing V1–V4 attention.`,
      target_roi: 'V1–V4 Selectivity · Salience',
      measured: `Bg edge density ${ma.bg_edge_density.toFixed(3)} → ${mb.bg_edge_density.toFixed(3)}`,
    });
  }

  const smileDiff = mb.smile_warmth - ma.smile_warmth;
  if (Math.abs(smileDiff) >= 0.12) {
    const better = smileDiff > 0 ? 'Shot B' : 'Shot A';
    drivers.push({
      category: 'Affective Warmth',
      title: `${better} triggers stronger genuine warmth & lower tension`,
      body: `Smile muscle engagement moved ${Math.round(ma.smile_warmth * 100)}% → ${Math.round(mb.smile_warmth * 100)}%, shifting ventral reward and approachability circuits.`,
      target_roi: 'mOFC · pSTS / TPJ',
      measured: `Warmth/Joy ${Math.round(resA.emotion_map[0].intensity_pct)}% → ${Math.round(resB.emotion_map[0].intensity_pct)}%`,
    });
  }

  if (drivers.length === 0) {
    const better = scoreDelta >= 0 ? 'Shot B' : 'Shot A';
    drivers.push({
      category: 'Ocular & Presentation Polish',
      title: `${better} achieves stronger overall cortical fluency`,
      body: `Ocular clarity (${ma.ocular_clarity_score} → ${mb.ocular_clarity_score}) and framing poise (${resA.cv_analysis.subscores.framing} → ${resB.cv_analysis.subscores.framing}) separate the two shots.`,
      target_roi: 'FFA / OFA · dmPFC',
      measured: `Presentation ${resA.presentation_score} → ${resB.presentation_score}`,
    });
  }

  return {
    winner,
    score_a: resA.score_10,
    score_b: resB.score_10,
    score_delta: scoreDelta,
    halo_tier_a: resA.halo_tier,
    halo_tier_b: resB.halo_tier,
    treatment_lift_delta_pct: liftDelta,
    neural_a: resA.neural_percentile,
    neural_b: resB.neural_percentile,
    neural_delta: neuralDelta,
    cv_delta: cvDelta,
    observer_profile: obs,
    verdict_title: verdictTitle,
    verdict_summary: verdictSummary,
    life_benefit_deltas: lifeBenefitDeltas,
    roi_deltas: roiDeltas,
    emotion_deltas: emotionDeltas,
    delta_vertices: deltaVerts,
    drivers: drivers.slice(0, 4),
    result_a: resA,
    result_b: resB,
  };
}

export async function comparePortraitsLocally(fileA, fileB, meshData, onProgress = null, observerProfileId = 'typical') {
  const resA = await analyzePortraitLocally(
    fileA,
    meshData,
    (p) => {
      if (onProgress) onProgress({ stage: `a_${p.stage}`, progress: Math.round(p.progress * 0.48), message: `Shot A · ${p.message}` });
    },
    observerProfileId
  );
  const resB = await analyzePortraitLocally(
    fileB,
    meshData,
    (p) => {
      if (onProgress) onProgress({ stage: `b_${p.stage}`, progress: 50 + Math.round(p.progress * 0.48), message: `Shot B · ${p.message}` });
    },
    observerProfileId
  );

  if (onProgress) onProgress({ stage: 'done', progress: 100, message: 'Multishot comparison complete.' });
  return buildComparisonFromResults(resA, resB);
}
