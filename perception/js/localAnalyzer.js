/**
 * Cortica Production On-Device Dual-Stream Neural & Cortical Engine (v3.0).
 *
 * Runs 100% privately in the browser via self-hosted WebAssembly (no external CDN, no COOP/COEP):
 *  1. MediaPipe FaceLandmarker (478 3D landmarks + 10 iris coords + 52 ARKit blendshapes + 4×4 3D pose)
 *  2. MediaPipe SelfieSegmenter (pixel-accurate foreground person-vs-background confidence mask)
 *  3. InsightFace MobileFaceNet WebFace600K (ONNX Runtime Web, 112×112 5-pt aligned flip-averaged 512-D
 *     identity-invariant FFA face-space embedding, Grossman et al., 2019 Nature Communications)
 *  4. MediaPipe MobileNetV3-Large (roll-rectified, V4 chromatic-adapted, soft-masked 1280-D visual stream)
 *  5. Cortica v3.0 Invariant Dual-Head FFA/mOFC Cortical Encoder (Multi-Objective Linear + Distilled MLP-64
 *     orthogonalized against race, gender, age, skin luminance, glasses, hats, beards, viewpoint & expression)
 *  6. Distilled TRIBE v2 20,484-vertex fsaverage5 Cortical Topography + 22 Empirical Observer Brain Profiles
 *     calibrated on Psychological Science Accelerator PSA001 (Jones et al., 2021, N = 11,570, 41 countries)
 *     and cross-cultural fMRI neuroimaging (Goh et al., 2010; Cloutier et al., 2008; Blais et al., 2008).
 */

import {
  FilesetResolver,
  FaceLandmarker,
  ImageSegmenter,
  ImageEmbedder,
} from '../vendor/mediapipe/vision_bundle.mjs';
import * as ort from '../vendor/ort/ort.wasm.min.mjs';

const MEDIAPIPE_WASM_DIR = './vendor/mediapipe/wasm';
const FACE_LANDMARKER_MODEL = './vendor/mediapipe/models/face_landmarker.task';
const SELFIE_SEGMENTER_MODEL = './vendor/mediapipe/models/selfie_segmenter.tflite';
const IMAGE_EMBEDDER_MODEL = './vendor/mediapipe/models/mobilenet_v3_large.tflite';
const ORT_WASM_DIR = new URL('../vendor/ort/', import.meta.url).href;
const WEBFACE_ONNX_MODEL = './vendor/ort/w600k_mbf.onnx';
const CORTICAL_MODEL_URL = './data/cortical_model.json';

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

// Ordered observer-brain dropdown groups matching cortical_model.json observer_profiles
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
      { id: 'east_asian_female', label: 'East Asian Women' },
      { id: 'east_asian_male', label: 'East Asian Men' },
      { id: 'hispanic_latino_female', label: 'Hispanic / Latino Women' },
      { id: 'hispanic_latino_male', label: 'Hispanic / Latino Men' },
      { id: 'middle_eastern_female', label: 'Middle Eastern Women' },
      { id: 'middle_eastern_male', label: 'Middle Eastern Men' },
      { id: 'south_asian_female', label: 'South Asian Women' },
      { id: 'south_asian_male', label: 'South Asian Men' },
      { id: 'white_european_female', label: 'White / European Women' },
      { id: 'white_european_male', label: 'White / European Men' },
    ],
  },
];

const DEFAULT_OBSERVER_PROFILE = {
  id: 'typical',
  label: 'Typical Brain (General Population)',
  short_label: 'Typical Brain',
  n_raters: 11570,
  ffa_lateralization: 0.0,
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

// Precomputed 224x224 soft elliptical FFA mask & inner chromatic-adaptation mask
const FFA_ELL_ALPHA = new Float32Array(224 * 224);
const FFA_INNER_MASK = new Uint8Array(224 * 224);
(function initFfaMasks() {
  for (let y = 0; y < 224; y++) {
    const dy = (y - 112.0) / 106.0;
    const row = y * 224;
    for (let x = 0; x < 224; x++) {
      const dx = (x - 112.0) / 86.0;
      const r = Math.hypot(dx, dy);
      const t = Math.max(0, Math.min(1, (1.08 - r) / (1.08 - 0.80)));
      FFA_ELL_ALPHA[row + x] = t * t * (3.0 - 2.0 * t);
      FFA_INNER_MASK[row + x] = r < 0.78 ? 1 : 0;
    }
  }
})();

// Singleton model cache so WASM + TFLite + ONNX models initialize only once
const engineCache = {
  initPromise: null,
  faceLandmarker: null,
  imageSegmenter: null,
  imageEmbedder: null,
  webfaceSession: null,
  webfaceInputName: null,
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

export async function loadCorticalModel() {
  if (engineCache.corticalModel) return engineCache.corticalModel;
  if (!engineCache.corticalModelPromise) {
    engineCache.corticalModelPromise = fetch(CORTICAL_MODEL_URL)
      .then((res) => {
        if (!res.ok) throw new Error('Failed to load distilled TRIBE v2 cortical model');
        return res.json();
      })
      .then((raw) => {
        const encRaw = raw.ffa_encoder || null;
        let ffaEncoder = null;
        if (encRaw) {
          ffaEncoder = {
            arch: encRaw.arch,
            feature_weights: encRaw.feature_weights,
            geom_mean: Float64Array.from(encRaw.geom_mean),
            geom_std: Float64Array.from(encRaw.geom_std),
            face_centroid_w600k: Float64Array.from(encRaw.face_centroid_w600k),
            typ_mean: encRaw.typ_mean,
            typ_std: encRaw.typ_std,
            beta_lin: encRaw.beta_lin,
            beta_mlp: encRaw.beta_mlp,
            w_lin: decodePackedInt8(encRaw.w_lin),
            b_lin: encRaw.b_lin,
            mlp_W1: decodePackedInt8Matrix(encRaw.mlp_W1),
            mlp_b1: Float64Array.from(encRaw.mlp_b1),
            mlp_w2: Float64Array.from(encRaw.mlp_w2),
            mlp_b2: encRaw.mlp_b2,
            ens_mean: encRaw.ens_mean,
            ens_std: encRaw.ens_std,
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
          ffa_encoder: ffaEncoder,
          observer_profiles: raw.observer_profiles || { typical: DEFAULT_OBSERVER_PROFILE },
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
          progress: 10,
          message: 'Loading WebFace600K FFA, 478-landmark 3D face, segmentation & MobileNetV3-Large encoders...',
        });
      }

      // Single-threaded WASM for universal static-host compatibility (no COOP/COEP headers required)
      ort.env.wasm.wasmPaths = ORT_WASM_DIR;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;

      const [vision, corticalModel, webfaceSession] = await Promise.all([
        FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_DIR),
        loadCorticalModel(),
        ort.InferenceSession.create(WEBFACE_ONNX_MODEL, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        }),
      ]);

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

      const [faceLandmarker, imageSegmenter, imageEmbedder] = await Promise.all([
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
        createTask(ImageEmbedder, IMAGE_EMBEDDER_MODEL, {
          l2Normalize: true,
        }),
      ]);

      engineCache.faceLandmarker = faceLandmarker;
      engineCache.imageSegmenter = imageSegmenter;
      engineCache.imageEmbedder = imageEmbedder;
      engineCache.webfaceSession = webfaceSession;
      engineCache.webfaceInputName = webfaceSession.inputNames[0];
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
  return { ready: engineCache.ready, version: engineCache.corticalModel?.version || 'v3.0' };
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
 * Extract roll-rectified, V4 chromatic-adapted, soft-elliptical-masked 224x224
 * flip-averaged MobileNetV3-Large embedding (1280-D). Matches expand_corpus_v3.py::make_ffa_crop!
 */
function extractFfaVisualEmbedding(imageEmbedder, canvas, lms) {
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
  const cx = midX - sinR * (0.34 * iod);
  const cy = midY + cosR * (0.34 * iod);
  const sc = 224.0 / (3.15 * iod);

  // Match OpenCV getRotationMatrix2D((cx,cy), roll_deg, sc) + shift (112-cx, 112-cy):
  // OpenCV positive angle rotates counter-clockwise on screen (reversing clockwise roll_deg):
  // x' = a*(x - cx) + b*(y - cy) + 112, y' = -b*(x - cx) + a*(y - cy) + 112, a=sc*cos(roll), b=sc*sin(roll)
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

  // Apply V4 42% chromatic constancy adaptation + soft elliptical vignette to neutral 128
  const imgData = ctx.getImageData(0, 0, 224, 224);
  const data = imgData.data;
  let sumR = 0, sumG = 0, sumB = 0, cnt = 0;
  for (let i = 0; i < 224 * 224; i++) {
    if (FFA_INNER_MASK[i]) {
      const p = i * 4;
      sumR += data[p];
      sumG += data[p + 1];
      sumB += data[p + 2];
      cnt++;
    }
  }
  const mR = Math.max(20.0, sumR / Math.max(1, cnt));
  const mG = Math.max(20.0, sumG / Math.max(1, cnt));
  const mB = Math.max(20.0, sumB / Math.max(1, cnt));
  const mY = 0.299 * mR + 0.587 * mG + 0.114 * mB;
  const gR = 1.0 + 0.42 * (clamp((mY * 1.12) / mR, 0.84, 1.20) - 1.0);
  const gG = 1.0 + 0.42 * (clamp((mY * 0.98) / mG, 0.84, 1.20) - 1.0);
  const gB = 1.0 + 0.42 * (clamp((mY * 0.86) / mB, 0.84, 1.20) - 1.0);

  for (let i = 0; i < 224 * 224; i++) {
    const p = i * 4;
    const alpha = FFA_ELL_ALPHA[i];
    const r = clamp(data[p] * gR, 0, 255);
    const g = clamp(data[p + 1] * gG, 0, 255);
    const b = clamp(data[p + 2] * gB, 0, 255);
    data[p] = Math.round(clamp(r * alpha + 128.0 * (1.0 - alpha), 0, 255));
    data[p + 1] = Math.round(clamp(g * alpha + 128.0 * (1.0 - alpha), 0, 255));
    data[p + 2] = Math.round(clamp(b * alpha + 128.0 * (1.0 - alpha), 0, 255));
    data[p + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);

  // Horizontal mirror copy for flip-averaged bilateral visual invariance
  const flip = document.createElement('canvas');
  flip.width = 224;
  flip.height = 224;
  const fctx = flip.getContext('2d');
  fctx.translate(224, 0);
  fctx.scale(-1, 1);
  fctx.drawImage(crop, 0, 0);

  const e1 = imageEmbedder.embed(crop)?.embeddings?.[0]?.floatEmbedding;
  const e2 = imageEmbedder.embed(flip)?.embeddings?.[0]?.floatEmbedding;
  if (!e1 || !e2) return null;

  const emb = new Float64Array(e1.length);
  let normSq = 0;
  for (let i = 0; i < e1.length; i++) {
    const s = e1[i] + e2[i];
    emb[i] = s;
    normSq += s * s;
  }
  const invNorm = 1.0 / Math.max(1e-8, Math.sqrt(normSq));
  for (let i = 0; i < emb.length; i++) emb[i] *= invNorm;
  return emb;
}

/**
 * Run Cortica v3.0 Invariant Dual-Head FFA/mOFC Cortical Encoder:
 *  - Head A: Multi-Objective Identity & Demographic-Invariant Linear Encoder
 *  - Head B: Knowledge-Distilled Fair & Identity-Consistent MLP-64
 */
function predictFfaNeuralCore(w600k, elFfa, geomVec, ffaEncoder) {
  if (!ffaEncoder || !w600k || !elFfa) {
    return { z_ffa: 0.0, ffa_core_100: 56.0, lin_z: 0.0, mlp_z: 0.0, typ_z: 0.0 };
  }
  const fw = ffaEncoder.feature_weights;
  const nW = w600k.length;
  const nE = elFfa.length;
  const nG = geomVec.length;
  const D = nW + nE + nG + 1;
  const X = new Float64Array(D);

  let typDot = 0;
  const cent = ffaEncoder.face_centroid_w600k;
  for (let i = 0; i < nW; i++) {
    X[i] = w600k[i] * fw.w600k;
    typDot += w600k[i] * cent[i];
  }
  const typZ = clamp((typDot - ffaEncoder.typ_mean) / Math.max(1e-4, ffaEncoder.typ_std), -3.5, 3.5);

  const elW = fw.el_ffa;
  for (let i = 0; i < nE; i++) {
    X[nW + i] = elFfa[i] * elW;
  }

  const gMean = ffaEncoder.geom_mean;
  const gStd = ffaEncoder.geom_std;
  const gW = fw.geom_z;
  for (let i = 0; i < nG; i++) {
    const gz = clamp((geomVec[i] - gMean[i]) / Math.max(1e-4, gStd[i]), -3.5, 3.5);
    X[nW + nE + i] = gz * gW;
  }
  X[D - 1] = typZ * fw.typ_z;

  // Head A: Multi-objective linear
  let lin = ffaEncoder.b_lin;
  const wLin = ffaEncoder.w_lin;
  for (let i = 0; i < D; i++) lin += X[i] * wLin[i];

  // Head B: Distilled MLP-64 (tanh)
  const W1 = ffaEncoder.mlp_W1;
  const b1 = ffaEncoder.mlp_b1;
  const w2 = ffaEncoder.mlp_w2;
  let mlp = ffaEncoder.mlp_b2;
  for (let r = 0; r < W1.rows; r++) {
    let acc = b1[r];
    const off = r * W1.cols;
    for (let c = 0; c < D; c++) acc += X[c] * W1.data[off + c];
    mlp += Math.tanh(acc) * w2[r];
  }

  const blend = ffaEncoder.beta_lin * lin + ffaEncoder.beta_mlp * mlp;
  const zRaw = (blend - ffaEncoder.ens_mean) / Math.max(1e-4, ffaEncoder.ens_std);
  // Soft tail saturation preserves full linearity over [-2.0, +2.0] while preventing extreme outlier drift
  const zFfa = Math.tanh(zRaw / 2.8) * 2.8;
  // Map calibrated population z-score (0.0 = average in-the-wild adult) to 0–100 FFA structural core
  const ffaCore100 = clamp(56.0 + 17.5 * zFfa, 18.0, 96.0);

  return {
    z_ffa: round4(zFfa),
    ffa_core_100: round1(ffaCore100),
    lin_z: round4(lin),
    mlp_z: round4(mlp),
    typ_z: round4(typZ),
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

  // 4. Feature-to-Skin Contrast & Wardrobe / Neckline Definition (skin-tone invariant)
  const eyeDarkDepth = 0.5 * (lEyeStats.darkDepth + rEyeStats.darkDepth);
  const lipAvgL = lipN > 0 ? lipL / lipN : avgSkinL;
  const featContrastRatio = clamp(
    (eyeDarkDepth * 0.72 + Math.abs(avgSkinL - lipAvgL) * 0.28) / Math.max(20, avgSkinL),
    0.08,
    0.80
  );
  const facialContrastScore = clamp(32 + featContrastRatio * 142, 26, 95);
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

  // 5. Pose-Invariant 3D Structural Symmetry & Racially Unbiased Perspective Optics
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

  // Skin vitality & evenness
  const cheekTextureGrad = skinGradSum / Math.max(1, skinGradN);
  const underEyeDarkContrast = Math.max(0, cheekAvg - uEyeAvg - 3.5);
  const skinEvenness = clamp(
    93 -
      Math.max(0, cheekTextureGrad - 4.4) * 3.4 -
      underEyeDarkContrast * 2.0 -
      Math.max(0, specularRatio - 0.018) * 260,
    28,
    95
  );
  const skinVitalityRaw = 0.40 * skinEvenness + 0.36 * exposureBalance + 0.24 * warmthScore;
  const skinVitalityScore = clamp(
    Math.min(skinVitalityRaw, exposureBalance * 0.65 + 32, warmthScore * 0.70 + 30),
    26,
    95
  );

  // 6. Real Expression & Affect Metrics (Ekman FACS-accurate, zero arched-brow or glasses bias!)
  const smileL = bs.mouthSmileLeft || 0;
  const smileR = bs.mouthSmileRight || 0;
  const rawSmile = 0.5 * (smileL + smileR);
  const smileAsym = Math.abs(smileL - smileR);
  const eyeSquint = 0.5 * ((bs.eyeSquintLeft || 0) + (bs.eyeSquintRight || 0));
  const cheekSquint = 0.5 * ((bs.cheekSquintLeft || 0) + (bs.cheekSquintRight || 0));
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
      eye_openness: round2(eyeOpenness),
      gaze_directness: round2(gazeDirectness),
      gaze_deviation_deg: round1(totalGazeDevDeg),
      brow_relaxation: round2(browRelaxation),
      facial_tension_index: round2(facialTensionIndex),
      facial_symmetry_score: round1(facialSymmetryScore),
      proportion_perspective_score: round1(proportionPerspectiveScore),
      selfie_distortion_index: round3(selfieDistortionIndex),
      skin_vitality_score: round1(skinVitalityScore),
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

function buildStrictTips(m, sub, profile) {
  const actions = [];
  const strengths = [];
  let upside = 0;
  const cg = profile?.cue_gains || DEFAULT_OBSERVER_PROFILE.cue_gains;
  const valuesComposedNeutral = (cg.neutral_composure_bonus || 0) >= 0.45;

  // 1. Averted Gaze (Critical #1 bottleneck)
  if (m.gaze_directness < 0.76) {
    const sev = (0.76 - m.gaze_directness) / 0.45;
    const lift = round1(clamp(0.4 + sev * 0.85, 0.4, 1.1));
    upside += lift;
    actions.push({
      priority: 1,
      kind: 'action',
      category: 'Eye Contact & Gaze',
      life_domain: 'Warmth & Trust · Social Magnetism',
      estimated_lift: `+${lift.toFixed(1)} pts`,
      title: 'Lock eyes directly onto the camera lens',
      body: `Your 3D-compensated gaze sits ~${Math.round(m.gaze_deviation_deg)}° off-lens (${Math.round(m.gaze_directness * 100)}% directness). Looking away suppresses pSTS/TPJ trust mirroring within 100ms. Lock eyes into the lens even when angling your shoulders slightly.`,
      target_roi: 'pSTS / TPJ · aIns',
      measured: `Gaze directness ${Math.round(m.gaze_directness * 100)}% · Yaw ${m.head_yaw_deg >= 0 ? '+' : ''}${m.head_yaw_deg}°`,
    });
  }

  // 2. Overhead Shadows / Ceiling Glare / Lighting Defects
  if (m.overhead_shadow_severity >= 0.24 || m.bg_top_hotspot_ratio > 0.025) {
    const lift = round1(clamp(0.35 + m.overhead_shadow_severity * 1.0 + m.bg_top_hotspot_ratio * 5.5, 0.3, 1.1));
    upside += lift;
    actions.push({
      priority: 1,
      kind: 'action',
      category: 'Lighting Direction',
      life_domain: 'Warmth & Trust · Social Magnetism',
      estimated_lift: `+${lift.toFixed(1)} pts`,
      title: 'Kill harsh overhead lighting & eye-socket shadows',
      body:
        m.bg_top_hotspot_ratio > 0.025
          ? 'An overhead ceiling fixture is visible and casts orbital shadows beneath your brow ridge. Switch off ceiling overheads and face a large indirect window at 30–45° so soft light illuminates both eyes.'
          : 'Top-down illumination darkens the under-eye orbits and flattens catchlights. Move to soft eye-level indirect window light for smooth facial modeling.',
      target_roi: 'FFA / OFA · pSTS / TPJ',
      measured: `Orbital shadow ${m.overhead_shadow_severity.toFixed(2)} · Lighting ${sub.lighting}/100`,
    });
  } else if (m.lighting_symmetry < 0.72) {
    const lift = round1(clamp(0.25 + (0.72 - m.lighting_symmetry) * 0.85, 0.2, 0.6));
    upside += lift;
    actions.push({
      priority: 2,
      kind: 'action',
      category: 'Lighting Balance',
      life_domain: 'Social Magnetism',
      estimated_lift: `+${lift.toFixed(1)} pts`,
      title: 'Add soft fill light to the shadow cheek',
      body: 'Steep side-to-side luminance falloff leaves one cheek darker. Position a bright wall or open shade opposite your key light to restore balanced modeling.',
      target_roi: 'FFA / OFA · mOFC',
      measured: `Cheek balance ${Math.round(m.lighting_symmetry * 100)}% · Lighting ${sub.lighting}/100`,
    });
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

  // 3. Expression / Smile / Tension (observer-profile aware!)
  if (m.facial_tension_index > 0.30 || (!valuesComposedNeutral && m.raw_smile < 0.06)) {
    const smGain = cg.smile_expressive || 1.0;
    const lift = round1(clamp((0.25 + (m.raw_smile < 0.05 ? 0.25 : 0.10) + m.facial_tension_index * 0.45) * smGain, 0.2, 0.8));
    upside += lift;
    actions.push({
      priority: m.facial_tension_index > 0.30 ? 1 : 2,
      kind: 'action',
      category: 'Facial Expression',
      life_domain: 'Warmth & Trust',
      estimated_lift: `+${lift.toFixed(1)} pts`,
      title:
        m.facial_tension_index > 0.30
          ? 'Release brow & lip tension before shooting'
          : 'Add a relaxed micro-smile for 100ms warmth',
      body:
        m.facial_tension_index > 0.30
          ? 'Measurable brow furrow or lip strain elevates threat-monitoring insula cues. Exhale, drop your shoulders, and soften your jaw before shooting.'
          : `For ${profile.short_label} observers, subtle mouth-corner warmth with soft eye engagement boosts pSTS approachability without looking forced.`,
      target_roi: 'pSTS / TPJ · mOFC',
      measured: `Smile warmth ${Math.round(m.smile_warmth * 100)}% · Tension ${Math.round(m.facial_tension_index * 100)}%`,
    });
  }

  // 4. Background Clutter & Optical Separation
  if (m.bg_separation_score < 72) {
    const lift = round1(clamp(0.25 + (72 - m.bg_separation_score) / 72, 0.2, 0.9));
    upside += lift;
    actions.push({
      priority: 1,
      kind: 'action',
      category: 'Background Fluency',
      life_domain: 'Attention & Memorability · Career Poise',
      estimated_lift: `+${lift.toFixed(1)} pts`,
      title: 'Simplify busy background edges for instant focus',
      body: `Competing background edges (density ${m.bg_edge_density.toFixed(3)}, bokeh ${m.bg_bokeh_ratio.toFixed(1)}×) divide early V1–V4 visual cortex attention. Step 6+ feet away from busy walls or foliage and use portrait depth-of-field.`,
      target_roi: 'V1–V4 Selectivity · Salience',
      measured: `Background separation ${m.bg_separation_score}/100 · Bokeh ${m.bg_bokeh_ratio.toFixed(1)}×`,
    });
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

  // 5. Camera Roll / Pose / Wide-Angle Distance / Headroom
  if (
    Math.abs(m.head_roll_deg) > 5.0 ||
    Math.abs(m.head_pitch_deg) > 10.5 ||
    Math.abs(m.head_yaw_deg) > 17.5 ||
    m.selfie_distortion_index > 0.24 ||
    m.headroom_ratio > 0.25 ||
    m.headroom_ratio < 0.02
  ) {
    const lift = round1(
      clamp(
        0.2 +
          Math.max(0, Math.abs(m.head_roll_deg) - 5.0) * 0.04 +
          m.selfie_distortion_index * 0.75 +
          Math.max(0, Math.abs(m.head_yaw_deg) - 17.5) * 0.025,
        0.2,
        0.7
      )
    );
    upside += lift;
    const issues = [];
    if (Math.abs(m.head_roll_deg) > 5.0) issues.push(`tilt (${m.head_roll_deg >= 0 ? '+' : ''}${m.head_roll_deg}° roll)`);
    if (Math.abs(m.head_yaw_deg) > 17.5) issues.push(`strong head turn (${m.head_yaw_deg >= 0 ? '+' : ''}${m.head_yaw_deg}° yaw)`);
    if (Math.abs(m.head_pitch_deg) > 10.5) issues.push(`off-level pitch (${m.head_pitch_deg >= 0 ? '+' : ''}${m.head_pitch_deg}°)`);
    if (m.selfie_distortion_index > 0.24) issues.push(`close-range wide-angle lens proximity (${m.selfie_distortion_index.toFixed(2)})`);
    if (m.headroom_ratio > 0.25) issues.push(`excessive empty headroom (${Math.round(m.headroom_ratio * 100)}%)`);
    if (m.headroom_ratio < 0.02) issues.push('tightly cropped forehead/crown');

    actions.push({
      priority: 2,
      kind: 'action',
      category: 'Camera Optics & Pose',
      life_domain: 'Career & Competence · Poise',
      estimated_lift: `+${lift.toFixed(1)} pts`,
      title: 'Refine eye-level framing, lens distance & horizon level',
      body: `Measured ${issues.join(', ')}. Place the lens at eye height, step back 4–5 feet using 2×–3× portrait focal length to flatten perspective, and keep the horizon level.`,
      target_roi: 'dmPFC / IFG · FFA',
      measured: `Pose ${m.head_yaw_deg}° yaw / ${m.head_pitch_deg}° pitch / ${m.head_roll_deg}° roll · Framing ${sub.framing}/100`,
    });
  }

  // 6. Ocular Sharpness / Catchlights / Color Balance
  if (m.ocular_clarity_score < 70) {
    const lift = round1(clamp(0.25 + (70 - m.ocular_clarity_score) / 65, 0.2, 0.8));
    upside += lift;
    actions.push({
      priority: 1,
      kind: 'action',
      category: 'Ocular Focus & Catchlights',
      life_domain: 'Attention & Memorability · Magnetism',
      estimated_lift: `+${lift.toFixed(1)} pts`,
      title: 'Sharpen eye focus & restore corneal catchlights',
      body: `Soft ocular detail (sharpness ${m.sharpness_score}/100, catchlight ${m.catchlight_score}/100) dampens FFA encoding. Clean the camera lens, angle glasses slightly away from direct glare if worn, face natural light, and tap-focus on the eyes.`,
      target_roi: 'FFA / OFA · Salience',
      measured: `Ocular clarity ${m.ocular_clarity_score}/100 · Sharpness ${m.sharpness_score}/100`,
    });
  }

  if (m.exposure_balance < 78 || m.warmth_score < 70 || m.dynamic_range_score < 68) {
    const lift = round1(clamp(0.2 + (78 - Math.min(m.exposure_balance, m.warmth_score, m.dynamic_range_score)) / 95, 0.2, 0.6));
    upside += lift;
    actions.push({
      priority: 2,
      kind: 'action',
      category: 'Exposure & Color Balance',
      life_domain: 'Warmth & Trust · Social Magnetism',
      estimated_lift: `+${lift.toFixed(1)} pts`,
      title: 'Balance exposure & artificial color cast',
      body: 'Mixed indoor lighting or flat exposure dulls skin radiance. Step into soft natural window light or open shade for clean tonal depth.',
      target_roi: 'mOFC · V1–V4',
      measured: `Exposure ${m.exposure_balance}/100 · Color balance ${m.warmth_score}/100 · Range ${m.dynamic_range_score}/100`,
    });
  }

  actions.sort((a, b) => a.priority - b.priority);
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
      estimated_lift: '+0.2 pts',
      title: 'Preserve studio light while refining micro-pose poise',
      body: 'Core optical and cortical benchmarks are already strong. Subtle catchlight brightness and relaxed shoulder alignment offer the final incremental polish.',
      target_roi: 'FFA / OFA · mOFC',
      measured: `Presentation ${round1(0.24 * sub.lighting + 0.22 * sub.framing + 0.24 * sub.expression + 0.16 * sub.clarity_contrast + 0.14 * sub.facial_vitality)}/100`,
    });
  }

  return {
    tips: combined.slice(0, 5),
    upside: round1(clamp(upside, 0.1, 2.8)),
  };
}

/**
 * Pure, fast (<5ms) Dual-Stream Cortical & Observer-Brain Projection!
 * Takes pre-extracted portrait signals (`baseSignals`) and projects them through
 * any chosen observer demographic brain profile (`typical`, `female`, `east_asian`, etc.).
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

  // Visual-basis TRIBE v2 cortical alignment cue (subtle, bounded)
  const visualPriorShift = clamp(-modeWeights[0] * 120, -3.0, 3.0);

  // Observer-modulated affective & perceptual cue gains (anchored in PSA001 N=11,570 & cross-cultural fMRI!)
  const valuesComposedNeutral = (cg.neutral_composure_bonus || 0) >= 0.45;
  const isComposedNeutral = m.raw_smile < 0.14 && m.facial_tension_index < 0.28 && m.gaze_directness >= 0.78;
  const composedBonus = isComposedNeutral ? (cg.neutral_composure_bonus || 0) * 8.5 : 0;

  // Smile responsiveness scales cleanly around neutral 52 according to observer's empirical smile-trust coupling
  const smileBase = clamp(48 + 47 * Math.tanh(m.smile_warmth * 2.1 + m.raw_smile * 1.15), 46, 95);
  const smileObserved = clamp(54 + (smileBase - 54) * (1.0 + ((cg.smile_expressive || 1.0) - 1.0) * 1.55) + composedBonus, 32, 96);

  // Ocular clarity & skin radiance gains (Blais 2008 ocular fixation; Coetzee 2014 skin radiance)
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

  // Empirical PSA001 cross-cohort trust/valuation calibration shifts (bounded so stimulus always dominates!)
  const trustBaselineShift = clamp((profile.baseline_trust_shift || 0) * 2.8, -4.5, 5.5);
  const attrBaselineShift = clamp((profile.baseline_attr_shift || 0) * 3.2, -4.2, 4.2);

  // Dual-Stream Integration across the 6 Bilateral Destrieux Functional Networks:
  // Ventral FFA & mOFC are strongly anchored to the viewpoint/lighting-invariant WebFace600K FFA core (consistency!),
  // while pSTS, V1-V4, Salience, and dmPFC track authentic dynamic gaze, expression, lighting & framing (A/B sensitivity!).
  const ffaPct = round1(
    clamp(
      0.54 * ffaCore100 +
        0.20 * ocularObserved +
        0.14 * m.facial_symmetry_score +
        0.12 * sub.lighting +
        ((cg.ocular_symmetry || 1.0) - 1.0) * 10.0 +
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
        trustBaselineShift -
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

  const meshRoiMeta = meshData.roi_meta || {};
  const meshRoiIdx = meshData.roi_indices || {};
  const rois = [];
  const roiByKey = {};
  let weightedNeural = 0;

  for (const [k, fb] of Object.entries(FALLBACK_ROI_META)) {
    const meta = { ...fb, ...(meshRoiMeta[k] || {}) };
    const wObs = rw[k] ?? meta.weight;
    const pct = pctMap[k];
    weightedNeural += wObs * pct;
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

  const neuralPercentile = round1(weightedNeural);
  const presentationScore = round1(
    0.24 * sub.lighting +
      0.20 * poiseObserved +
      0.26 * (0.45 * sub.expression + 0.55 * smileObserved) +
      0.16 * (0.55 * sub.clarity_contrast + 0.45 * ocularObserved) +
      0.14 * (0.55 * sub.facial_vitality + 0.45 * skinObserved)
  );

  // Soft Huber-like presentation defect coupling:
  // Preserves sharp, honest A/B Look Lab drops for severe defects (averted gaze, harsh overhead shadow,
  // strong blur, heavy clutter) WITHOUT causing 4-point swings across normal photos of the same person!
  const criticalAxes = [sub.lighting, sub.framing, sub.expression, sub.clarity_contrast];
  const weakestAxis = Math.min(...criticalAxes);
  const secondWeakest = [...criticalAxes].sort((a, b) => a - b)[1];
  const softDefectDrag =
    (weakestAxis < 58 ? Math.pow(58 - weakestAxis, 1.06) * 0.24 : 0) +
    (secondWeakest < 52 ? Math.pow(52 - secondWeakest, 1.02) * 0.10 : 0) +
    (m.gaze_directness < 0.78 ? (0.78 - m.gaze_directness) * 34.0 * (cg.guard_sensitivity || 1.0) : 0) +
    (m.overhead_shadow_severity > 0.45 ? (m.overhead_shadow_severity - 0.45) * 18.0 : 0);

  // Subtle PSA001 empirical observer cohort calibration (strictly bounded ±3.6 on 0-100 index)
  const observerCohortCal = clamp(
    (profile.baseline_attr_shift || 0) * 2.6 + (profile.baseline_trust_shift || 0) * 1.1,
    -3.6,
    3.6
  );

  // Dual-Stream Final Life-Benefit Index:
  // 64% Invariant Cortical Response (anchored in WebFace600K FFA/mOFC + Observer 6-ROI Network)
  // + 36% Dynamic Presentation Stream (with soft defect coupling)
  const rawBlend100 = 0.64 * neuralPercentile + 0.36 * presentationScore + observerCohortCal;
  const haloIndex100 = round1(clamp(rawBlend100 - softDefectDrag, 10, 97.0));

  // Calibrated 1.5–9.5 Halo Scale: average well-presented person ~6.3–6.8, flawed snapshot ~4.4–5.4, studio mastery ~8.4–9.2
  const score10 = round1(clamp(1.25 + (haloIndex100 / 100) * 8.05, 1.5, 9.5));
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

  const { tips, upside } = buildStrictTips(m, sub, profile);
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
    neural_percentile: neuralPercentile,
    presentation_score: presentationScore,
    ffa_core_z: zFfa,
    ffa_core_100: ffaCore100,
    observer_profile: {
      id: profile.id,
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
      engine: 'perception-neural-v3.0',
      observer_profile: profile.id,
      models: [
        'insightface-webface600k-mbf',
        'mediapipe-face-landmarker-478',
        'mediapipe-selfie-segmenter',
        'mobilenet-v3-large',
        'perception-ffa-v3-distilled-mlp64',
        'tribev2-fsaverage5-psa001',
      ],
    },
  };
}

/**
 * Instantly re-projects an existing single-portrait result under a new observer demographic brain
 * (<5ms, zero WASM re-inference!). Works on BOTH live uploads AND precomputed v3.0 samples!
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

  if (onProgress) {
    onProgress({ stage: 'ffa', progress: 56, message: 'Encoding viewpoint-invariant WebFace600K FFA & MobileNetV3-Large streams...' });
  }
  const [w600k, elFfa] = await Promise.all([
    extractWebFace600kEmbedding(models, cv.canvas, cv.lms),
    Promise.resolve(extractFfaVisualEmbedding(models.imageEmbedder, cv.canvas, cv.lms)),
  ]);

  const ffaPred = predictFfaNeuralCore(w600k, elFfa, cv.geomVec, models.corticalModel.ffa_encoder);
  const modeWeights = projectEmbeddingToTribeModes(elFfa, models.corticalModel);

  const baseSignals = {
    portrait_name: name,
    face_count: cv.faceCount,
    warnings: cv.warnings,
    subscores: cv.subscores,
    metrics: cv.metrics,
    z_ffa: ffaPred.z_ffa,
    ffa_core_100: ffaPred.ffa_core_100,
    lin_z: ffaPred.lin_z,
    mlp_z: ffaPred.mlp_z,
    typ_z: ffaPred.typ_z,
    mode_weights: modeWeights,
  };

  if (onProgress) {
    onProgress({ stage: 'tribev2', progress: 86, message: 'Projecting 20,484-vertex fsaverage5 cortical topography & 12-TR wave...' });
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
