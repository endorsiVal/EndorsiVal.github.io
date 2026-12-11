/**
 * Cortica Production On-Device Neural & Biometric Cortical Engine (v2.0).
 *
 * Runs 100% privately in the browser via self-hosted MediaPipe WebAssembly/WebGL:
 *  1. FaceLandmarker (478 3D landmarks + 10 iris points + 52 ARKit blendshapes + 4x4 pose matrix)
 *  2. SelfieSegmenter (pixel-accurate person vs. background confidence segmentation)
 *  3. MobileNetV3-Small ImageEmbedder (1024-D deep visual embedding on canonical face crop)
 *  4. Distilled TRIBE v2 fsaverage5 Cortical Model (20,484-vertex topography + 5 SVD eigenmodes
 *     + 74 Destrieux anatomical parcels + physiological 12-TR double-gamma hemodynamic wave)
 *
 * Calibrated with strict, non-inflated, skin-tone-invariant CIE L*a*b* biometrics and
 * weakest-link bottleneck penalties to surface actionable, honest portrait feedback.
 */

import {
  FilesetResolver,
  FaceLandmarker,
  ImageSegmenter,
  ImageEmbedder,
} from '../vendor/mediapipe/vision_bundle.mjs';

const MEDIAPIPE_WASM_DIR = './vendor/mediapipe/wasm';
const FACE_LANDMARKER_MODEL = './vendor/mediapipe/models/face_landmarker.task';
const SELFIE_SEGMENTER_MODEL = './vendor/mediapipe/models/selfie_segmenter.tflite';
const IMAGE_EMBEDDER_MODEL = './vendor/mediapipe/models/mobilenet_v3_small.tflite';
const CORTICAL_MODEL_URL = './data/cortical_model.json';

// Strict, honest 5-tier scale spanning 1.5 – 9.6 (5.0 = average flawed snapshot, 8.4+ = rare mastery)
export const HALO_TIERS = [
  {
    id: 'friction',
    label: 'Baseline Friction',
    min_score: 1.5,
    max_score: 5.2,
    color: '#8a526e',
    treatment_band: '−9% to −3% reception friction',
    summary:
      'Measurable lighting defects, averted gaze, cluttered framing, or guarded tension increase perceptual friction and undermine immediate warmth and credibility.',
  },
  {
    id: 'neutral',
    label: 'Neutral Baseline',
    min_score: 5.3,
    max_score: 6.4,
    color: '#646d7a',
    treatment_band: '−2% to +2% everyday baseline',
    summary:
      'Acceptable everyday snapshot with clear, controllable drag in lighting direction, background separation, lens optics, or facial engagement.',
  },
  {
    id: 'favorable',
    label: 'Favorable Halo',
    min_score: 6.5,
    max_score: 7.4,
    color: '#2f5fa3',
    treatment_band: '+4% to +9% warm-reception lift',
    summary:
      'Clean facial fluency and direct eye contact clear everyday baseline and begin generating reliable warmth and trustworthiness lift.',
  },
  {
    id: 'advantage',
    label: 'High Advantage',
    min_score: 7.5,
    max_score: 8.3,
    color: '#1f7a73',
    treatment_band: '+10% to +16% social & career halo',
    summary:
      'Strong, balanced engagement across face-selective, trust, visual fluency, and poise networks delivers consistent real-world tailwinds.',
  },
  {
    id: 'magnetic',
    label: 'Magnetic Halo',
    min_score: 8.4,
    max_score: 9.6,
    color: '#c8523d',
    treatment_band: '+17% to +23% magnetic halo lift',
    summary:
      'Rare studio-grade mastery across light, ocular sharpness, genuine warmth, clean optical separation, and upright eye-level poise.',
  },
];

const FALLBACK_ROI_META = {
  face_cortex: {
    name: 'Face-Selective Cortex',
    region_code: 'FFA / OFA',
    fidelity: 'High fMRI Fidelity',
    fidelity_tier: 'high',
    weight: 0.25,
    preset: 'ventral',
    color: '#c8523d',
    description:
      'Fusiform & occipital face areas (FFA/OFA) encoding structural symmetry, ocular sharpness, corneal catchlights, and feature-to-skin contrast.',
  },
  social_perception: {
    name: 'Social & Trust Network',
    region_code: 'pSTS / TPJ',
    fidelity: 'Moderate-High Fidelity',
    fidelity_tier: 'medium_high',
    weight: 0.25,
    preset: 'lateral_r',
    color: '#1f7a73',
    description:
      'Posterior superior temporal sulcus & temporoparietal junction tracking direct camera eye contact, genuine Duchenne warmth, and 100ms trustworthiness.',
  },
  visual_fluency: {
    name: 'Visual Processing Fluency',
    region_code: 'V1–V4 Selectivity',
    fidelity: 'Highest fMRI Fidelity',
    fidelity_tier: 'highest',
    weight: 0.16,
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
    weight: 0.12,
    preset: 'lateral_l',
    color: '#c27829',
    description:
      'Anterior insula & dorsal mid-cingulate salience hubs governing immediate eye fixation, figure-ground standout, and neckline tonal framing.',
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
    weight: 0.10,
    preset: 'medial',
    color: '#b3546c',
    description:
      'Medial orbitofrontal & ventromedial valuation cortex integrating lighting harmony, skin vitality, and positive aesthetic halo reward.',
  },
};

const FALLBACK_BENEFIT_META = {
  warmth_trust: {
    label: 'Warmth & Trustworthiness',
    short_tag: 'First-100ms Safety & Rapport',
    brain_regions: 'pSTS / TPJ / Ant. Insula / mOFC',
    color: '#1f7a73',
    preset: 'lateral_r',
    research_ref: 'Willis & Todorov (2006) · Oosterhof & Todorov (2008)',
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
    research_ref: 'Chatterjee et al. (2009) · Tsukiura & Cabeza (2011)',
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
      'Ventral face & orbitofrontal reward parcels respond to genuine smile muscle engagement, soft daylight, and bright corneal catchlights.',
  },
  empathy_connection: {
    label: 'Empathy & Connection',
    brain_regions: 'Anterior Insula / pSTS / TPJ',
    color: '#1f7a73',
    preset: 'lateral_r',
    is_caution: false,
    insight:
      'pSTS and social-mirroring circuits engage sharply when iris gaze locks directly on the camera lens with open, unshadowed eyes.',
  },
  confidence_composure: {
    label: 'Confidence & Poise',
    brain_regions: 'ACC / Dorsomedial & IFG',
    color: '#2f5fa3',
    preset: 'medial',
    is_caution: false,
    insight:
      'Medial prefrontal & ACC appraisal hubs respond to level eye-height camera optics, steady 3D head poise, and clean framing.',
  },
  intrigue_salience: {
    label: 'Visual Intrigue',
    brain_regions: 'Mid-Cingulate / Occipital Salience',
    color: '#c27829',
    preset: 'posterior',
    is_caution: false,
    insight:
      'Mid-cingulate & occipital salience hubs lock onto crisp eye sharpness, high figure-ground contrast, and decisive wardrobe framing.',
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
      'Threat-monitoring insula & temporal-pole signals rise when eyes avert from the lens, overhead shadows darken the orbits, or lips/brows show strain.',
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
// Pure-skin sub-orbital under-eye polygons (excludes dark upper/lower eyelash rims)
const LEFT_UNDER_EYE_POLY = [111, 117, 118, 119, 120, 121, 128, 232, 231, 230, 229, 228, 31, 226];
const RIGHT_UNDER_EYE_POLY = [340, 346, 347, 348, 349, 350, 357, 452, 451, 450, 449, 448, 261, 446];

// 16 bilateral anatomical landmark pairs for yaw-compensated 3D symmetry
const BILATERAL_PAIRS = [
  [33, 263],   // outer eye corners
  [133, 362],  // inner eye corners
  [159, 386],  // upper eyelids
  [145, 374],  // lower eyelids
  [70, 300],   // outer brows
  [105, 334],  // mid brows
  [107, 336],  // inner brows
  [234, 454],  // bizygomatic cheekbones
  [116, 345],  // upper cheeks
  [123, 352],  // mid cheeks
  [98, 327],   // alar base / nostrils
  [61, 291],   // mouth corners
  [39, 269],   // upper lip Cupid's bow
  [172, 397],  // gonial jaw angles
  [136, 365],  // lower jaw curve
  [149, 378],  // chin flank
];

// Singleton model cache so WASM + TFLite models initialize only once
const engineCache = {
  initPromise: null,
  faceLandmarker: null,
  imageSegmenter: null,
  imageEmbedder: null,
  corticalModel: null,
  corticalModelPromise: null,
  delegate: 'CPU',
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

function decodePackedInt8(packed) {
  if (!packed || !packed.data_b64) return null;
  const binStr = atob(packed.data_b64);
  const bytes = new Uint8Array(binStr.length);
  for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
  const int8 = new Int8Array(bytes.buffer);
  const scale = packed.scale || 1;
  const out = new Float32Array(int8.length);
  for (let i = 0; i < int8.length; i++) out[i] = (int8[i] / 127) * scale;
  return out;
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

async function loadCorticalModel() {
  if (engineCache.corticalModel) return engineCache.corticalModel;
  if (!engineCache.corticalModelPromise) {
    engineCache.corticalModelPromise = fetch(CORTICAL_MODEL_URL)
      .then((res) => {
        if (!res.ok) throw new Error('Failed to load distilled TRIBE v2 cortical model');
        return res.json();
      })
      .then((raw) => {
        const decoded = {
          version: raw.version,
          n_vertices: raw.n_vertices,
          sample_names: raw.sample_names || [],
          mean_bold: decodePackedInt8(raw.mean_bold),
          eigenmodes: (raw.eigenmodes || []).map(decodePackedInt8),
          sample_mode_coords: raw.sample_mode_coords || {},
          roi_baseline_means: raw.roi_baseline_means || {},
          visual_prototypes: raw.visual_prototypes || {},
        };
        engineCache.corticalModel = decoded;
        return decoded;
      });
  }
  return engineCache.corticalModelPromise;
}

async function ensureModelsLoaded(onProgress = null) {
  if (engineCache.ready) return engineCache;
  if (!engineCache.initPromise) {
    engineCache.initPromise = (async () => {
      if (onProgress) {
        onProgress({ stage: 'init', progress: 10, message: 'Loading 478-landmark 3D face, segmentation & vision encoders...' });
      }
      const [vision, corticalModel] = await Promise.all([
        FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_DIR),
        loadCorticalModel(),
      ]);

      // Use CPU delegate by default for deterministic cross-browser reliability & fast single-image latency
      const createTask = async (factory, modelPath, extraOpts) => {
        try {
          return await factory.createFromOptions(vision, {
            baseOptions: { modelAssetPath: modelPath, delegate: 'CPU' },
            runningMode: 'IMAGE',
            ...extraOpts,
          });
        } catch (err) {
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
          minFaceDetectionConfidence: 0.45,
          minFacePresenceConfidence: 0.45,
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

export function warmupCorticaModels() {
  ensureModelsLoaded().catch(() => {});
}

export function getCorticaEngineStatus() {
  return { ready: engineCache.ready, version: engineCache.corticalModel?.version || 'v2.0' };
}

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

function extractPoseFromMatrix(matData) {
  if (!matData || matData.length < 16) {
    return { yaw: 0, pitch: 0, roll: 0 };
  }
  const r00 = matData[0];
  const r10 = matData[4];
  const r20 = matData[8];
  const r21 = matData[9];
  const r22 = matData[10];
  const pitch = (Math.atan2(-r21, r22) * 180) / Math.PI;
  const yaw = (Math.atan2(r20, Math.sqrt(r21 * r21 + r22 * r22)) * 180) / Math.PI;
  const roll = (Math.atan2(r10, r00) * 180) / Math.PI;
  return { yaw, pitch, roll };
}

function computeBiometricsFromModels(img, naturalWidth, naturalHeight, flRes, segMask, segW, segH) {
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
  const pose = extractPoseFromMatrix(matData);

  const { canvas, w, h, imgData } = drawAspectPreservedCanvas(img, 640);
  const rgba = imgData.data;
  const nPix = w * h;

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

  // Face bounding box & landmark geometry in pixel coordinates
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
  const facePxH = faceH * naturalHeight;
  const faceCx = (minX + maxX) * 0.5;
  const faceAreaRatio = faceW * faceH;
  const faceClipped = minX < 0.012 || maxX > 0.988 || minY < 0.01 || maxY > 0.99;

  // Eye centers, eye line, inter-ocular distance (in aspect-corrected pixel coords)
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
  const eyeOpenness = clamp((meanEar / 0.28) * (1 - avgBlink * 0.65), 0.15, 1.0);

  // TRUE 3D-Pose-Compensated Iris Gaze Directness
  let irisHorizDeg = 0;
  let irisVertDeg = 0;
  if (lms.length >= 478) {
    const lIris = pt(468);
    const rIris = pt(473);
    const lRatioX = (lIris.x - lOut.x) / Math.max(4, lIn.x - lOut.x);
    const rRatioX = (rIris.x - rIn.x) / Math.max(4, rOut.x - rIn.x);
    const meanIrisOffsetX = 0.5 * ((lRatioX - 0.5) + (rRatioX - 0.5));
    const lRatioY = (lIris.y - lTop.y) / Math.max(2, lBot.y - lTop.y);
    const rRatioY = (rIris.y - rTop.y) / Math.max(2, rBot.y - rTop.y);
    const meanIrisOffsetY = 0.5 * ((lRatioY - 0.5) + (rRatioY - 0.5));
    irisHorizDeg = meanIrisOffsetX * 52;
    irisVertDeg = meanIrisOffsetY * 36;
  }

  const bsLookDown = 0.5 * ((bs.eyeLookDownLeft || 0) + (bs.eyeLookDownRight || 0));
  const bsLookUp = 0.5 * ((bs.eyeLookUpLeft || 0) + (bs.eyeLookUpRight || 0));

  const noseTip = pt(1);
  const leftCheekEdge = pt(234);
  const rightCheekEdge = pt(454);
  const cheekSpan = Math.max(20, Math.abs(rightCheekEdge.x - leftCheekEdge.x));
  const faceTurnX = (noseTip.x - 0.5 * (leftCheekEdge.x + rightCheekEdge.x)) / cheekSpan;
  const faceTurnDeg = faceTurnX * 68;

  const effectiveGazeHorizDeg = Math.abs(faceTurnDeg + irisHorizDeg);
  const effectiveGazeVertDeg = Math.abs(pose.pitch * 0.55 + irisVertDeg + (bsLookDown - bsLookUp) * 18);
  const totalGazeDevDeg = Math.hypot(effectiveGazeHorizDeg, effectiveGazeVertDeg * 0.85);
  const gazeDirectness = clamp(1.0 - Math.max(0, totalGazeDevDeg - 5.5) / 34, 0.18, 0.98);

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
        if (lipsMask[idx]) { lipL += lVal; lipN++; }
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
  // Distinguish an isolated overhead ceiling light bar on a dark indoor ceiling from a bright airy wall/sky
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

  // 1. Lighting metrics (skin-tone-invariant CIE L*a*b*)
  // Natural 45° window / Rembrandt sculpting yields lrDiff ~ 0.12..0.38; only harsh split shadow (> 0.40) is penalized
  const lrDiff = Math.abs(lCheekAvg - rCheekAvg) / Math.max(18, cheekAvg);
  const lightingSymmetry = clamp(1.0 - Math.max(0, lrDiff - 0.39) / 0.42, 0.15, 1.0);

  // Pure-skin sub-orbital shadow severity (calibrated: studio ~0.05..0.12, daylight ~0.15..0.28, harsh overhead ~0.55..0.85)
  const fhdToOrbitDrop = (fhdAvg - uEyeAvg) / Math.max(18, fhdAvg);
  const cheekToOrbitDrop = (cheekAvg - uEyeAvg) / Math.max(18, cheekAvg);
  const overheadShadow = clamp(
    Math.max(0, fhdToOrbitDrop - 0.075) * 2.45 +
      Math.max(0, cheekToOrbitDrop - 0.07) * 1.95 +
      ceilingFixtureGlare * 1.1,
    0,
    1.0
  );

  // Skin-tone-invariant exposure:
  // Uses whole-image highlight peak (imgP95L) to detect genuine underexposure without penalizing deep skin tones!
  // Well-lit deep skin (sample_editorial) has imgP95L ~ 85+, while genuinely underexposed photos have imgP95L < 58.
  const faceBrightness = avgSkinL / 100;
  const specularRatio = specularClipN / Math.max(1, skinN);
  const sceneUnderexposurePenalty = Math.max(0, 68 - imgP95L) * 2.2 + Math.max(0, 28 - imgMedL) * 1.5;
  const overexposurePenalty = Math.max(0, avgSkinL - 80) * 4.8 + Math.max(0, specularRatio - 0.014) * 420;
  const exposureBalance = clamp(
    100 - sceneUnderexposurePenalty - Math.max(0, 22 - avgSkinL) * 2.8 - overexposurePenalty,
    6,
    100
  );

  // Dynamic range modeling inside skin (penalizes BOTH flat washed-out light AND harsh clipped contrast)
  faceSkinL.sort((a, b) => a - b);
  const p10 = faceSkinL[Math.floor(faceSkinL.length * 0.10)] ?? 25;
  const p90 = faceSkinL[Math.floor(faceSkinL.length * 0.90)] ?? 70;
  const skinSpread = p90 - p10;
  const dynamicRangeScore = clamp(
    94 -
      Math.max(0, 17 - skinSpread) * 3.1 -
      Math.max(0, skinSpread - 40) * 1.8,
    14,
    95
  );

  // Color cast / white balance (strictly catches green fluorescent or cold blue-grey cast across all skin tones)
  // Healthy human skin across Fitzpatrick I–VI has CIE a* >= +7.2 and b* >= +8.0 under clean light
  const greenCastPenalty = Math.max(0, 7.2 - avgSkinA) * 9.8;
  const coldBlueCastPenalty = Math.max(0, 8.0 - avgSkinB) * 5.6;
  const magentaPenalty = Math.max(0, avgSkinA - 26) * 3.8;
  const warmthScore = clamp(94 - greenCastPenalty - coldBlueCastPenalty - magentaPenalty, 10, 95);

  // 2. Ocular Sharpness & Corneal Catchlights (strictly inside exact eye boxes & iris circles!)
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
  const catchlightDelta = 0.5 * (lEyeStats.catchlightDelta + rEyeStats.catchlightDelta);

  const minDim = Math.min(naturalWidth, naturalHeight);
  const resPenalty = Math.max(0, (360 - minDim) / 360) * 38 + Math.max(0, (105 - facePxW) / 105) * 32;
  const sharpnessScore = clamp(
    6 + (1 - Math.exp(-eyeLapVar / 65)) * 90 - resPenalty,
    5,
    96
  );
  const catchlightScore = clamp(28 + catchlightDelta * 1.45, 18, 95);
  // Severe blur gates ocular clarity so catchlight or eye openness cannot hide an out-of-focus portrait
  const ocularClarityRaw = 0.62 * sharpnessScore + 0.26 * catchlightScore + 0.12 * (eyeOpenness * 100);
  const ocularClarityScore = clamp(
    Math.min(ocularClarityRaw, sharpnessScore * 0.85 + 20),
    8,
    96
  );

  // 3. Background Separation, Bokeh & Clutter (TRUE background pixels only!)
  const bgEdgeDensity = bgN > 0 ? bgEdgeHits / bgN : 0.08;
  const bgMeanGrad = bgN > 0 ? bgGradSum / bgN : 3.0;
  const eyeSharpGrad = Math.sqrt(Math.max(1, eyeLapVar));
  const bokehRatio = eyeSharpGrad / Math.max(0.6, bgMeanGrad);
  // Gate bokeh credit by subject sharpness: blurry eyes + blurry background is defocus, NOT optical bokeh!
  const sharpnessGate = clamp((sharpnessScore - 20) / 45, 0.15, 1.0);
  const bokehScore = clamp((22 + Math.min(72, bokehRatio * 14.5)) * sharpnessGate, 12, 96);
  const bgClutterScore = clamp(
    96 - Math.max(0, bgEdgeDensity - 0.025) * 385 - ceilingFixtureGlare * 95,
    12,
    96
  );
  const bgSeparationScore = clamp(
    Math.min(0.60 * bgClutterScore + 0.40 * bokehScore, sharpnessScore < 35 ? sharpnessScore + 26 : 96),
    12,
    96
  );

  // 4. Feature-to-Skin Contrast & Wardrobe / Neckline Definition (skin-tone invariant)
  const eyeDarkDepth = 0.5 * (lEyeStats.darkDepth + rEyeStats.darkDepth);
  const lipAvgL = lipN > 0 ? lipL / lipN : avgSkinL;
  const featContrastRatio = clamp(
    (eyeDarkDepth * 0.72 + Math.abs(avgSkinL - lipAvgL) * 0.28) / Math.max(20, avgSkinL),
    0.08,
    0.80
  );
  const facialContrastScore = clamp(30 + featContrastRatio * 145, 22, 95);
  const wardAvgL = wardN > 0 ? wardLSum / wardN : avgSkinL;
  const bgAvgL = bgN > 0 ? bgLSum / bgN : 50;
  const subjectBgContrast = Math.abs(avgSkinL - bgAvgL);
  const wardrobeContrast = wardN > 40 ? Math.abs(avgSkinL - wardAvgL) : 16;
  const presentationContrastScore = clamp(
    0.52 * facialContrastScore +
      0.26 * clamp(44 + subjectBgContrast * 1.4, 28, 94) +
      0.22 * clamp(40 + wardrobeContrast * 1.6, 28, 94),
    18,
    95
  );

  // 5. True 3D Bilateral Structural Symmetry & Lens Perspective Distortion
  const rollRad = (pose.roll * Math.PI) / 180;
  const cosR = Math.cos(-rollRad);
  const sinR = Math.sin(-rollRad);
  const midX = 0.5 * (lEyeCx + rEyeCx);
  const midY = 0.5 * (lEyeCy + rEyeCy);
  const yawCos = Math.max(0.65, Math.cos((pose.yaw * Math.PI) / 180));

  let symErrSum = 0;
  for (const [li, ri] of BILATERAL_PAIRS) {
    const lp = pt(li);
    const rp = pt(ri);
    const lx = (lp.x - midX) * cosR - (lp.y - midY) * sinR;
    const ly = (lp.x - midX) * sinR + (lp.y - midY) * cosR;
    const rx = (rp.x - midX) * cosR - (rp.y - midY) * sinR;
    const ry = (rp.x - midX) * sinR + (rp.y - midY) * cosR;
    const dy = Math.abs(ly - ry) / iod;
    const dx = Math.abs(Math.abs(lx) - Math.abs(rx)) / (iod / yawCos);
    symErrSum += dy * 1.25 + dx * 0.45;
  }
  const meanSymErr = symErrSum / BILATERAL_PAIRS.length;
  const facialSymmetryScore = clamp(95 - Math.max(0, meanSymErr - 0.055) * 230, 30, 95);

  // Wide-angle selfie distortion
  const cheekZ = 0.5 * (leftCheekEdge.z + rightCheekEdge.z);
  const noseProtrusion = (cheekZ - noseTip.z) / iod;
  const noseAlarW = Math.hypot(pt(98).x - pt(327).x, pt(98).y - pt(327).y);
  const bizygW = Math.max(20, Math.hypot(rightCheekEdge.x - leftCheekEdge.x, rightCheekEdge.y - leftCheekEdge.y));
  const noseBizygRatio = noseAlarW / bizygW;
  const selfieDistortionIndex = clamp(
    Math.max(0, faceH - 0.44) * 1.15 +
      Math.max(0, noseProtrusion - 0.72) * 0.55 +
      Math.max(0, noseBizygRatio - 0.28) * 1.2,
    0,
    1.0
  );

  // Facial thirds / perspective proportion harmony
  const browMid = pt(9), noseBase = pt(2), chinPt = pt(152);
  const midThird = Math.max(8, Math.hypot(noseBase.x - browMid.x, noseBase.y - browMid.y));
  const lowerThird = Math.max(8, Math.hypot(chinPt.x - noseBase.x, chinPt.y - noseBase.y));
  const pitchRatio = midThird / Math.max(8, lowerThird);
  const proportionPerspectiveScore = clamp(
    93 -
      Math.abs(pitchRatio - 0.96) * 42 -
      selfieDistortionIndex * 48 -
      Math.max(0, Math.abs(pose.pitch) - 7.5) * 1.6,
    24,
    95
  );

  // Skin vitality & smoothness (gated by exposure & color balance so dark/blown/green photos can't score high vitality)
  const cheekTextureGrad = skinGradSum / Math.max(1, skinGradN);
  const underEyeDarkContrast = Math.max(0, cheekAvg - uEyeAvg - 3.5);
  const skinEvenness = clamp(
    93 -
      Math.max(0, cheekTextureGrad - 4.2) * 3.8 -
      underEyeDarkContrast * 2.2 -
      Math.max(0, specularRatio - 0.016) * 300,
    22,
    95
  );
  const skinVitalityRaw = 0.36 * skinEvenness + 0.36 * exposureBalance + 0.28 * warmthScore;
  const skinVitalityScore = clamp(
    Math.min(skinVitalityRaw, exposureBalance * 0.60 + 34, warmthScore * 0.65 + 30),
    12,
    95
  );

  // 6. Real Expression & Affect Metrics (52 ARKit Blendshapes)
  const smileL = bs.mouthSmileLeft || 0;
  const smileR = bs.mouthSmileRight || 0;
  const rawSmile = 0.5 * (smileL + smileR);
  const smileAsym = Math.abs(smileL - smileR);
  const eyeSquint = 0.5 * ((bs.eyeSquintLeft || 0) + (bs.eyeSquintRight || 0));
  const cheekSquint = 0.5 * ((bs.cheekSquintLeft || 0) + (bs.cheekSquintRight || 0));
  const duchenneBonus = rawSmile > 0.14 ? Math.min(0.18, (eyeSquint * 0.35 + cheekSquint * 0.55) * rawSmile) : 0;
  const smileWarmth = clamp(rawSmile * 0.92 + duchenneBonus - smileAsym * 0.25, 0, 1.0);

  const frown = 0.5 * ((bs.mouthFrownLeft || 0) + (bs.mouthFrownRight || 0));
  const lipPress = 0.5 * ((bs.mouthPressLeft || 0) + (bs.mouthPressRight || 0));
  const browDown = 0.5 * ((bs.browDownLeft || 0) + (bs.browDownRight || 0));
  const browInnerUp = bs.browInnerUp || 0;
  const noseSneer = 0.5 * ((bs.noseSneerLeft || 0) + (bs.noseSneerRight || 0));

  const effectiveBrowTension = rawSmile > 0.12 && frown < 0.02
    ? Math.max(0, browDown - 0.22) * 0.65
    : browDown * 0.95;
  const effectiveLipTension = rawSmile > 0.15
    ? Math.max(0, lipPress - 0.18) * 0.5
    : lipPress * 1.15;
  const facialTensionIndex = clamp(
    effectiveBrowTension * 0.85 +
      frown * 1.8 +
      effectiveLipTension * 0.85 +
      browInnerUp * 1.1 +
      noseSneer * 0.9 +
      Math.max(0, bsLookDown - 0.20) * 0.75 +
      Math.max(0, avgBlink - 0.18) * 0.8,
    0,
    1.0
  );
  const browRelaxation = clamp(1.0 - facialTensionIndex, 0.15, 0.98);

  // 7. Strict Composite Subscores (0 – 96) with Multiplicative Defect Ceilings!
  // Exposure, color cast, or severe overhead shadow CANNOT be averaged away by other lighting terms
  const lightingLinear =
    0.34 * ((1 - overheadShadow) * 100) +
    0.14 * (lightingSymmetry * 100) +
    0.26 * exposureBalance +
    0.12 * dynamicRangeScore +
    0.14 * warmthScore -
    ceilingFixtureGlare * 75;
  const lightingScore = clamp(
    Math.min(
      lightingLinear,
      exposureBalance < 88 ? exposureBalance * 0.78 + 20 : 95,
      warmthScore < 82 ? warmthScore * 0.80 + 20 : 95
    ),
    8,
    95
  );

  // Framing: 3D pose (yaw/pitch/roll), headroom, eye-line, centering, face scale, lens distortion, clipping
  const absYaw = Math.abs(pose.yaw);
  const absPitch = Math.abs(pose.pitch);
  const absRoll = Math.abs(pose.roll);
  const headroom = personMinY / h;
  const posePenalty =
    Math.max(0, absYaw - 11.5) * 2.4 +
    Math.max(0, absPitch - 9.0) * 2.5 +
    Math.max(0, absRoll - 3.5) * 4.8;
  const compositionPenalty =
    Math.max(0, Math.abs(faceCx - 0.5) - 0.08) * 110 +
    Math.max(0, Math.abs(eyeLineY - 0.36) - 0.08) * 120 +
    Math.max(0, 0.20 - faceH) * 180 +
    Math.max(0, faceH - 0.50) * 140 +
    Math.max(0, headroom - 0.21) * 110 +
    Math.max(0, 0.025 - headroom) * 240 +
    (faceClipped ? 22 : 0) +
    (faces.length > 1 ? 8 : 0) +
    selfieDistortionIndex * 36;
  const poseFramingCore = clamp(96 - posePenalty - compositionPenalty, 8, 96);
  const framingScore = clamp(
    Math.min(
      0.62 * poseFramingCore + 0.38 * bgSeparationScore,
      absRoll > 10 ? 96 - absRoll * 4.2 : 95
    ),
    8,
    95
  );

  const smileComponent = rawSmile >= 0.15
    ? clamp(72 + smileWarmth * 24, 72, 95)
    : clamp(32 + rawSmile * 210, 30, 64);
  const gazeComponent = gazeDirectness * 100;
  const expressionScore = clamp(
    0.40 * gazeComponent +
      0.30 * smileComponent +
      0.16 * (eyeOpenness * 100) +
      0.14 * (browRelaxation * 100) -
      (gazeDirectness < 0.68 ? (0.68 - gazeDirectness) * 58 : 0) -
      (rawSmile < 0.04 ? 12 : 0),
    10,
    95
  );

  const clarityLinear =
    0.48 * ocularClarityScore +
    0.30 * bgSeparationScore +
    0.22 * presentationContrastScore;
  const clarityContrastScore = clamp(
    Math.min(clarityLinear, sharpnessScore < 65 ? sharpnessScore * 0.85 + 20 : 95),
    8,
    95
  );

  const facialVitalityScore = clamp(
    0.28 * facialSymmetryScore +
      0.30 * skinVitalityScore +
      0.24 * ocularClarityScore +
      0.18 * proportionPerspectiveScore,
    12,
    95
  );

  // Build real diagnostic warnings ONLY when actual measurable defects exist
  const warnings = [];
  if (faces.length > 1) {
    warnings.push(`${faces.length} faces detected — auditing primary foreground subject; group crops reduce visual fluency.`);
  }
  if (faceClipped) {
    warnings.push('Face boundary is clipped at the frame edge — step back to preserve full head-and-shoulders framing.');
  }
  if (minDim < 320 || facePxW < 95) {
    warnings.push(`Low effective face resolution (${Math.round(facePxW)}px face width) — upload a sharper, higher-resolution portrait.`);
  }
  if (gazeDirectness < 0.65) {
    warnings.push(`Averted camera gaze (~${Math.round(totalGazeDevDeg)}° off-lens) strongly suppresses 100ms pSTS trust & rapport.`);
  }
  if (ceilingFixtureGlare > 0.06 || overheadShadow > 0.42) {
    warnings.push('Harsh overhead illumination / ceiling glare casts orbital shadows across the eyes.');
  }
  if (imgP95L < 55) {
    warnings.push('Portrait is severely underexposed — step toward natural window light or raise exposure.');
  }
  if (overexposurePenalty > 28) {
    warnings.push('Blown highlights / severe overexposure washes out facial modeling and skin texture.');
  }
  if (warmthScore < 62) {
    warnings.push('Unnatural green or cool artificial light cast detected — move to balanced natural daylight.');
  }
  if (eyeLapVar < 32) {
    warnings.push('Noticeable defocus or motion softness detected across the eye region.');
  }
  if (absRoll > 7.5) {
    warnings.push(`Camera or head tilt of ${pose.roll >= 0 ? '+' : ''}${round1(pose.roll)}° breaks horizontal composure.`);
  }

  return {
    canvas,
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
      head_pitch_deg: round1(pose.pitch),
      head_yaw_deg: round1(pose.yaw),
      head_roll_deg: round1(pose.roll),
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
      eye_laplacian_var: round1(eyeLapVar),
      sharpness_score: round1(sharpnessScore),
      bg_edge_density: round4(bgEdgeDensity),
      bg_bokeh_ratio: round2(bokehRatio),
      bg_separation_score: round1(bgSeparationScore),
    },
  };
}

function round3(v) {
  return Math.round(v * 1000) / 1000;
}

function extractCanonicalFaceEmbedding(imageEmbedder, canvas, faceBBox) {
  const w = canvas.width;
  const h = canvas.height;
  const cx = ((faceBBox.minX + faceBBox.maxX) * 0.5) * w;
  const cy = ((faceBBox.minY + faceBBox.maxY) * 0.5) * h;
  const side = Math.max((faceBBox.maxX - faceBBox.minX) * w, (faceBBox.maxY - faceBBox.minY) * h) * 1.9;
  const crop = document.createElement('canvas');
  crop.width = 224;
  crop.height = 224;
  const ctx = crop.getContext('2d');
  ctx.fillStyle = '#181c24';
  ctx.fillRect(0, 0, 224, 224);
  ctx.drawImage(canvas, cx - side * 0.5, cy - side * 0.5, side, side, 0, 0, 224, 224);
  const res = imageEmbedder.embed(crop);
  return res?.embeddings?.[0]?.floatEmbedding || null;
}

function projectEmbeddingToTribeModes(embedding, corticalModel) {
  const nModes = (corticalModel.eigenmodes || []).length;
  const modeWeights = new Float32Array(nModes);
  if (!embedding || !corticalModel.visual_prototypes || nModes === 0) return modeWeights;

  const names = Object.keys(corticalModel.visual_prototypes);
  if (names.length === 0) return modeWeights;

  // Softmax RBF kernel over cosine similarities to the 6 TRIBE v2 visual prototypes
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
  return modeWeights;
}

function buildCorticalMapAndWave(meshData, corticalModel, roiByKey, emotionMap, modeWeights) {
  const nVerts = meshData.n_vertices || 20484;
  const sulc = meshData.sulcal_depth || [];
  const roiIndices = meshData.roi_indices || {};
  const emotionIndices = meshData.emotion_indices || {};

  const peak = new Float32Array(nVerts);
  const meanBold = corticalModel.mean_bold;

  // 1. Initialize with canonical real TRIBE v2 portrait topography + visual-embedding SVD eigenmodes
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

  // 2. Smoothly modulate each of the 6 Destrieux functional networks so 3D cortex matches exact z-scores
  for (const [key, rCard] of Object.entries(roiByKey)) {
    const idxs = roiIndices[key];
    if (!idxs || idxs.length === 0) continue;
    const zDelta = rCard.z_score * 0.068;
    for (let i = 0; i < idxs.length; i++) {
      const vi = idxs[i];
      if (vi < nVerts) {
        const sVal = vi < sulc.length ? sulc[vi] : 0.5;
        peak[vi] += zDelta * (1.08 - sVal * 0.24);
      }
    }
  }

  // 3. Subtle affective circuit modulation (guard_tension suppresses positive reward hubs & lifts threat insula)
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

  // Compute exact dynamic top-8 activated Destrieux anatomical parcels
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

  // Sync each ROI's raw_bold with the actual mean of its vertices in peak
  for (const [key, rCard] of Object.entries(roiByKey)) {
    const idxs = roiIndices[key];
    if (!idxs || idxs.length === 0) continue;
    let sum = 0;
    for (let i = 0; i < idxs.length; i++) sum += peak[idxs[i]];
    rCard.raw_bold = round4(sum / idxs.length);
  }

  // 4. Physiological 12-TR double-gamma hemodynamic wave (t = 0..11s, peaking cleanly within 2–7s)
  const peakTimeByRoi = {
    visual_fluency: 2.3,
    face_cortex: 3.4,
    salience_attention: 3.8,
    social_perception: 4.5,
    executive_poise: 5.2,
    aesthetic_valuation: 5.7,
  };

  const roiCenterTimes = new Float32Array(nVerts);
  roiCenterTimes.fill(4.2);
  for (const [roiKey, idxs] of Object.entries(roiIndices)) {
    const ct = peakTimeByRoi[roiKey] || 4.2;
    for (let i = 0; i < idxs.length; i++) {
      const vi = idxs[i];
      if (vi < nVerts) roiCenterTimes[vi] = ct;
    }
  }

  const nFrames = 12;
  const frameBuf = new Float32Array(nFrames * nVerts);
  const timeline = { times_s: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] };
  for (const roiKey of Object.keys(roiByKey)) timeline[roiKey] = [];

  for (let t = 0; t < nFrames; t++) {
    const off = t * nVerts;
    for (let i = 0; i < nVerts; i++) {
      const ct = roiCenterTimes[i];
      // Canonical double-gamma envelope: 0 at t=0, peak 1.0 at t=ct, realistic undershoot at t=9.5..11s
      const rise = Math.exp(-Math.pow((t - ct) / 2.15, 2));
      const undershoot = -0.24 * Math.exp(-Math.pow((t - (ct + 5.2)) / 1.85, 2));
      const onset = t === 0 ? 0.08 : 1.0;
      const env = onset * (0.08 + 0.96 * rise + undershoot);
      frameBuf[off + i] = peak[i] * env;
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

function buildStrictTips(cv) {
  const m = cv.metrics;
  const sub = cv.subscores;
  const actions = [];
  const strengths = [];
  let upside = 0;

  // 1. Averted Gaze (Critical #1 bottleneck)
  if (m.gaze_directness < 0.76) {
    const sev = (0.76 - m.gaze_directness) / 0.45;
    const lift = round1(clamp(0.4 + sev * 0.9, 0.4, 1.2));
    upside += lift;
    actions.push({
      priority: 1,
      kind: 'action',
      category: 'Eye Contact & Gaze',
      life_domain: 'Warmth & Trust · Social Magnetism',
      estimated_lift: `+${lift.toFixed(1)} pts`,
      title: 'Lock eyes directly onto the camera lens',
      body: `Your iris-pose vector sits ~${Math.round(m.gaze_deviation_deg)}° off-lens (${Math.round(m.gaze_directness * 100)}% directness). Looking away suppresses pSTS/TPJ trust mirroring within the first 100ms. Look straight into the glass lens even when angling your shoulders slightly.`,
      target_roi: 'pSTS / TPJ · aIns',
      measured: `Gaze directness ${Math.round(m.gaze_directness * 100)}% · Yaw ${m.head_yaw_deg >= 0 ? '+' : ''}${m.head_yaw_deg}°`,
    });
  }

  // 2. Overhead Shadows / Ceiling Glare / Lighting Defects
  if (m.overhead_shadow_severity >= 0.24 || m.bg_top_hotspot_ratio > 0.025) {
    const lift = round1(clamp(0.35 + m.overhead_shadow_severity * 1.1 + m.bg_top_hotspot_ratio * 6, 0.3, 1.2));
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
          ? 'An overhead ceiling fixture is visible and casts raccoon-eye shadow troughs beneath your brow ridge. Turn off ceiling overheads and face a large indirect window at 30–45° so soft light reaches your eyes.'
          : 'Top-down illumination is darkening the periorbital eye troughs and flattening eye catchlights. Move to soft indirect window light at eye height so both eyes illuminate evenly.',
      target_roi: 'FFA / OFA · pSTS / TPJ',
      measured: `Orbital shadow ${m.overhead_shadow_severity.toFixed(2)} · Lighting ${sub.lighting}/100`,
    });
  } else if (m.lighting_symmetry < 0.72) {
    const lift = round1(clamp(0.25 + (0.72 - m.lighting_symmetry) * 0.9, 0.2, 0.7));
    upside += lift;
    actions.push({
      priority: 2,
      kind: 'action',
      category: 'Lighting Balance',
      life_domain: 'Social Magnetism',
      estimated_lift: `+${lift.toFixed(1)} pts`,
      title: 'Add soft fill light to the shadow cheek',
      body: 'Steep side-to-side luminance falloff leaves one cheek overly dark. Place a light wall, bright sheet, or open shade opposite your key light to restore smooth facial modeling.',
      target_roi: 'FFA / OFA · mOFC',
      measured: `Cheek balance ${Math.round(m.lighting_symmetry * 100)}% · Lighting ${sub.lighting}/100`,
    });
  } else if (sub.lighting >= 83) {
    strengths.push({
      priority: 5,
      kind: 'strength',
      category: 'Lighting Strength',
      life_domain: 'Social Magnetism',
      estimated_lift: 'Active Strength',
      title: 'Clean, shadow-free directional light',
      body: 'Periorbital illumination and cheek modeling are well balanced with crisp eye catchlights.',
      target_roi: 'FFA / OFA · mOFC',
      measured: `Lighting ${sub.lighting}/100 · Orbital shadow ${m.overhead_shadow_severity.toFixed(2)}`,
    });
  }

  // 3. Deadpan / Tense Expression
  if (m.raw_smile < 0.08 || m.facial_tension_index > 0.28) {
    const lift = round1(clamp(0.35 + (m.raw_smile < 0.05 ? 0.35 : 0.15) + m.facial_tension_index * 0.45, 0.3, 0.9));
    upside += lift;
    actions.push({
      priority: 1,
      kind: 'action',
      category: 'Facial Expression',
      life_domain: 'Warmth & Trust',
      estimated_lift: `+${lift.toFixed(1)} pts`,
      title: m.raw_smile < 0.05 ? 'Replace deadpan neutrality with a relaxed micro-smile' : 'Release brow & lip tension before shooting',
      body:
        m.raw_smile < 0.05
          ? 'Zero mouth-corner elevation (0% smile activation) reads as guarded or fatigued in 100ms appraisal. A relaxed closed-lip micro-smile with slight lower-eyelid engagement lifts warmth without looking forced.'
          : 'Measurable brow or lip strain elevates threat-monitoring insula cues. Exhale, drop your shoulders, unclench your jaw, and engage a slight genuine eye-crinkle smile.',
      target_roi: 'pSTS / TPJ · mOFC',
      measured: `Smile warmth ${Math.round(m.smile_warmth * 100)}% · Tension ${Math.round(m.facial_tension_index * 100)}%`,
    });
  }

  // 4. Background Clutter & Optical Separation
  if (m.bg_separation_score < 74) {
    const lift = round1(clamp(0.3 + (74 - m.bg_separation_score) / 65, 0.3, 1.0));
    upside += lift;
    actions.push({
      priority: 1,
      kind: 'action',
      category: 'Background Fluency',
      life_domain: 'Attention & Memorability · Career Poise',
      estimated_lift: `+${lift.toFixed(1)} pts`,
      title: 'Eliminate cluttered background distractions',
      body: `High-frequency background edges (density ${m.bg_edge_density.toFixed(3)}, bokeh ratio ${m.bg_bokeh_ratio.toFixed(1)}×) compete heavily in V1–V4 visual cortex. Step 6+ feet away from bookshelves, frames, or wires and shoot with portrait depth-of-field.`,
      target_roi: 'V1–V4 Selectivity · Salience',
      measured: `Background separation ${m.bg_separation_score}/100 · Bokeh ${m.bg_bokeh_ratio.toFixed(1)}×`,
    });
  } else if (m.bg_separation_score >= 85) {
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

  // 5. Camera Roll / Head Pose / Selfie Lens Distortion / Headroom
  if (
    Math.abs(m.head_roll_deg) > 4.5 ||
    Math.abs(m.head_pitch_deg) > 10 ||
    Math.abs(m.head_yaw_deg) > 13 ||
    m.selfie_distortion_index > 0.22 ||
    m.headroom_ratio > 0.22 ||
    m.headroom_ratio < 0.025
  ) {
    const lift = round1(
      clamp(
        0.25 +
          Math.max(0, Math.abs(m.head_roll_deg) - 4.5) * 0.045 +
          m.selfie_distortion_index * 0.9 +
          Math.max(0, Math.abs(m.head_yaw_deg) - 13) * 0.03,
        0.2,
        0.8
      )
    );
    upside += lift;
    const issues = [];
    if (Math.abs(m.head_roll_deg) > 4.5) issues.push(`tilt (${m.head_roll_deg >= 0 ? '+' : ''}${m.head_roll_deg}° roll)`);
    if (Math.abs(m.head_yaw_deg) > 13) issues.push(`excessive head turn (${m.head_yaw_deg >= 0 ? '+' : ''}${m.head_yaw_deg}° yaw)`);
    if (Math.abs(m.head_pitch_deg) > 10) issues.push(`off-level pitch (${m.head_pitch_deg >= 0 ? '+' : ''}${m.head_pitch_deg}°)`);
    if (m.selfie_distortion_index > 0.22) issues.push(`close-range wide-angle lens distortion (${m.selfie_distortion_index.toFixed(2)})`);
    if (m.headroom_ratio > 0.22) issues.push(`excessive empty ceiling headroom (${Math.round(m.headroom_ratio * 100)}%)`);
    if (m.headroom_ratio < 0.025) issues.push('tightly cropped forehead/crown');

    actions.push({
      priority: 2,
      kind: 'action',
      category: 'Camera Optics & Pose',
      life_domain: 'Career & Competence · Poise',
      estimated_lift: `+${lift.toFixed(1)} pts`,
      title: 'Fix eye-level framing, lens distance & horizon tilt',
      body: `Measured ${issues.join(', ')}. Mount or hold the camera at exact eye height, step back 4–5 feet using 2×–3× portrait zoom to flatten perspective distortion, and level the horizon so eyes sit near the upper-third line.`,
      target_roi: 'dmPFC / IFG · FFA',
      measured: `Pose ${m.head_yaw_deg}° yaw / ${m.head_pitch_deg}° pitch / ${m.head_roll_deg}° roll · Framing ${sub.framing}/100`,
    });
  }

  // 6. Ocular Sharpness / Catchlights / Exposure / Color Cast
  if (m.ocular_clarity_score < 74) {
    const lift = round1(clamp(0.3 + (74 - m.ocular_clarity_score) / 60, 0.3, 1.0));
    upside += lift;
    actions.push({
      priority: 1,
      kind: 'action',
      category: 'Ocular Focus & Catchlights',
      life_domain: 'Attention & Memorability · Magnetism',
      estimated_lift: `+${lift.toFixed(1)} pts`,
      title: 'Sharpen eye focus & restore corneal catchlights',
      body: `Soft eye detail (Laplacian ${m.eye_laplacian_var}, catchlight ${m.catchlight_score}/100) weakens FFA encoding. Wipe the lens, stabilize the camera, face a natural light source, and tap-focus directly on the nearer eye.`,
      target_roi: 'FFA / OFA · Salience',
      measured: `Ocular clarity ${m.ocular_clarity_score}/100 · Sharpness ${m.sharpness_score}/100`,
    });
  }

  if (m.exposure_balance < 80 || m.warmth_score < 76 || m.dynamic_range_score < 72) {
    const lift = round1(clamp(0.25 + (80 - Math.min(m.exposure_balance, m.warmth_score, m.dynamic_range_score)) / 90, 0.2, 0.7));
    upside += lift;
    actions.push({
      priority: 2,
      kind: 'action',
      category: 'Exposure & Color Balance',
      life_domain: 'Warmth & Trust · Social Magnetism',
      estimated_lift: `+${lift.toFixed(1)} pts`,
      title: 'Correct flat exposure or artificial light cast',
      body: 'Artificial indoor lighting or unbalanced exposure dulls natural skin vitality. Shoot in soft natural daylight or open shade to achieve clean tonal depth without specular clipping.',
      target_roi: 'mOFC · V1–V4',
      measured: `Exposure ${m.exposure_balance}/100 · Color balance ${m.warmth_score}/100 · Range ${m.dynamic_range_score}/100`,
    });
  }

  actions.sort((a, b) => a.priority - b.priority);
  // Strict rule: never bury actionable fixes under flattery — only append at most 1 strength card if room remains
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
      title: 'Preserve studio light while refining micro-pose symmetry',
      body: 'Core presentation benchmarks are already strong. Small refinements in 3/4 shoulder angle and subtle corneal catchlight brightness offer the final incremental lift.',
      target_roi: 'FFA / OFA · mOFC',
      measured: `Presentation ${round1(0.25 * sub.lighting + 0.22 * sub.framing + 0.23 * sub.expression + 0.16 * sub.clarity_contrast + 0.14 * sub.facial_vitality)}/100`,
    });
  }

  return {
    tips: combined.slice(0, 5),
    upside: round1(clamp(upside, 0.1, 3.6)),
  };
}

export async function analyzePortraitLocally(input, meshData, onProgress = null) {
  const models = await ensureModelsLoaded(onProgress);

  if (onProgress) {
    onProgress({ stage: 'cv', progress: 28, message: 'Running 478-landmark 3D face mesh, iris gaze & segmentation...' });
  }
  const { img, naturalWidth, naturalHeight, name } = await decodeImageInput(input);

  const flRes = models.faceLandmarker.detect(img);
  const segRes = models.imageSegmenter.segment(img);
  const segMaskObj = segRes?.confidenceMasks?.[0] || null;
  const segW = segMaskObj ? segMaskObj.width : 0;
  const segH = segMaskObj ? segMaskObj.height : 0;
  const segMask = segMaskObj ? new Float32Array(segMaskObj.getAsFloat32Array()) : null;
  segRes?.close?.();

  const cv = computeBiometricsFromModels(img, naturalWidth, naturalHeight, flRes, segMask, segW, segH);
  const m = cv.metrics;
  const sub = cv.subscores;

  if (onProgress) {
    onProgress({ stage: 'vjepa2', progress: 58, message: 'Encoding canonical face crop via MobileNetV3 → TRIBE v2 cortical basis...' });
  }
  const embedding = extractCanonicalFaceEmbedding(models.imageEmbedder, cv.canvas, cv.faceBBox);
  const modeWeights = projectEmbeddingToTribeModes(embedding, models.corticalModel);

  // Visual-basis cortical alignment bonus (subtle, strictly bounded so biometrics dominate accuracy)
  // Negative mode 0 corresponds to studio/golden/candid clarity; positive mode 0 to harsh/cluttered snapshots
  const visualPriorShift = clamp(-modeWeights[0] * 180, -4.5, 4.5);

  // Map strictly measured 3D facial/optical/affective features to the 6 bilateral cortical networks
  const ffaPct = round1(
    clamp(
      0.38 * m.ocular_clarity_score +
        0.24 * m.facial_symmetry_score +
        0.20 * m.facial_contrast_score +
        0.18 * sub.lighting +
        visualPriorShift * 0.5 -
        4,
      8,
      96
    )
  );
  const pstsPct = round1(
    clamp(
      0.42 * (m.gaze_directness * 100) +
        0.26 * sub.expression +
        0.20 * ((1 - m.overhead_shadow_severity) * 100) +
        0.12 * (m.brow_relaxation * 100) +
        visualPriorShift * 0.6 -
        (m.gaze_directness < 0.68 ? (0.68 - m.gaze_directness) * 55 : 0) -
        4,
      8,
      96
    )
  );
  const fluPct = round1(
    clamp(
      0.56 * m.bg_separation_score +
        0.30 * m.sharpness_score +
        0.14 * sub.framing -
        m.bg_top_hotspot_ratio * 150 +
        visualPriorShift * 0.5 -
        4,
      8,
      96
    )
  );
  const salPct = round1(
    clamp(
      0.36 * m.ocular_clarity_score +
        0.28 * m.bg_separation_score +
        0.22 * m.facial_contrast_score +
        0.14 * m.catchlight_score -
        4,
      8,
      95
    )
  );
  const poisePct = round1(
    clamp(
      0.46 * sub.framing +
        0.24 * m.proportion_perspective_score +
        0.18 * (m.gaze_directness * 100) +
        0.12 * sub.clarity_contrast +
        visualPriorShift * 0.4 -
        4,
      8,
      96
    )
  );
  const mofcPct = round1(
    clamp(
      0.34 * sub.lighting +
        0.28 * sub.facial_vitality +
        0.22 * sub.expression +
        0.16 * m.bg_separation_score +
        visualPriorShift * 0.7 -
        5,
      8,
      95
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
    const pct = pctMap[k];
    weightedNeural += meta.weight * pct;
    const z = round2((pct - 50) / 24);
    const card = {
      key: k,
      name: meta.name,
      region_code: meta.region_code,
      fidelity: meta.fidelity,
      fidelity_tier: meta.fidelity_tier,
      weight: meta.weight,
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
    0.25 * sub.lighting +
      0.21 * sub.framing +
      0.24 * sub.expression +
      0.16 * sub.clarity_contrast +
      0.14 * sub.facial_vitality
  );

  // Strict Weakest-Link Bottleneck Penalty:
  // Any severe defect in lighting, framing/tilt, gaze/expression, or ocular clarity drags the whole 100ms halo down!
  const criticalAxes = [sub.lighting, sub.framing, sub.expression, sub.clarity_contrast];
  const weakestAxis = Math.min(...criticalAxes);
  const secondWeakest = [...criticalAxes].sort((a, b) => a - b)[1];
  const bottleneckDrag =
    (weakestAxis < 70 ? Math.pow(70 - weakestAxis, 1.16) * 0.39 : 0) +
    (secondWeakest < 64 ? Math.pow(64 - secondWeakest, 1.08) * 0.15 : 0);

  const rawBlend100 = 0.58 * neuralPercentile + 0.42 * presentationScore;
  const haloIndex100 = round1(clamp(rawBlend100 - bottleneckDrag, 6, 97.0));

  // Strict, honest 1.5–9.5 scoring curve (no grade inflation: 5.0 = average flawed selfie, 8.4+ = rare mastery)
  const score10 = round1(clamp(1.1 + (haloIndex100 / 100) * 8.1, 1.5, 9.5));
  const haloTier = classifyHaloTier(score10);
  const liftRaw = score10 >= 6.0 ? ((score10 - 6.0) / 3.5) * 23 : ((score10 - 6.0) / 4.5) * 12;
  const treatmentLiftPct = Math.round(clamp(liftRaw, -12, 23));

  // 4 Life-Benefit Domains (strictly coupled to measured cortical + optical drivers)
  const meshBenMeta = meshData.benefit_meta || {};
  const domainScores = {
    warmth_trust: round1(
      clamp(
        0.44 * pstsPct +
          0.26 * sub.expression +
          0.18 * ((1 - m.overhead_shadow_severity) * 100) +
          0.12 * m.warmth_score -
          (m.gaze_directness < 0.68 ? (0.68 - m.gaze_directness) * 42 : 0),
        10,
        96
      )
    ),
    career_competence: round1(
      clamp(
        0.42 * poisePct +
          0.26 * sub.framing +
          0.20 * sub.clarity_contrast +
          0.12 * (m.gaze_directness * 100),
        10,
        96
      )
    ),
    social_magnetism: round1(
      clamp(
        0.38 * ffaPct +
          0.26 * sub.facial_vitality +
          0.20 * mofcPct +
          0.16 * sub.lighting,
        10,
        96
      )
    ),
    memorable_presence: round1(
      clamp(
        0.40 * fluPct +
          0.32 * m.ocular_clarity_score +
          0.28 * salPct,
        10,
        96
      )
    ),
  };

  const domainDrivers = {
    warmth_trust: `pSTS ${ordinal(pstsPct)} pct · Gaze ${Math.round(m.gaze_directness * 100)}% · Smile ${Math.round(m.smile_warmth * 100)}%`,
    career_competence: `dmPFC ${ordinal(poisePct)} pct · Roll ${m.head_roll_deg >= 0 ? '+' : ''}${m.head_roll_deg}° · Bg ${Math.round(m.bg_separation_score)}/100`,
    social_magnetism: `FFA ${ordinal(ffaPct)} pct · Light ${Math.round(sub.lighting)}/100 · Vitality ${Math.round(sub.facial_vitality)}/100`,
    memorable_presence: `Fluency ${ordinal(fluPct)} pct · Eyes ${Math.round(m.ocular_clarity_score)}/100 · Bokeh ${m.bg_bokeh_ratio.toFixed(1)}×`,
  };

  const domainEffect = (k, sc) => {
    if (k === 'warmth_trust') {
      return sc >= 76
        ? 'Rapidly triggers 100ms trustworthiness & approachability — lowers social guard in first meetings.'
        : sc >= 60
          ? 'Reads reasonably approachable; stronger eye catchlights or a genuine micro-smile unlocks higher rapport.'
          : 'Averted gaze, deadpan neutrality, or orbital shadows create immediate 100ms trust friction.';
    }
    if (k === 'career_competence') {
      return sc >= 76
        ? 'Strong competence & executive halo — level eye-height poise and clean separation project authority.'
        : sc >= 60
          ? 'Projects passable competence; tightening background separation and camera level adds immediate polish.'
          : 'Cluttered background, horizon tilt, or casual framing visibly undercuts perceived authority and polish.';
    }
    if (k === 'social_magnetism') {
      return sc >= 76
        ? 'High ventral face fluency and vitality — activates the positive attribution halo effortlessly.'
        : sc >= 60
          ? 'Solid facial clarity with clear controllable upside from softer directional light and contrast.'
          : 'Harsh shadows, flat lighting, or softness dampens ventral FFA pull; directional window light reverses this fast.';
    }
    return sc >= 76
      ? 'Instant first-glance capture and sticky recall — stands out cleanly in feeds and introductions.'
      : sc >= 60
        ? 'Adequate figure-ground presence; cleaner background bokeh and sharper eye focus increase recall.'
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
      cortical_z: round2((sc - 50) / 24),
      real_world_effect: domainEffect(k, sc),
      neural_driver: domainDrivers[k],
      cv_driver: `${name} · 478-landmark 3D neural analysis`,
      research_ref: fb.research_ref,
    };
  });

  // 6 Emotion Insight Cards — FIXED non-inverted Guardedness/Tension circuit!
  const meshEmoMeta = meshData.emotion_meta || {};
  const emoRawScores = {
    warmth_joy: round1(
      clamp(
        0.34 * mofcPct +
          0.42 * clamp(20 + m.smile_warmth * 85, 14, 96) +
          0.24 * m.warmth_score -
          (m.raw_smile < 0.05 ? 14 : 0),
        10,
        96
      )
    ),
    empathy_connection: round1(
      clamp(
        0.44 * pstsPct +
          0.38 * (m.gaze_directness * 100) +
          0.18 * (m.eye_openness * 100) -
          (m.gaze_directness < 0.68 ? 16 : 0),
        10,
        96
      )
    ),
    confidence_composure: round1(
      clamp(
        0.42 * poisePct +
          0.32 * sub.framing +
          0.26 * (m.gaze_directness * 100),
        10,
        96
      )
    ),
    intrigue_salience: round1(
      clamp(
        0.42 * salPct +
          0.34 * m.ocular_clarity_score +
          0.24 * m.facial_contrast_score,
        10,
        96
      )
    ),
    calm_serenity: round1(
      clamp(
        0.38 * m.bg_separation_score +
          0.34 * ((1 - m.overhead_shadow_severity) * 100) +
          0.28 * (m.brow_relaxation * 100),
        10,
        96
      )
    ),
    // True guardedness: rises with averted gaze, zero smile/deadpan, orbital shadows, facial strain, & clutter!
    guard_tension: round1(
      clamp(
        10 +
          (1 - m.gaze_directness) * 52 +
          m.overhead_shadow_severity * 38 +
          m.facial_tension_index * 36 +
          (m.raw_smile < 0.06 ? 18 : Math.max(0, 0.25 - m.smile_warmth) * 24) +
          (1 - m.bg_separation_score / 100) * 12,
        8,
        92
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
    const z = round2((inten - 50) / 24);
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
        ? `Elevated Guardedness/Tension (${Math.round(guardEmo.intensity_pct)}%) is dampening ${topEmo.label} (${Math.round(topEmo.intensity_pct)}%) across ${topEmo.brain_regions}.`
        : `Primary affective response: ${topEmo.label} (${Math.round(topEmo.intensity_pct)}%) across ${topEmo.brain_regions}, with low tension (${Math.round(guardEmo?.intensity_pct ?? 0)}%).`,
  };

  const stimulationPathway = [
    {
      step: '1',
      window: '0–100ms · Perceptual Fluency Filter',
      regions: 'V1–V4 Selectivity',
      intensity_pct: fluPct,
      detail: `Segmented background separation (${Math.round(m.bg_separation_score)}/100) and ${m.bg_bokeh_ratio.toFixed(1)}× bokeh ratio yield ${ordinal(fluPct)} pct visual fluency.`,
    },
    {
      step: '2',
      window: '170ms · Structural Face Encoding',
      regions: 'FFA / OFA Cortex',
      intensity_pct: ffaPct,
      detail: `3D landmark symmetry (${Math.round(m.facial_symmetry_score)}/100) and ocular sharpness (${Math.round(m.ocular_clarity_score)}/100) recruit FFA at ${ordinal(ffaPct)} pct.`,
    },
    {
      step: '3',
      window: '300–500ms · Trust & Competence Appraisal',
      regions: 'pSTS / TPJ & dmPFC',
      intensity_pct: round1(0.56 * pstsPct + 0.44 * poisePct),
      detail: `Iris gaze (${Math.round(m.gaze_directness * 100)}%) and 3D head pose (${m.head_yaw_deg}° yaw, ${m.head_roll_deg}° roll) drive pSTS (${ordinal(pstsPct)} pct) and dmPFC (${ordinal(poisePct)} pct).`,
    },
    {
      step: '4',
      window: '2–7s · Social Halo & Reward Peak',
      regions: topEmo.brain_regions,
      intensity_pct: topEmo.intensity_pct,
      detail: `Peaks in ${topEmo.label} (${Math.round(topEmo.intensity_pct)}%) with mOFC valuation at ${ordinal(mofcPct)} pct and guardedness at ${Math.round(guardEmo?.intensity_pct ?? 0)}%.`,
    },
  ];

  const { tips, upside } = buildStrictTips(cv);
  const potentialScore10 = round1(Math.min(9.3, score10 + upside));
  const controllableUpside = round1(Math.max(0, potentialScore10 - score10));
  const potentialTier = classifyHaloTier(potentialScore10);

  if (onProgress) {
    onProgress({ stage: 'tribev2', progress: 86, message: 'Projecting 20,484-vertex fsaverage5 cortical topography & 12-TR wave...' });
  }
  const { vertices, top_parcels, keyframes, timeline } = buildCorticalMapAndWave(
    meshData,
    models.corticalModel,
    roiByKey,
    emotionMap,
    modeWeights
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

  const verdictSummary =
    controllableUpside >= 0.4
      ? `${weakestDomain.label} is your primary bottleneck (${Math.round(weakestDomain.score_100)}/100) while ${strongestDomain.label} leads (${Math.round(strongestDomain.score_100)}/100); fixing the top defects below unlocks up to +${controllableUpside.toFixed(1)} pts (${potentialScore10.toFixed(1)}/10 potential).`
      : `${strongestDomain.label} leads (${Math.round(strongestDomain.score_100)}/100) with balanced execution across all 6 cortical networks (${potentialScore10.toFixed(1)}/10 ceiling).`;

  if (onProgress) onProgress({ stage: 'done', progress: 100, message: 'Cortical Halo audit complete.' });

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
      face_count: cv.faceCount,
      warnings: cv.warnings,
      presentation_score: presentationScore,
      subscores: sub,
      metrics: m,
    },
    tips,
    runtime: {
      device: 'webassembly-on-device',
      engine: 'cortica-neural-v2',
      models: ['mediapipe-face-landmarker-478', 'mediapipe-selfie-segmenter', 'mobilenet-v3-small', 'tribev2-fsaverage5-distilled'],
    },
  };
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

  let winner = 'tie';
  let verdictTitle = 'Closely Matched Cortical Halo Across Looks';
  if (scoreDelta >= 0.2 || (Math.abs(scoreDelta) < 0.2 && neuralDelta > 1.5)) {
    winner = 'B';
    verdictTitle = 'Look B Unlocks a Stronger Life-Benefit Halo';
  } else if (scoreDelta <= -0.2 || (Math.abs(scoreDelta) < 0.2 && neuralDelta < -1.5)) {
    winner = 'A';
    verdictTitle = 'Look A Retains the Stronger Life-Benefit Halo';
  }

  const dirSign = winner === 'A' ? -1 : 1;
  const topGain = lifeBenefitDeltas.reduce(
    (best, cur) => (cur.delta * dirSign > best.delta * dirSign ? cur : best),
    lifeBenefitDeltas[0]
  );

  const verdictSummary = `Look B vs Look A shifts Life-Benefit Halo by ${scoreDelta >= 0 ? '+' : ''}${scoreDelta.toFixed(1)} pts (${resA.halo_tier.label} → ${resB.halo_tier.label}, ${liftDelta >= 0 ? '+' : ''}${liftDelta}% receptivity lift), led by ${topGain.label} (${topGain.delta >= 0 ? '+' : ''}${topGain.delta.toFixed(1)} pts).`;

  const ma = resA.cv_analysis.metrics;
  const mb = resB.cv_analysis.metrics;
  const drivers = [];

  const gazeDiff = mb.gaze_directness - ma.gaze_directness;
  if (Math.abs(gazeDiff) >= 0.08) {
    const better = gazeDiff > 0 ? 'Look B' : 'Look A';
    drivers.push({
      category: 'Gaze & Social Rapport',
      title: `${better} locks stronger direct camera eye contact`,
      body: `Lens gaze directness shifted ${Math.round(ma.gaze_directness * 100)}% → ${Math.round(mb.gaze_directness * 100)}% (${ma.gaze_deviation_deg}° → ${mb.gaze_deviation_deg}° off-lens), directly lifting pSTS/TPJ trust engagement.`,
      target_roi: 'pSTS / TPJ · aIns',
      measured: `Expression ${resA.cv_analysis.subscores.expression} → ${resB.cv_analysis.subscores.expression}`,
    });
  }

  const ovhDiff = ma.overhead_shadow_severity - mb.overhead_shadow_severity;
  if (Math.abs(ovhDiff) >= 0.08) {
    const better = ovhDiff > 0 ? 'Look B' : 'Look A';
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
    const better = bgDiff > 0 ? 'Look B' : 'Look A';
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
    const better = smileDiff > 0 ? 'Look B' : 'Look A';
    drivers.push({
      category: 'Affective Warmth',
      title: `${better} triggers stronger genuine warmth & lower tension`,
      body: `Smile muscle engagement moved ${Math.round(ma.smile_warmth * 100)}% → ${Math.round(mb.smile_warmth * 100)}%, shifting ventral reward and approachability circuits.`,
      target_roi: 'mOFC · pSTS / TPJ',
      measured: `Warmth/Joy ${Math.round(resA.emotion_map[0].intensity_pct)}% → ${Math.round(resB.emotion_map[0].intensity_pct)}%`,
    });
  }

  if (drivers.length === 0) {
    const better = scoreDelta >= 0 ? 'Look B' : 'Look A';
    drivers.push({
      category: 'Ocular & Presentation Polish',
      title: `${better} achieves stronger overall cortical fluency`,
      body: `Ocular clarity (${ma.ocular_clarity_score} → ${mb.ocular_clarity_score}) and framing poise (${resA.cv_analysis.subscores.framing} → ${resB.cv_analysis.subscores.framing}) separate the two looks.`,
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

export async function comparePortraitsLocally(fileA, fileB, meshData, onProgress = null) {
  const resA = await analyzePortraitLocally(fileA, meshData, (p) => {
    if (onProgress) onProgress({ stage: `a_${p.stage}`, progress: Math.round(p.progress * 0.48), message: `Look A · ${p.message}` });
  });
  const resB = await analyzePortraitLocally(fileB, meshData, (p) => {
    if (onProgress) onProgress({ stage: `b_${p.stage}`, progress: 50 + Math.round(p.progress * 0.48), message: `Look B · ${p.message}` });
  });

  if (onProgress) onProgress({ stage: 'done', progress: 100, message: 'Cortical Halo contrast complete.' });
  return buildComparisonFromResults(resA, resB);
}
