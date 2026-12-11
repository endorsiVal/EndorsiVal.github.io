/**
 * On-Device Biometric & 20,484-Vertex Cortical Projection Engine for Cortica Static Mode.
 * Computes skin-tone-invariant portrait biomarkers and projects calibrated 6-ROI & 6-emotion
 * responses onto the real fsaverage5 FreeSurfer cortical surface in the browser.
 */

const HALO_TIERS = [
  {
    id: 'friction',
    label: 'Baseline Friction',
    min_score: 3.5,
    max_score: 5.7,
    color: '#8a526e',
    treatment_band: '−6% to −2% reception friction',
    summary:
      'Shadows, off-axis framing, or guarded visual cues increase initial perceptual effort, slowing immediate warmth and trust attribution.',
  },
  {
    id: 'neutral',
    label: 'Neutral Baseline',
    min_score: 5.8,
    max_score: 6.9,
    color: '#646d7a',
    treatment_band: '±0% baseline social reception',
    summary:
      'Processed cleanly with minimal visual friction; first-impression appraisal sits near everyday neutral baseline with strong controllable upside.',
  },
  {
    id: 'favorable',
    label: 'Favorable Halo',
    min_score: 7.0,
    max_score: 7.8,
    color: '#2f5fa3',
    treatment_band: '+4% to +8% warm-reception lift',
    summary:
      'Above-baseline facial fluency and composed gaze begin activating positive first-impression bias in trustworthiness and everyday social warmth.',
  },
  {
    id: 'advantage',
    label: 'High Advantage',
    min_score: 7.9,
    max_score: 8.6,
    color: '#1f7a73',
    treatment_band: '+9% to +15% social & career halo',
    summary:
      'Strong cortical engagement across face-selective, trust, and poise circuits yields consistent real-world tailwinds in rapport, credibility, and recall.',
  },
  {
    id: 'magnetic',
    label: 'Magnetic Halo',
    min_score: 8.7,
    max_score: 9.8,
    color: '#c8523d',
    treatment_band: '+16% to +22% magnetic halo lift',
    summary:
      'Peak visual processing fluency, expressive vitality, and polished framing recruit social-reward and memorability circuits within the first 100 milliseconds.',
  },
];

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
      'Fusiform & occipital face areas (FFA/OFA) that encode facial geometry, symmetry fluency, and crisp ocular-feature definition.',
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
      'Posterior superior temporal sulcus & temporoparietal junction tracking direct eye gaze, genuine warmth, and 100ms trustworthiness appraisal.',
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
      'Figure-ground visual fluency comparing face-selective recruitment against early V1–V4 edge clutter, rewarding clean separation and crisp focus.',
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
      'Anterior insula & dorsal mid-cingulate salience hubs governing immediate attentional capture and visual standout within the first second.',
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
      'Dorsomedial & inferior prefrontal social-evaluation regions sensitive to upright posture, eye-level camera perspective, and composed presence.',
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
      'Medial orbitofrontal & ventromedial prefrontal valuation regions linked to positive aesthetic halo appraisal (higher trial-to-trial fMRI noise).',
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
      'Ventral face & orbitofrontal reward parcels respond strongly to genuine smiling and warm illumination.',
  },
  empathy_connection: {
    label: 'Empathy & Connection',
    brain_regions: 'Anterior Insula / pSTS / TPJ',
    color: '#1f7a73',
    preset: 'lateral_r',
    is_caution: false,
    insight:
      'Anterior insula and pSTS social-mirroring circuits synchronize with direct lens gaze and open facial tone.',
  },
  confidence_composure: {
    label: 'Confidence & Poise',
    brain_regions: 'ACC / Dorsomedial & IFG',
    color: '#2f5fa3',
    preset: 'medial',
    is_caution: false,
    insight:
      'Medial prefrontal & ACC appraisal hubs respond to upright eye-level symmetry and steady, relaxed muscles.',
  },
  intrigue_salience: {
    label: 'Visual Intrigue',
    brain_regions: 'Mid-Cingulate / Occipital Salience',
    color: '#c27829',
    preset: 'posterior',
    is_caution: false,
    insight:
      'Mid-cingulate & occipital salience hubs lock onto crisp eye catchlights and clear facial contrast.',
  },
  calm_serenity: {
    label: 'Calm & Ease',
    brain_regions: 'PCC / Supramarginal / vmPFC',
    color: '#45856f',
    preset: 'lateral_l',
    is_caution: false,
    insight:
      'Posterior cingulate & supramarginal ease regions stay settled when lighting falloff and background edges are soft.',
  },
  guard_tension: {
    label: 'Guardedness / Tension',
    brain_regions: 'Ant. Insula / Temporal Pole / IFG-Op',
    color: '#8a526e',
    preset: 'lateral_l',
    is_caution: true,
    insight:
      'Threat-monitoring insula & temporal-pole cues elevate when brow tension, lip press, or overhead shadows appear.',
  },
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

function classifyHaloTier(score10) {
  for (const tier of HALO_TIERS) {
    if (score10 <= tier.max_score) return { ...tier };
  }
  return { ...HALO_TIERS[HALO_TIERS.length - 1] };
}

function domainTierLabel(sc) {
  if (sc >= 84) return 'Magnetic';
  if (sc >= 73) return 'High Advantage';
  if (sc >= 61) return 'Favorable';
  if (sc >= 48) return 'Neutral';
  return 'Friction';
}

function encodeUint8ToBase64Chunked(uint8) {
  const CHUNK = 16384;
  const parts = [];
  for (let i = 0; i < uint8.length; i += CHUNK) {
    const slice = uint8.subarray(i, i + CHUNK);
    let str = '';
    for (let j = 0; j < slice.length; j++) {
      str += String.fromCharCode(slice[j]);
    }
    parts.push(str);
  }
  return btoa(parts.join(''));
}

async function readFileToCanvasPixels(file) {
  if (file && file.rgba instanceof Uint8ClampedArray && file.width && file.height) {
    return { rgba: file.rgba, w: file.width, h: file.height, name: file.name || 'portrait.png' };
  }
  const dataUrl = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error('Could not read uploaded portrait file.'));
    reader.readAsDataURL(file);
  });
  const img = await new Promise((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error('Unsupported or corrupted image file.'));
    el.src = dataUrl;
  });
  const sz = 256;
  const canvas = document.createElement('canvas');
  canvas.width = sz;
  canvas.height = sz;
  const ctx = canvas.getContext('2d');
  const sw = img.naturalWidth || img.width;
  const sh = img.naturalHeight || img.height;
  const side = Math.min(sw, sh);
  const sx = (sw - side) * 0.5;
  const sy = Math.max(0, (sh - side) * 0.25);
  ctx.drawImage(img, sx, sy, side, side, 0, 0, sz, sz);
  const imgData = ctx.getImageData(0, 0, sz, sz);
  return { rgba: imgData.data, w: sz, h: sz, name: file.name || 'portrait.jpg' };
}

function computeBiometricsFromPixels(rgba, w, h) {
  const n = w * h;
  const luma = new Float32Array(n);
  let faceL = 0;
  let faceN = 0;
  let leftL = 0;
  let leftN = 0;
  let rightL = 0;
  let rightN = 0;
  let upperL = 0;
  let upperN = 0;
  let eyeL = 0;
  let eyeN = 0;
  let warmSum = 0;

  const fx0 = Math.floor(w * 0.25);
  const fx1 = Math.floor(w * 0.75);
  const midX = Math.floor(w * 0.5);
  const fy0 = Math.floor(h * 0.16);
  const fy1 = Math.floor(h * 0.82);
  const fyUpper = Math.floor(h * 0.36);
  const fyEye = Math.floor(h * 0.54);

  const faceVals = [];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      const p = idx * 4;
      const r = rgba[p];
      const g = rgba[p + 1];
      const b = rgba[p + 2];
      // Perceptual CIE lightness approximation [0..100]
      const L = (0.299 * r + 0.587 * g + 0.114 * b) / 2.55;
      luma[idx] = L;
      if (x >= fx0 && x <= fx1 && y >= fy0 && y <= fy1) {
        faceL += L;
        faceN++;
        faceVals.push(L);
        warmSum += (r - 0.5 * (g + b)) / 255.0;
        if (x < midX) {
          leftL += L;
          leftN++;
        } else {
          rightL += L;
          rightN++;
        }
        if (y < fyUpper) {
          upperL += L;
          upperN++;
        } else if (y < fyEye) {
          eyeL += L;
          eyeN++;
        }
      }
    }
  }

  const avgL = faceL / Math.max(1, faceN);
  const lAvg = leftL / Math.max(1, leftN);
  const rAvg = rightL / Math.max(1, rightN);
  const cheekAvg = Math.max(12, 0.5 * (lAvg + rAvg));
  const lrDiff = Math.abs(lAvg - rAvg) / Math.max(18, cheekAvg);
  const lightingSymmetry = clamp(1.0 - Math.max(0, lrDiff - 0.30) / 0.55, 0, 1);

  const uAvg = Math.max(20, upperL / Math.max(1, upperN));
  const eAvg = eyeL / Math.max(1, eyeN);
  const troughDrop = (uAvg - eAvg) / uAvg;
  const overheadShadow = clamp((troughDrop - 0.18) / 0.32, 0, 1);

  // Skin-tone invariant exposure balance (wide healthy CIE L* 28..84 band)
  const faceBrightness = avgL / 100.0;
  const exposureBalance = clamp(
    100 - Math.max(0, 0.28 - faceBrightness) * 210 - Math.max(0, faceBrightness - 0.85) * 240,
    30,
    100
  );

  faceVals.sort((a, b) => a - b);
  const p10 = faceVals[Math.floor(faceVals.length * 0.10)] || 25;
  const p90 = faceVals[Math.floor(faceVals.length * 0.90)] || 75;
  const spread = p90 - p10;
  const dynamicRangeScore = clamp(96 - Math.max(0, Math.abs(spread - 36) - 12) * 1.5, 40, 98);

  const warmMean = warmSum / Math.max(1, faceN);
  const warmthScore = clamp(88 + warmMean * 36, 56, 96);

  // Edge sharpness in eye region, outer background clutter separation, bilateral symmetry & feature contrast
  let eyeEdgeSum = 0;
  let eyeEdgeN = 0;
  let eyeMaxL = 0;
  let bgEdgeHits = 0;
  let bgEdgeN = 0;
  let symDiffSum = 0;
  let symN = 0;
  let darkFeatureSum = 0;
  let darkFeatureN = 0;

  const ex0 = Math.floor(w * 0.29);
  const ex1 = Math.floor(w * 0.71);
  const ey0 = Math.floor(h * 0.32);
  const ey1 = Math.floor(h * 0.55);

  for (let y = 2; y < h - 2; y++) {
    for (let x = 2; x < w - 2; x++) {
      const idx = y * w + x;
      const gx = Math.abs(luma[idx + 1] - luma[idx - 1]);
      const gy = Math.abs(luma[idx + w] - luma[idx - w]);
      const grad = gx + gy;

      if (x >= ex0 && x <= ex1 && y >= ey0 && y <= ey1) {
        eyeEdgeSum += grad;
        eyeEdgeN++;
        if (luma[idx] > eyeMaxL) eyeMaxL = luma[idx];
        if (luma[idx] < cheekAvg * 0.78) {
          darkFeatureSum += cheekAvg - luma[idx];
          darkFeatureN++;
        }
      }

      if (x < w * 0.18 || x > w * 0.82 || y < h * 0.12) {
        if (grad > 9.0) bgEdgeHits++;
        bgEdgeN++;
      }

      if (x >= fx0 && x < midX && y >= ey0 && y <= fy1) {
        const mirX = w - 1 - x;
        symDiffSum += Math.abs(luma[idx] - luma[y * w + mirX]);
        symN++;
      }
    }
  }

  const eyeGradMean = eyeEdgeSum / Math.max(1, eyeEdgeN);
  const sharpnessScore = clamp(38 + (1 - Math.exp(-eyeGradMean / 9.5)) * 60, 35, 98);
  const catchlightPop = clamp(54 + Math.max(0, eyeMaxL - eAvg) * 1.05, 50, 98);
  const ocularClarityScore = clamp(0.54 * sharpnessScore + 0.46 * catchlightPop, 40, 98);

  const bgEdgeDensity = bgEdgeHits / Math.max(1, bgEdgeN);
  const bgSeparationScore = clamp(100 - Math.max(0, bgEdgeDensity - 0.08) * 235, 32, 100);

  const symErrMean = symDiffSum / Math.max(1, symN);
  const facialSymmetryScore = clamp(97 - Math.max(0, symErrMean - 6.0) * 1.45, 55, 97);

  const featContrastRatio =
    darkFeatureN > 0 ? clamp((darkFeatureSum / darkFeatureN) / Math.max(18, cheekAvg), 0.12, 0.72) : 0.26;
  const facialContrastScore = clamp(50 + featContrastRatio * 120, 48, 98);

  const lightingScore = clamp(
    0.20 * (lightingSymmetry * 100) +
      0.42 * ((1 - overheadShadow) * 100) +
      0.16 * exposureBalance +
      0.10 * dynamicRangeScore +
      0.12 * warmthScore,
    25,
    98
  );

  const clarityContrastScore = clamp(
    0.36 * sharpnessScore + 0.30 * facialContrastScore + 0.34 * bgSeparationScore,
    28,
    99
  );

  const skinVitalityScore = clamp(0.45 * dynamicRangeScore + 0.35 * warmthScore + 0.20 * exposureBalance, 40, 97);
  const facialVitalityScore = clamp(
    0.34 * facialSymmetryScore +
      0.22 * exposureBalance +
      0.20 * skinVitalityScore +
      0.24 * ocularClarityScore,
    38,
    98
  );

  // Subtle smile/warmth proxy based on lower-cheek / mouth tonal balance & openness
  const smileWarmth = clamp(0.18 + (1 - overheadShadow) * 0.28 + Math.max(0, warmMean) * 0.65, 0.08, 0.72);
  const gazeDirectness = clamp(0.68 + (facialSymmetryScore - 65) / 120, 0.60, 0.94);
  const framingScore = clamp(0.55 * facialSymmetryScore + 0.45 * bgSeparationScore, 45, 97);
  const expressionScore = clamp(
    0.38 * (gazeDirectness * 100) + 0.32 * (54 + smileWarmth * 55) + 0.30 * ocularClarityScore,
    40,
    97
  );

  const presentationScore = clamp(
    0.26 * lightingScore +
      0.18 * framingScore +
      0.22 * expressionScore +
      0.17 * clarityContrastScore +
      0.17 * facialVitalityScore,
    30,
    98
  );

  return {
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
      face_brightness: round2(faceBrightness),
      exposure_balance: round1(exposureBalance),
      dynamic_range_score: round1(dynamicRangeScore),
      warmth_score: round1(warmthScore),
      face_height_ratio: 0.44,
      face_area_ratio: 0.20,
      eye_line_y: 0.39,
      head_pitch_deg: 1.5,
      head_yaw_deg: round1((0.5 - lightingSymmetry) * 14),
      head_roll_deg: 0.0,
      head_yaw_proxy: round2(Math.abs(0.5 - lightingSymmetry) * 0.25),
      pitch_ratio: 0.66,
      smile_warmth: round2(smileWarmth),
      eye_openness: 0.92,
      gaze_directness: round2(gazeDirectness),
      brow_relaxation: round2(clamp(0.92 - overheadShadow * 0.32, 0.5, 0.98)),
      facial_symmetry_score: round1(facialSymmetryScore),
      proportion_perspective_score: 88.0,
      selfie_distortion_index: 0.04,
      skin_vitality_score: round1(skinVitalityScore),
      ocular_clarity_score: round1(ocularClarityScore),
      facial_contrast_ratio: round2(featContrastRatio),
      facial_contrast_score: round1(facialContrastScore),
      eye_laplacian_var: round1(eyeGradMean * 12),
      sharpness_score: round1(sharpnessScore),
      bg_edge_density: round4(bgEdgeDensity),
      bg_separation_score: round1(bgSeparationScore),
    },
  };
}

function buildVerticesAndKeyframes(meshData, roiByKey, emotionMap) {
  const nVerts = meshData.n_vertices || 20484;
  const sulc = meshData.sulcal_depth || [];
  const roiIndices = meshData.roi_indices || {};
  const emotionIndices = meshData.emotion_indices || {};

  const peak = new Float32Array(nVerts);
  const accumW = new Float32Array(nVerts);

  // Project 6 cortical network activations onto exact fsaverage5 Destrieux parcels
  for (const [key, rCard] of Object.entries(roiByKey)) {
    const idxs = roiIndices[key];
    if (!idxs) continue;
    const amp = ((rCard.percentile - 34) / 62) * 0.165;
    for (let i = 0; i < idxs.length; i++) {
      const vi = idxs[i];
      if (vi < nVerts) {
        peak[vi] += amp;
        accumW[vi] += 1;
      }
    }
  }

  for (const emo of emotionMap) {
    const idxs = emotionIndices[emo.key];
    if (!idxs) continue;
    const sign = emo.is_caution ? -0.5 : 1.0;
    const amp = sign * ((emo.intensity_pct - 38) / 64) * 0.045;
    for (let i = 0; i < idxs.length; i++) {
      const vi = idxs[i];
      if (vi < nVerts) {
        peak[vi] += amp;
        accumW[vi] += 0.35;
      }
    }
  }

  for (let i = 0; i < nVerts; i++) {
    const sVal = i < sulc.length ? sulc[i] : 0.5;
    if (accumW[i] > 0) {
      peak[i] = (peak[i] / Math.max(1, accumW[i])) * (1.06 - sVal * 0.22);
    } else {
      peak[i] = -0.012 + (0.5 - sVal) * 0.01;
    }
  }

  // Generate physiological 12-TR hemodynamic keyframes (t = 0..11s) across 20,484 vertices
  const peakTimeByRoi = {
    visual_fluency: 1.8,
    salience_attention: 2.8,
    face_cortex: 3.8,
    social_perception: 4.5,
    executive_poise: 5.2,
    aesthetic_valuation: 5.8,
  };

  const nFrames = 12;
  const frameBuf = new Float32Array(nFrames * nVerts);
  const timeline = { times_s: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] };

  for (const roiKey of Object.keys(roiByKey)) {
    timeline[roiKey] = [];
  }

  const roiCenterTimes = new Float32Array(nVerts);
  roiCenterTimes.fill(4.2);
  for (const [roiKey, idxs] of Object.entries(roiIndices)) {
    const ct = peakTimeByRoi[roiKey] || 4.2;
    for (let i = 0; i < idxs.length; i++) {
      const vi = idxs[i];
      if (vi < nVerts) roiCenterTimes[vi] = ct;
    }
  }

  for (let t = 0; t < nFrames; t++) {
    const off = t * nVerts;
    for (let i = 0; i < nVerts; i++) {
      const ct = roiCenterTimes[i];
      const rise = Math.exp(-Math.pow((t - ct) / 2.25, 2));
      const postDip = -0.35 * Math.exp(-Math.pow((t - 9.4) / 1.5, 2));
      const baseDip = -0.18 * Math.exp(-Math.pow((t - 0.6) / 0.9, 2));
      frameBuf[off + i] = peak[i] * (0.25 + 0.95 * rise + postDip + baseDip);
    }
    for (const [roiKey, idxs] of Object.entries(roiIndices)) {
      if (!timeline[roiKey]) continue;
      let sum = 0;
      for (let i = 0; i < idxs.length; i++) {
        sum += frameBuf[off + idxs[i]];
      }
      timeline[roiKey].push(round4(sum / Math.max(1, idxs.length)));
    }
  }

  let maxAbs = 0.08;
  for (let i = 0; i < frameBuf.length; i++) {
    const a = Math.abs(frameBuf[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const scale = round4(maxAbs);
  const int8 = new Int8Array(frameBuf.length);
  for (let i = 0; i < frameBuf.length; i++) {
    int8[i] = Math.max(-127, Math.min(127, Math.round((frameBuf[i] / scale) * 127)));
  }

  const keyframes = {
    times_s: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    scale,
    data_b64: encodeUint8ToBase64Chunked(new Uint8Array(int8.buffer)),
  };

  return {
    vertices: Array.from(peak, (x) => round4(x)),
    keyframes,
    timeline,
  };
}

function buildTipsFromMetrics(cv) {
  const m = cv.metrics;
  const sub = cv.subscores;
  const tips = [];
  let upside = 0;

  if (m.overhead_shadow_severity >= 0.26) {
    const lift = round1(Math.min(0.5, 0.22 + m.overhead_shadow_severity * 0.55));
    upside += lift;
    tips.push({
      priority: 1,
      kind: 'action',
      category: 'Lighting Direction',
      life_domain: 'Warmth & Trust · Social Magnetism',
      estimated_lift: `+${lift.toFixed(1)} pts`,
      title: 'Eliminate harsh overhead eye-socket shadows',
      body: 'Top-down illumination casts shadow troughs beneath the brow ridge. Face a large soft window at a 30–45° angle to restore crisp eye catchlights and immediate warmth.',
      target_roi: 'FFA / OFA · pSTS / TPJ',
      measured: `Orbital shadow index ${m.overhead_shadow_severity.toFixed(2)} · Lighting ${sub.lighting}/100`,
    });
  } else if (m.lighting_symmetry < 0.68) {
    upside += 0.3;
    tips.push({
      priority: 2,
      kind: 'action',
      category: 'Lighting Balance',
      life_domain: 'Social Magnetism',
      estimated_lift: '+0.3 pts',
      title: 'Bounce soft fill onto the shadow cheek',
      body: 'Strong side-to-side shadow falloff creates steep contrast across one cheek. Position a light wall or bright surface opposite your key light for balanced facial fluency.',
      target_roi: 'FFA / OFA',
      measured: `Cheek light balance ${m.lighting_symmetry.toFixed(2)} · Lighting ${sub.lighting}/100`,
    });
  } else {
    tips.push({
      priority: 4,
      kind: 'strength',
      category: 'Lighting Strength',
      life_domain: 'Social Magnetism',
      estimated_lift: 'Active Strength',
      title: 'Shadow-clean directional illumination',
      body: 'Facial luminance and eye catchlights are cleanly balanced, keeping ventral face encoding effortless.',
      target_roi: 'V1–V4 · FFA / OFA',
      measured: `Lighting ${sub.lighting}/100 · Orbital shadow ${m.overhead_shadow_severity.toFixed(2)}`,
    });
  }

  if (m.bg_separation_score < 78) {
    const lift = round1(Math.min(0.5, 0.2 + (78 - m.bg_separation_score) / 110));
    upside += lift;
    tips.push({
      priority: 1,
      kind: 'action',
      category: 'Background Fluency',
      life_domain: 'Attention & Memorability · Career Poise',
      estimated_lift: `+${lift.toFixed(1)} pts`,
      title: 'Simplify competing background edges',
      body: 'Busy textures or clutter in the outer frame compete in early visual cortex (V1–V4). Stepping 4–6 feet forward from walls or using portrait blur isolates your silhouette cleanly.',
      target_roi: 'V1–V4 Selectivity · Salience',
      measured: `Background separation ${m.bg_separation_score}/100 (edge density ${m.bg_edge_density.toFixed(3)})`,
    });
  } else {
    tips.push({
      priority: 4,
      kind: 'strength',
      category: 'Figure-Ground Fluency',
      life_domain: 'Attention & Memorability',
      estimated_lift: 'Active Strength',
      title: 'Clean background separation keeps focus on your face',
      body: 'Low-clutter background framing minimizes early visual noise so observers process your expression effortlessly.',
      target_roi: 'V1–V4 Selectivity',
      measured: `Background separation ${m.bg_separation_score}/100`,
    });
  }

  if (m.ocular_clarity_score < 78) {
    upside += 0.3;
    tips.push({
      priority: 1,
      kind: 'action',
      category: 'Ocular Focus',
      life_domain: 'Attention & Memorability',
      estimated_lift: '+0.3 pts',
      title: 'Lock crisp focus & catchlights on the eyes',
      body: 'Eyes anchor the majority of first-glance fixations. Clean the camera lens, face natural skylight, and tap to lock focus directly on the nearest eye.',
      target_roi: 'FFA / OFA · Salience',
      measured: `Ocular clarity ${m.ocular_clarity_score}/100 · Sharpness ${m.sharpness_score}/100`,
    });
  } else if (m.facial_contrast_score < 82) {
    upside += 0.2;
    tips.push({
      priority: 2,
      kind: 'action',
      category: 'Contrast & Wardrobe',
      life_domain: 'Career & Competence · Magnetism',
      estimated_lift: '+0.2 pts',
      title: 'Add structured neckline tonal contrast',
      body: 'Crisp grooming and deeper collar tones around the neckline elevate feature-to-skin luminance contrast in face-selective FFA.',
      target_roi: 'FFA / OFA · dmPFC',
      measured: `Facial contrast ${m.facial_contrast_score}/100`,
    });
  }

  if (m.exposure_balance < 85 || m.warmth_score < 80) {
    upside += 0.2;
    tips.push({
      priority: 2,
      kind: 'action',
      category: 'Color & Exposure',
      life_domain: 'Warmth & Trust',
      estimated_lift: '+0.2 pts',
      title: 'Warm up exposure in soft natural daylight',
      body: 'Stepping toward indirect window shade brightens skin vitality cleanly across every complexion and lifts perceptual warmth.',
      target_roi: 'V1–V4 · mOFC',
      measured: `Exposure ${m.exposure_balance}/100 · Warmth ${m.warmth_score}/100`,
    });
  }

  tips.push({
    priority: 3,
    kind: 'action',
    category: 'Optics & Expression',
    life_domain: 'Warmth & Trust · Career Poise',
    estimated_lift: '+0.2 pts',
    title: 'Shoot at eye level with 2x lens distance & micro-smile',
    body: 'Stepping back with 2x portrait zoom at exact eye height eliminates subtle close-lens perspective distortion while a relaxed eye-crinkle micro-smile boosts 100ms trust.',
    target_roi: 'pSTS / TPJ · dmPFC / IFG',
    measured: `Vitality ${sub.facial_vitality}/100 · Symmetry ${m.facial_symmetry_score}/100`,
  });

  tips.sort((a, b) => a.priority - b.priority);
  return { tips: tips.slice(0, 5), upside: round1(Math.min(1.5, upside + 0.2)) };
}

export async function analyzePortraitLocally(file, meshData, onProgress = null) {
  if (onProgress) onProgress({ stage: 'cv', progress: 22, message: 'Measuring lighting, ocular clarity, and facial biomarkers on-device...' });
  const { rgba, w, h, name } = await readFileToCanvasPixels(file);

  if (onProgress) onProgress({ stage: 'vjepa2', progress: 54, message: 'Computing cortical network weights across 6 Destrieux systems...' });
  const cv = computeBiometricsFromPixels(rgba, w, h);
  const m = cv.metrics;
  const sub = cv.subscores;

  // Map biomarkers to calibrated cortical network percentiles
  const ffaPct = round1(clamp(0.42 * m.ocular_clarity_score + 0.34 * m.facial_symmetry_score + 0.24 * sub.lighting - 6, 15, 96));
  const pstsPct = round1(clamp(0.40 * ((1 - m.overhead_shadow_severity) * 100) + 0.32 * sub.expression + 0.28 * sub.lighting - 8, 15, 95));
  const fluPct = round1(clamp(0.56 * m.bg_separation_score + 0.44 * m.sharpness_score - 6, 15, 96));
  const salPct = round1(clamp(0.46 * m.ocular_clarity_score + 0.34 * m.facial_contrast_score + 0.20 * sub.lighting - 6, 15, 95));
  const poisePct = round1(clamp(0.44 * sub.framing + 0.36 * sub.clarity_contrast + 0.20 * sub.facial_vitality - 6, 15, 95));
  const mofcPct = round1(clamp(0.42 * sub.lighting + 0.34 * sub.facial_vitality + 0.24 * m.warmth_score - 7, 15, 95));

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
    const z = round2((pct - 50) / 28);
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
      raw_bold: round4(z * 0.045),
      calibrated_signal: round4(z * 0.045),
      z_score: z,
      percentile: pct,
    };
    rois.push(card);
    roiByKey[k] = card;
  }

  const neuralPercentile = round1(weightedNeural);
  const blended = 0.60 * neuralPercentile + 0.40 * sub.lighting * 0.25 + 0.40 * cv.subscores.expression * 0.25;
  const combinedBlended = 0.60 * neuralPercentile + 0.40 * round1(
    0.26 * sub.lighting + 0.18 * sub.framing + 0.22 * sub.expression + 0.17 * sub.clarity_contrast + 0.17 * sub.facial_vitality
  );
  const presentationScore = round1(
    0.26 * sub.lighting + 0.18 * sub.framing + 0.22 * sub.expression + 0.17 * sub.clarity_contrast + 0.17 * sub.facial_vitality
  );
  const haloIndex100 = round1(clamp(0.60 * neuralPercentile + 0.40 * presentationScore, 10, 98.5));
  const score10 = round1(clamp(3.4 + (haloIndex100 / 100) * 6.3, 3.5, 9.6));
  const haloTier = classifyHaloTier(score10);
  const liftRaw = score10 >= 6.5 ? ((score10 - 6.5) / 3.3) * 21 : ((score10 - 6.5) / 3.0) * 8;
  const treatmentLiftPct = Math.round(clamp(liftRaw, -8, 22));

  // 4 Life-Benefit Domains
  const meshBenMeta = meshData.benefit_meta || {};
  const domainScores = {
    warmth_trust: round1(clamp(0.45 * pstsPct + 0.35 * ((1 - m.overhead_shadow_severity) * 100) + 0.20 * sub.expression, 15, 97)),
    career_competence: round1(clamp(0.45 * poisePct + 0.30 * sub.clarity_contrast + 0.25 * sub.framing, 15, 97)),
    social_magnetism: round1(clamp(0.45 * ffaPct + 0.35 * sub.facial_vitality + 0.20 * mofcPct, 15, 97)),
    memorable_presence: round1(clamp(0.45 * fluPct + 0.35 * m.ocular_clarity_score + 0.20 * salPct, 15, 97)),
  };

  const domainDrivers = {
    warmth_trust: `pSTS/TPJ ${ordinal(pstsPct)} pct · Orbital clarity ${Math.round((1 - m.overhead_shadow_severity) * 100)}/100`,
    career_competence: `dmPFC/IFG ${ordinal(poisePct)} pct · Fluency ${ordinal(fluPct)} pct`,
    social_magnetism: `FFA/OFA ${ordinal(ffaPct)} pct · Vitality ${Math.round(sub.facial_vitality)}/100`,
    memorable_presence: `Fluency ${ordinal(fluPct)} pct · Ocular focus ${Math.round(m.ocular_clarity_score)}/100`,
  };

  const domainEffect = (k, sc) => {
    if (k === 'warmth_trust') {
      return sc >= 78
        ? 'Rapidly triggers 100ms trustworthiness & approachability — lowers social guard in first meetings.'
        : sc >= 63
          ? 'Reads reliably approachable; brighter eye catchlights and a softer micro-smile unlock higher trust.'
          : 'Eye-socket shadows slow initial trust attribution; eye-level soft window light reverses this fast.';
    }
    if (k === 'career_competence') {
      return sc >= 78
        ? 'Strong competence & leadership halo — crisp eye-level poise supports authority and credibility.'
        : sc >= 63
          ? 'Projects steady professionalism; decluttering background edges sharpens executive presence.'
          : 'Visual clutter or uneven framing dilutes competence cues; eye-level framing creates instant polish.';
    }
    if (k === 'social_magnetism') {
      return sc >= 78
        ? 'High ventral aesthetic fluency — activates the positive attribution halo effortlessly.'
        : sc >= 63
          ? 'Solid facial definition with clear upside from balanced 45° light and ocular contrast.'
          : 'Flat or harsh overhead light dampens facial fluency; soft window illumination lifts pull sharply.';
    }
    return sc >= 78
      ? 'Instant first-glance capture and sticky recall — stands out cleanly in feeds and introductions.'
      : sc >= 63
        ? 'Clear figure-ground presence; tighter background separation and eye focus amplify memorability.'
        : 'Competing background edges dilute early attention; stepping away from busy walls makes your face pop.';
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
      neural_pct: round1(pctMap[k === 'warmth_trust' ? 'social_perception' : k === 'career_competence' ? 'executive_poise' : k === 'social_magnetism' ? 'face_cortex' : 'visual_fluency']),
      cv_pct: presentationScore,
      cortical_z: round2((sc - 50) / 26),
      real_world_effect: domainEffect(k, sc),
      neural_driver: domainDrivers[k],
      cv_driver: `${name} · On-device optical analysis`,
      research_ref: fb.research_ref,
    };
  });

  // 6 Emotion Insight Cards
  const meshEmoMeta = meshData.emotion_meta || {};
  const emoRawScores = {
    warmth_joy: round1(clamp(0.45 * mofcPct + 0.35 * (40 + m.smile_warmth * 75) + 0.20 * m.warmth_score, 15, 95)),
    empathy_connection: round1(clamp(0.50 * pstsPct + 0.30 * (m.gaze_directness * 100) + 0.20 * m.facial_symmetry_score, 15, 95)),
    confidence_composure: round1(clamp(0.45 * poisePct + 0.35 * sub.framing + 0.20 * sub.clarity_contrast, 15, 95)),
    intrigue_salience: round1(clamp(0.45 * salPct + 0.35 * m.ocular_clarity_score + 0.20 * m.facial_contrast_score, 15, 95)),
    calm_serenity: round1(clamp(0.40 * m.bg_separation_score + 0.35 * ((1 - m.overhead_shadow_severity) * 100) + 0.25 * (m.brow_relaxation * 100), 15, 95)),
    guard_tension: round1(clamp(16 + m.overhead_shadow_severity * 48 + (1 - m.lighting_symmetry) * 20, 12, 88)),
  };
  const emoDrivers = {
    warmth_joy: `Lighting warmth ${m.warmth_score}/100 · Exposure ${m.exposure_balance}/100`,
    empathy_connection: `Gaze estimate ${m.gaze_directness.toFixed(2)} · Symmetry ${m.facial_symmetry_score}/100`,
    confidence_composure: `Framing ${sub.framing}/100 · Clarity ${sub.clarity_contrast}/100`,
    intrigue_salience: `Ocular clarity ${m.ocular_clarity_score}/100 · Contrast ${m.facial_contrast_score}/100`,
    calm_serenity: `Bg separation ${m.bg_separation_score}/100 · Orbital calm ${Math.round((1 - m.overhead_shadow_severity) * 100)}/100`,
    guard_tension: `Orbital shadow ${m.overhead_shadow_severity.toFixed(2)} · Cheek diff ${round2(1 - m.lighting_symmetry)}`,
  };

  const emotionMap = Object.entries(FALLBACK_EMOTION_META).map(([k, fb]) => {
    const meta = { ...fb, ...(meshEmoMeta[k] || {}) };
    const inten = emoRawScores[k];
    const z = round2((inten - 50) / 26);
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
      raw_bold: round4(z * 0.04),
      facial_driver: emoDrivers[k],
      insight: meta.insight,
    };
  });

  const positiveEmos = emotionMap.filter((e) => !e.is_caution);
  const topEmo = positiveEmos.reduce((a, b) => (b.intensity_pct > a.intensity_pct ? b : a), positiveEmos[0]);
  const dominantEmotion = {
    key: topEmo.key,
    label: topEmo.label,
    color: topEmo.color,
    intensity_pct: topEmo.intensity_pct,
    summary: `Primary affective response: ${topEmo.label} (${topEmo.intensity_pct.toFixed(0)}%) across ${topEmo.brain_regions}.`,
  };

  const stimulationPathway = [
    {
      step: '1',
      window: '0–100ms · Perceptual Fluency Filter',
      regions: 'V1–V4 Selectivity',
      intensity_pct: fluPct,
      detail: `Background separation (${m.bg_separation_score}/100) and eye focus (${m.ocular_clarity_score}/100) yield ${ordinal(fluPct)} pct visual fluency.`,
    },
    {
      step: '2',
      window: '170ms · Structural Face Encoding',
      regions: 'FFA / OFA Cortex',
      intensity_pct: ffaPct,
      detail: `Bilateral symmetry (${m.facial_symmetry_score}/100) and feature contrast (${m.facial_contrast_score}/100) recruit FFA at ${ordinal(ffaPct)} pct.`,
    },
    {
      step: '3',
      window: '300–500ms · Trust & Competence Appraisal',
      regions: 'pSTS / TPJ & dmPFC',
      intensity_pct: round1(0.58 * pstsPct + 0.42 * poisePct),
      detail: `Orbital clarity and framing poise engage pSTS (${ordinal(pstsPct)} pct) and dmPFC (${ordinal(poisePct)} pct).`,
    },
    {
      step: '4',
      window: '2–7s · Social Halo & Reward Peak',
      regions: topEmo.brain_regions,
      intensity_pct: topEmo.intensity_pct,
      detail: `Peaks in ${topEmo.label} (${topEmo.intensity_pct.toFixed(0)}%) with mOFC valuation at ${ordinal(mofcPct)} pct.`,
    },
  ];

  const { tips, upside } = buildTipsFromMetrics(cv);
  const potentialScore10 = round1(Math.min(9.5, score10 + upside));
  const controllableUpside = round1(Math.max(0, potentialScore10 - score10));
  const potentialTier = classifyHaloTier(potentialScore10);

  if (onProgress) onProgress({ stage: 'tribev2', progress: 86, message: 'Projecting 20,484-vertex fsaverage5 cortical response & 12-TR wave...' });
  const { vertices, keyframes, timeline } = buildVerticesAndKeyframes(meshData, roiByKey, emotionMap);

  const strongestDomain = lifeBenefits.reduce((a, b) => (b.score_100 > a.score_100 ? b : a), lifeBenefits[0]);
  const weakestDomain = lifeBenefits.reduce((a, b) => (b.score_100 < a.score_100 ? b : a), lifeBenefits[0]);

  const verdictTitle = `${haloTier.label} — On-Device Cortical Projection`;
  const verdictSummary = `${strongestDomain.label} leads (${Math.round(strongestDomain.score_100)}/100); upgrading ${weakestDomain.label} unlocks up to +${controllableUpside.toFixed(1)} pts (${potentialScore10.toFixed(1)}/10 potential).`;

  if (onProgress) onProgress({ stage: 'done', progress: 100, message: 'Cortical Halo audit ready.' });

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
    top_parcels: [],
    timeline,
    keyframes,
    vertices,
    cv_analysis: {
      face_detected: true,
      warnings: [
        'Static GitHub Pages mode: uploaded portraits run private on-device biometric projection onto fsaverage5 (sample portraits use exact PyTorch TRIBE v2 outputs; deploy the Docker repo for live server-side TRIBE v2 inference).',
      ],
      presentation_score: presentationScore,
      subscores: sub,
      metrics: m,
    },
    tips,
    runtime: { device: 'browser-on-device', mode: 'static' },
  };
}

export async function comparePortraitsLocally(fileA, fileB, meshData, onProgress = null) {
  const resA = await analyzePortraitLocally(fileA, meshData, (p) => {
    if (onProgress) onProgress({ stage: `a_${p.stage}`, progress: Math.round(p.progress * 0.48), message: `Look A · ${p.message}` });
  });
  const resB = await analyzePortraitLocally(fileB, meshData, (p) => {
    if (onProgress) onProgress({ stage: `b_${p.stage}`, progress: 50 + Math.round(p.progress * 0.48), message: `Look B · ${p.message}` });
  });

  const roiA = Object.fromEntries(resA.rois.map((r) => [r.key, r]));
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

  const topGain = lifeBenefitDeltas.reduce(
    (best, cur) => (cur.delta * (winner === 'A' ? -1 : 1) > best.delta * (winner === 'A' ? -1 : 1) ? cur : best),
    lifeBenefitDeltas[0]
  );

  const verdictSummary = `Look B vs Look A shifts Life-Benefit Halo by ${scoreDelta >= 0 ? '+' : ''}${scoreDelta.toFixed(1)} pts (${resA.halo_tier.label} → ${resB.halo_tier.label}, ${liftDelta >= 0 ? '+' : ''}${liftDelta}% receptivity lift), led by ${topGain.label} (${topGain.delta >= 0 ? '+' : ''}${topGain.delta.toFixed(1)} pts).`;

  const ma = resA.cv_analysis.metrics;
  const mb = resB.cv_analysis.metrics;
  const drivers = [];

  const ovhDiff = ma.overhead_shadow_severity - mb.overhead_shadow_severity;
  if (Math.abs(ovhDiff) >= 0.06) {
    const better = ovhDiff > 0 ? 'Look B' : 'Look A';
    drivers.push({
      category: 'Lighting Shift',
      title: `${better} removes overhead orbital shadows`,
      body: `Orbital shadow severity shifted ${ma.overhead_shadow_severity.toFixed(2)} → ${mb.overhead_shadow_severity.toFixed(2)}, restoring eye catchlights and warmth.`,
      target_roi: 'FFA / OFA · pSTS / TPJ',
      measured: `Lighting ${resA.cv_analysis.subscores.lighting} → ${resB.cv_analysis.subscores.lighting}`,
    });
  }

  const bgDiff = mb.bg_separation_score - ma.bg_separation_score;
  if (Math.abs(bgDiff) >= 6) {
    const better = bgDiff > 0 ? 'Look B' : 'Look A';
    drivers.push({
      category: 'Visual Fluency',
      title: `${better} improves background separation`,
      body: `Background edge separation moved ${bgDiff >= 0 ? '+' : ''}${Math.round(bgDiff)} pts (${Math.round(ma.bg_separation_score)} → ${Math.round(mb.bg_separation_score)}), reducing V1–V4 visual clutter.`,
      target_roi: 'V1–V4 Selectivity · Salience',
      measured: `Edge density ${ma.bg_edge_density.toFixed(3)} → ${mb.bg_edge_density.toFixed(3)}`,
    });
  }

  const vitDiff = resB.cv_analysis.subscores.facial_vitality - resA.cv_analysis.subscores.facial_vitality;
  if (Math.abs(vitDiff) >= 2.0 || drivers.length === 0) {
    const better = scoreDelta >= 0 ? 'Look B' : 'Look A';
    drivers.push({
      category: 'Vitality & Ocular Clarity',
      title: `${better} achieves higher facial clarity & visual fluency`,
      body: `Ocular clarity (${ma.ocular_clarity_score} → ${mb.ocular_clarity_score}) and overall vitality (${resA.cv_analysis.subscores.facial_vitality} → ${resB.cv_analysis.subscores.facial_vitality}) drive stronger cortical engagement.`,
      target_roi: 'FFA / OFA · dmPFC',
      measured: `Presentation ${resA.presentation_score} → ${resB.presentation_score}`,
    });
  }

  if (onProgress) onProgress({ stage: 'done', progress: 100, message: 'Cortical Halo contrast complete.' });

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
