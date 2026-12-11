/**
 * Perception Share Card Renderer & Self-Contained Link Embed Codec.
 * Generates:
 *  1. Compact `#share=...` URLs (never sent over HTTP) containing the rating,
 *     6-circuit emotion map, and optional compressed portrait thumbnail.
 *  2. Crisp 2D fsaverage5 brain emotion-map renders for instant shared-link previews.
 *  3. High-resolution 1200x630 shareable PNG cards (portrait + rating + brain emotion map).
 */

import { HALO_TIERS, classifyHaloTier } from './localAnalyzer.js';

export const EMOTION_SPECS = [
  { key: 'warmth_joy', label: 'Warmth & Joy', color: '#ff8668', is_caution: false },
  { key: 'empathy_connection', label: 'Empathy', color: '#4ee2cf', is_caution: false },
  { key: 'confidence_composure', label: 'Confidence', color: '#72b4ff', is_caution: false },
  { key: 'intrigue_salience', label: 'Intrigue', color: '#ffb85c', is_caution: false },
  { key: 'calm_serenity', label: 'Calm', color: '#6ee7b7', is_caution: false },
  { key: 'guard_tension', label: 'Tension', color: '#e896bd', is_caution: true },
];

const LUMINOUS_HEX = {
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

function toLuminousHex(hex) {
  const clean = String(hex || '#ff8668').toLowerCase();
  return LUMINOUS_HEX[clean] || clean;
}

function hexToRgb(hex) {
  const clean = toLuminousHex(hex).replace('#', '');
  const num = parseInt(clean, 16);
  return [(num >> 16) & 255, (num >> 8) & 255, num & 255];
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function toBase64Url(str) {
  const bytes = new TextEncoder().encode(str);
  let bin = '';
  const CHUNK = 16384;
  for (let i = 0; i < bytes.length; i += CHUNK) {
    const slice = bytes.subarray(i, i + CHUNK);
    for (let j = 0; j < slice.length; j++) bin += String.fromCharCode(slice[j]);
  }
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function fromBase64Url(b64u) {
  let b64 = String(b64u || '').replace(/-/g, '+').replace(/_/g, '/');
  while (b64.length % 4) b64 += '=';
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new TextDecoder().decode(bytes);
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    if (/^https?:\/\//i.test(src)) img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Image load failed'));
    img.src = src;
  });
}

function drawRoundedRectPath(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

function drawImageCover(ctx, img, x, y, w, h, biasY = 0.25) {
  const sw = img.naturalWidth || img.width || 1;
  const sh = img.naturalHeight || img.height || 1;
  const srcAspect = sw / sh;
  const dstAspect = w / h;
  let sx = 0;
  let sy = 0;
  let cw = sw;
  let ch = sh;
  if (srcAspect > dstAspect) {
    cw = sh * dstAspect;
    sx = (sw - cw) * 0.5;
  } else {
    ch = sw / dstAspect;
    sy = (sh - ch) * biasY;
  }
  ctx.drawImage(img, sx, sy, cw, ch, x, y, w, h);
}

/**
 * Compress a portrait source into a compact WebP/JPEG data URL (~1.8–3.2 KB)
 * for private client-side URL hash sharing.
 */
async function compressPortraitThumbnail(portraitSrc, maxW = 120, maxH = 150) {
  if (!portraitSrc) return null;
  const img = await loadImage(portraitSrc);
  const c = document.createElement('canvas');
  c.width = maxW;
  c.height = maxH;
  const ctx = c.getContext('2d');
  drawImageCover(ctx, img, 0, 0, maxW, maxH, 0.22);

  // Prefer WebP if supported by browser encoder; fall back cleanly to JPEG
  let dataUrl = c.toDataURL('image/webp', 0.62);
  if (!dataUrl.startsWith('data:image/webp')) {
    dataUrl = c.toDataURL('image/jpeg', 0.62);
  }
  // If still slightly large (> 4.8 KB), step quality down gently
  if (dataUrl.length > 6400) {
    dataUrl = c.toDataURL(dataUrl.startsWith('data:image/webp') ? 'image/webp' : 'image/jpeg', 0.48);
  }
  return dataUrl;
}

/**
 * Encode a shareable result into a `#share=...` URL hash.
 * For benchmark samples, stores only the tiny sample ID.
 * For user uploads, stores score, tier, lift, 6 emotion scores, and optional thumbnail.
 */
export async function buildShareUrl({ result, portraitSrc, sampleId = null, includePhoto = true }) {
  const baseUrl = `${window.location.origin}${window.location.pathname}`;
  const obs = result?.observer_profile;
  const isCustomObs = Boolean(obs && obs.id && obs.id !== 'typical');
  if (sampleId && includePhoto && !isCustomObs) {
    const token = toBase64Url(JSON.stringify({ v: 1, sid: String(sampleId) }));
    return `${baseUrl}#share=${token}`;
  }

  const emoByKey = Object.fromEntries((result.emotion_map || []).map((e) => [e.key, Math.round(e.intensity_pct || 0)]));
  const eArr = EMOTION_SPECS.map((sp) => clamp(emoByKey[sp.key] ?? 40, 0, 100));
  const payload = {
    v: 1,
    s: Number(Number(result.score_10 || 5).toFixed(1)),
    t: result.halo_tier?.id || classifyHaloTier(result.score_10 || 5).id,
    l: Math.round(Number(result.treatment_lift_pct || 0)),
    e: eArr,
  };
  if (isCustomObs && obs.short_label) {
    payload.o = String(obs.short_label).slice(0, 36);
  }

  if (includePhoto && portraitSrc) {
    try {
      const thumb = await compressPortraitThumbnail(portraitSrc, 120, 150);
      if (thumb) payload.img = thumb;
    } catch (_err) {
      // Omit photo gracefully if canvas capture fails
    }
  }

  const token = toBase64Url(JSON.stringify(payload));
  return `${baseUrl}#share=${token}`;
}

/**
 * Decode and strictly validate a `#share=...` hash fragment.
 */
export function parseShareHash(hashStr = window.location.hash) {
  const raw = String(hashStr || '');
  const match = raw.match(/#share=([A-Za-z0-9_-]+)/);
  if (!match) return null;
  try {
    const parsed = JSON.parse(fromBase64Url(match[1]));
    if (!parsed || parsed.v !== 1) return null;

    if (typeof parsed.sid === 'string' && /^[a-z0-9_-]{2,48}$/i.test(parsed.sid)) {
      return { kind: 'sample', sampleId: parsed.sid };
    }

    const score10 = clamp(Number(parsed.s), 1.0, 10.0);
    if (!Number.isFinite(score10)) return null;
    const tier =
      HALO_TIERS.find((t) => t.id === parsed.t) || classifyHaloTier(score10);
    const liftPct = clamp(Math.round(Number(parsed.l) || 0), -25, 35);
    const eArr = Array.isArray(parsed.e) && parsed.e.length === EMOTION_SPECS.length
      ? parsed.e.map((v) => clamp(Math.round(Number(v) || 0), 0, 100))
      : [50, 50, 50, 50, 50, 30];

    const emotionMap = EMOTION_SPECS.map((sp, i) => ({
      ...sp,
      intensity_pct: eArr[i],
    }));

    let portraitSrc = null;
    if (
      typeof parsed.img === 'string' &&
      /^data:image\/(webp|jpeg|png);base64,[A-Za-z0-9+/=]+$/.test(parsed.img) &&
      parsed.img.length < 32000
    ) {
      portraitSrc = parsed.img;
    }

    const observerLabel =
      typeof parsed.o === 'string' && parsed.o.trim().length > 0
        ? parsed.o.trim().slice(0, 36)
        : null;

    return {
      kind: 'custom',
      score_10: Number(score10.toFixed(1)),
      halo_tier: tier,
      treatment_lift_pct: liftPct,
      emotion_map: emotionMap,
      observer_label: observerLabel,
      portraitSrc,
    };
  } catch (_err) {
    return null;
  }
}

// Cached projected right-hemisphere geometry for ultra-fast (<8ms) 2D emotion brain rendering
let cachedLateralHemi = null;

function getLateralHemiCache(meshData) {
  if (cachedLateralHemi && cachedLateralHemi.source === meshData) return cachedLateralHemi;
  if (!meshData || !meshData.coords || !meshData.sulcal_depth) return null;

  const coords = meshData.coords;
  const sulc = meshData.sulcal_depth;
  const nVerts = meshData.n_vertices || Math.floor(coords.length / 3);
  const nHemi = meshData.n_hemi_vertices || Math.floor(nVerts / 2);

  // Subtle 3/4 lateral angle (rotated 14 deg around Z and 8 deg pitch) so frontal + temporal + occipital show cleanly
  const cosYaw = Math.cos(0.24);
  const sinYaw = Math.sin(0.24);
  const cosPitch = Math.cos(0.12);
  const sinPitch = Math.sin(0.12);

  const verts = [];
  let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
  // Project right hemisphere (indices nHemi..nVerts-1) for classic lateral brain silhouette
  for (let vi = nHemi; vi < nVerts; vi++) {
    const x = coords[vi * 3];
    const y = coords[vi * 3 + 1];
    const z = coords[vi * 3 + 2];
    const rx = x * cosYaw + y * sinYaw;
    const ry = -x * sinYaw + y * cosYaw;
    const rz = z * cosPitch - rx * sinPitch;
    const depth = rx * cosPitch + z * sinPitch;
    // Only keep lateral-facing shell (skip deep medial midline clutter for crisp surface shading)
    if (depth < -6) continue;
    const u = ry;
    const v = -rz;
    if (u < minU) minU = u;
    if (u > maxU) maxU = u;
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
    verts.push({ vi, u, v, depth, sulc: sulc[vi] ?? 0.5 });
  }
  // Painter's order: back to front
  verts.sort((a, b) => a.depth - b.depth);

  // Fast vertex -> emotion membership lookup
  const emoIndices = {};
  for (const [k, arr] of Object.entries(meshData.emotion_indices || {})) {
    emoIndices[k] = new Set(arr);
  }

  cachedLateralHemi = {
    source: meshData,
    verts,
    minU,
    maxU,
    minV,
    maxV,
    emoIndices,
  };
  return cachedLateralHemi;
}

/**
 * Render a clean, authentic lateral Brain Emotion Map onto any 2D canvas
 * using real fsaverage5 cortical vertices and the 6 emotion circuit intensities.
 */
export function renderBasicBrainEmotionMap(canvas, emotionMap, meshData = null) {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  // Subtle radial cortical glow backdrop (radius bounded to min(w,h) so edges never clip)
  const bgRad = Math.min(w, h) * 0.48;
  const bgGrad = ctx.createRadialGradient(w * 0.5, h * 0.49, bgRad * 0.08, w * 0.5, h * 0.49, bgRad);
  bgGrad.addColorStop(0, 'rgba(114, 180, 255, 0.14)');
  bgGrad.addColorStop(0.55, 'rgba(78, 226, 207, 0.05)');
  bgGrad.addColorStop(1, 'rgba(10, 13, 20, 0)');
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, w, h);

  const items = (emotionMap || []).map((e) => ({
    key: e.key,
    label: e.label,
    color: toLuminousHex(e.color),
    intensity: clamp(Number(e.intensity_pct) || 0, 0, 100),
  }));

  const cache = getLateralHemiCache(meshData);
  if (!cache) {
    // Graceful instant fallback before meshData arrives
    const cx = w * 0.5;
    const cy = h * 0.5;
    const rx = w * 0.36;
    const ry = h * 0.31;
    ctx.save();
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, -0.06, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(190, 204, 232, 0.14)';
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.24)';
    ctx.lineWidth = 1.5;
    ctx.fill();
    ctx.stroke();

    const spots = [
      { key: 'warmth_joy', x: cx + rx * 0.48, y: cy + ry * 0.25 },
      { key: 'empathy_connection', x: cx - rx * 0.12, y: cy + ry * 0.14 },
      { key: 'confidence_composure', x: cx + rx * 0.56, y: cy - ry * 0.22 },
      { key: 'intrigue_salience', x: cx - rx * 0.62, y: cy + ry * 0.08 },
      { key: 'calm_serenity', x: cx - rx * 0.16, y: cy - ry * 0.42 },
      { key: 'guard_tension', x: cx + rx * 0.18, y: cy + ry * 0.34 },
    ];
    for (const s of spots) {
      const it = items.find((x) => x.key === s.key);
      if (!it) continue;
      const [r, g, b] = hexToRgb(it.color);
      const rad = rx * (0.28 + (it.intensity / 100) * 0.22);
      const grad = ctx.createRadialGradient(s.x, s.y, 2, s.x, s.y, rad);
      grad.addColorStop(0, `rgba(${r},${g},${b},${(0.25 + (it.intensity / 100) * 0.65).toFixed(2)})`);
      grad.addColorStop(1, `rgba(${r},${g},${b},0)`);
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(s.x, s.y, rad, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
    return;
  }

  const { verts, minU, maxU, minV, maxV, emoIndices } = cache;
  const padX = w * 0.08;
  const padY = h * 0.10;
  const spanU = Math.max(1, maxU - minU);
  const spanV = Math.max(1, maxV - minV);
  const scale = Math.min((w - padX * 2) / spanU, (h - padY * 2) / spanV);
  const offX = (w - spanU * scale) * 0.5 - minU * scale;
  const offY = (h - spanV * scale) * 0.5 - minV * scale;

  // Precompute RGB + weight per active emotion circuit
  const activeEmos = items
    .filter((it) => emoIndices[it.key])
    .map((it) => ({
      set: emoIndices[it.key],
      rgb: hexToRgb(it.color),
      strength: clamp((it.intensity - 16) / 78, 0.18, 1.0),
    }));

  const dotBase = Math.max(1.8, Math.min(3.5, scale * 1.48));
  const glowDots = [];

  for (let i = 0; i < verts.length; i++) {
    const v = verts[i];
    const sx = v.u * scale + offX;
    const sy = v.v * scale + offY;

    // Pearlescent cortical base with sulcal occlusion
    const ao = clamp(v.sulc * 0.80, 0, 1);
    let r = 212 + (58 - 212) * ao;
    let g = 222 + (72 - 222) * ao;
    let b = 238 + (102 - 238) * ao;

    let ar = 0, ag = 0, ab = 0, aw = 0;
    for (let e = 0; e < activeEmos.length; e++) {
      const em = activeEmos[e];
      if (em.set.has(v.vi)) {
        ar += em.rgb[0] * em.strength;
        ag += em.rgb[1] * em.strength;
        ab += em.rgb[2] * em.strength;
        aw += em.strength;
      }
    }

    // Subtle directional lighting cue from top-right
    const rimShade = clamp(0.64 + ((v.depth + 8) / 86) * 0.42, 0.50, 1.04);
    if (aw > 0.01) {
      const tr = ar / aw;
      const tg = ag / aw;
      const tb = ab / aw;
      const mix = clamp(aw * 0.82, 0.28, 0.88);
      const sulcalTint = 1 - ao * 0.34;
      r = (r + (tr - r) * mix) * rimShade * sulcalTint;
      g = (g + (tg - g) * mix) * rimShade * sulcalTint;
      b = (b + (tb - b) * mix) * rimShade * sulcalTint;
      if (aw > 0.52 && (i & 7) === 0) {
        glowDots.push({ sx, sy, r: Math.min(255, tr), g: Math.min(255, tg), b: Math.min(255, tb), a: clamp(aw * 0.06, 0.022, 0.072) });
      }
    } else {
      r *= rimShade * 0.84;
      g *= rimShade * 0.86;
      b *= rimShade * 0.92;
    }

    ctx.fillStyle = `rgb(${Math.round(clamp(r, 0, 255))},${Math.round(clamp(g, 0, 255))},${Math.round(clamp(b, 0, 255))})`;
    ctx.beginPath();
    ctx.arc(sx, sy, dotBase, 0, Math.PI * 2);
    ctx.fill();
  }

  // Soft controlled bioluminescent bloom over peak emotion regions without white clipping
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  const bloomR = dotBase * 2.15;
  for (let i = 0; i < glowDots.length; i++) {
    const gd = glowDots[i];
    ctx.fillStyle = `rgba(${Math.round(gd.r)},${Math.round(gd.g)},${Math.round(gd.b)},${gd.a.toFixed(3)})`;
    ctx.beginPath();
    ctx.arc(gd.sx, gd.sy, bloomR, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

/**
 * Render the polished 1200x630 Share Card PNG showing:
 *  - Brand: "Perception" + "Simulate brain perception of your appearance"
 *  - Uploaded portrait image
 *  - Rating ring + Tier + Receptivity lift
 *  - Brain Emotion Map render + top emotion readouts
 */
export async function renderShareEmbedCard(canvas, { portraitSrc, result, brainSnapshotCanvas = null, meshData = null }) {
  const W = 1200;
  const H = 630;
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');

  // 1. Deep Obsidian Liquid-Glass Background
  const bg = ctx.createLinearGradient(0, 0, W, H);
  bg.addColorStop(0, '#16131d');
  bg.addColorStop(0.5, '#0d121d');
  bg.addColorStop(1, '#090c12');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);

  // Subtle ambient warm coral + coastal teal light orbs
  const drawOrb = (ox, oy, orad, rgba0, rgba1) => {
    const g = ctx.createRadialGradient(ox, oy, 10, ox, oy, orad);
    g.addColorStop(0, rgba0);
    g.addColorStop(1, rgba1);
    ctx.fillStyle = g;
    ctx.fillRect(ox - orad, oy - orad, orad * 2, orad * 2);
  };
  drawOrb(180, 120, 380, 'rgba(255, 134, 104, 0.24)', 'rgba(255, 134, 104, 0)');
  drawOrb(1030, 130, 390, 'rgba(78, 226, 207, 0.20)', 'rgba(78, 226, 207, 0)');
  drawOrb(620, 590, 360, 'rgba(114, 180, 255, 0.16)', 'rgba(114, 180, 255, 0)');

  // Outer Frosted Glass Frame
  ctx.save();
  drawRoundedRectPath(ctx, 28, 28, W - 56, H - 56, 28);
  const glassFill = ctx.createLinearGradient(28, 28, W - 28, H - 28);
  glassFill.addColorStop(0, 'rgba(255, 255, 255, 0.10)');
  glassFill.addColorStop(0.55, 'rgba(255, 255, 255, 0.035)');
  glassFill.addColorStop(1, 'rgba(255, 255, 255, 0.075)');
  ctx.fillStyle = glassFill;
  ctx.fill();
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.22)';
  ctx.stroke();
  ctx.restore();

  // 2. Concise Top Brand Header: "PERCEPTION" + subtitle / active observer perspective
  ctx.fillStyle = '#ffffff';
  ctx.font = '600 25px "Source Sans 3", -apple-system, BlinkMacSystemFont, sans-serif';
  ctx.fillText('P E R C E P T I O N', 64, 82);

  const obsProf = result?.observer_profile;
  const headerSub =
    obsProf && obsProf.id && obsProf.id !== 'typical' && obsProf.short_label
      ? `${obsProf.short_label} perception simulation`
      : 'Simulate brain perception of your appearance';
  ctx.fillStyle = 'rgba(230, 238, 255, 0.72)';
  ctx.font = '400 17px "Source Sans 3", -apple-system, BlinkMacSystemFont, sans-serif';
  ctx.fillText(headerSub, 330, 81);

  ctx.fillStyle = 'rgba(208, 219, 240, 0.48)';
  ctx.font = '500 15px "JetBrains Mono", monospace';
  const urlText = 'jackdestmanalive.com/perception';
  const urlW = ctx.measureText(urlText).width;
  ctx.fillText(urlText, W - 64 - urlW, 81);

  // Subtle horizontal divider hairline
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.12)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(64, 104);
  ctx.lineTo(W - 64, 104);
  ctx.stroke();

  // 3. Left Column: Uploaded Portrait Image
  const pX = 64, pY = 132, pW = 316, pH = 420;
  ctx.save();
  drawRoundedRectPath(ctx, pX, pY, pW, pH, 22);
  ctx.fillStyle = 'rgba(255, 255, 255, 0.06)';
  ctx.fill();
  ctx.clip();
  if (portraitSrc) {
    try {
      const img = await loadImage(portraitSrc);
      drawImageCover(ctx, img, pX, pY, pW, pH, 0.22);
    } catch (_err) {
      // Leave clean dark portrait frame if image unavailable
    }
  }
  ctx.restore();

  ctx.save();
  drawRoundedRectPath(ctx, pX, pY, pW, pH, 22);
  ctx.lineWidth = 1.8;
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.36)';
  ctx.stroke();
  ctx.restore();

  // 4. Center Column: Score Ring, Tier Pill, Lift & Top Emotion Bars
  const score10 = Number(result.score_10 || 5.0);
  const tier = result.halo_tier || classifyHaloTier(score10);
  const tierColor = toLuminousHex(tier.color);
  const lift = Math.round(Number(result.treatment_lift_pct || 0));

  const ringCx = 532;
  const ringCy = 224;
  const ringR = 72;

  // Score ring track
  ctx.beginPath();
  ctx.arc(ringCx, ringCy, ringR, 0, Math.PI * 2);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.13)';
  ctx.lineWidth = 11;
  ctx.stroke();

  // Score ring foreground arc
  const startA = -Math.PI / 2;
  const endA = startA + Math.PI * 2 * clamp(score10 / 10, 0.05, 1);
  ctx.beginPath();
  ctx.arc(ringCx, ringCy, ringR, startA, endA);
  ctx.strokeStyle = tierColor;
  ctx.lineWidth = 11;
  ctx.lineCap = 'round';
  ctx.stroke();

  // Score number
  ctx.fillStyle = '#ffffff';
  ctx.font = '600 48px "JetBrains Mono", monospace';
  ctx.textAlign = 'center';
  ctx.fillText(score10.toFixed(1), ringCx, ringCy + 11);
  ctx.fillStyle = 'rgba(208, 219, 240, 0.62)';
  ctx.font = '500 16px "JetBrains Mono", monospace';
  ctx.fillText('/ 10', ringCx, ringCy + 36);

  // Tier pill
  ctx.font = '700 18px "Source Sans 3", -apple-system, sans-serif';
  const tierText = tier.label;
  const pillW = Math.max(150, ctx.measureText(tierText).width + 38);
  const pillX = ringCx - pillW * 0.5;
  const pillY = 316;
  ctx.save();
  drawRoundedRectPath(ctx, pillX, pillY, pillW, 36, 18);
  const [tr, tg, tb] = hexToRgb(tierColor);
  ctx.fillStyle = `rgba(${tr},${tg},${tb},0.20)`;
  ctx.fill();
  ctx.strokeStyle = `rgba(${tr},${tg},${tb},0.55)`;
  ctx.lineWidth = 1.2;
  ctx.stroke();
  ctx.restore();

  ctx.fillStyle = tierColor;
  ctx.textAlign = 'center';
  ctx.fillText(tierText, ringCx, pillY + 24);

  // Receptivity lift line
  ctx.fillStyle = 'rgba(230, 238, 255, 0.78)';
  ctx.font = '500 15px "JetBrains Mono", monospace';
  ctx.fillText(`${lift >= 0 ? '+' : ''}${lift}% est. receptivity`, ringCx, 378);

  // Top 4 emotion mini-bars below the ring
  ctx.textAlign = 'left';
  const emos = (result.emotion_map || []).slice().sort((a, b) => {
    if (a.is_caution !== b.is_caution) return a.is_caution ? 1 : -1;
    return (b.intensity_pct || 0) - (a.intensity_pct || 0);
  });
  const displayEmos = [...emos.filter((e) => !e.is_caution).slice(0, 3)];
  const guard = emos.find((e) => e.is_caution);
  if (guard) displayEmos.push(guard);

  const barX = 414;
  const barW = 236;
  let curY = 414;
  for (const em of displayEmos) {
    const col = toLuminousHex(em.color);
    const pct = clamp(Math.round(em.intensity_pct || 0), 0, 100);
    const shortLabel = em.label.replace(' & Composure', '').replace(' / Tension', '').replace('Guardedness', 'Tension');

    ctx.fillStyle = 'rgba(235, 242, 255, 0.86)';
    ctx.font = '600 14px "Source Sans 3", -apple-system, sans-serif';
    ctx.fillText(shortLabel, barX, curY);

    ctx.fillStyle = col;
    ctx.font = '600 14px "JetBrains Mono", monospace';
    ctx.textAlign = 'right';
    ctx.fillText(`${pct}%`, barX + barW, curY);
    ctx.textAlign = 'left';

    // Track
    ctx.save();
    drawRoundedRectPath(ctx, barX, curY + 7, barW, 6, 3);
    ctx.fillStyle = 'rgba(255, 255, 255, 0.11)';
    ctx.fill();
    drawRoundedRectPath(ctx, barX, curY + 7, Math.max(8, (barW * pct) / 100), 6, 3);
    ctx.fillStyle = col;
    ctx.fill();
    ctx.restore();

    curY += 36;
  }

  // 5. Right Column: Brain Emotion Map Render Container
  const bX = 684, bY = 132, bW = 452, bH = 420;
  ctx.save();
  drawRoundedRectPath(ctx, bX, bY, bW, bH, 22);
  ctx.fillStyle = 'rgba(10, 14, 24, 0.62)';
  ctx.fill();
  ctx.lineWidth = 1.2;
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
  ctx.stroke();
  ctx.restore();

  // Header inside brain panel
  ctx.fillStyle = 'rgba(235, 242, 255, 0.90)';
  ctx.font = '600 14px "Source Sans 3", -apple-system, sans-serif';
  ctx.fillText('BRAIN EMOTION MAP', bX + 22, bY + 34);

  const dom = displayEmos[0];
  if (dom) {
    ctx.fillStyle = toLuminousHex(dom.color);
    ctx.font = '600 13px "JetBrains Mono", monospace';
    ctx.textAlign = 'right';
    ctx.fillText(`Peak: ${dom.label} (${Math.round(dom.intensity_pct)}%)`, bX + bW - 22, bY + 34);
    ctx.textAlign = 'left';
  }

  // Draw the Brain Emotion Map (WebGL snapshot if non-empty, else real 2D fsaverage5 render)
  const brainPlotY = bY + 46;
  const brainPlotH = 316;
  let drewSnapshot = false;
  if (brainSnapshotCanvas && brainSnapshotCanvas.width > 0 && brainSnapshotCanvas.height > 0) {
    try {
      const probe = brainSnapshotCanvas.getContext('2d').getImageData(
        0,
        0,
        brainSnapshotCanvas.width,
        brainSnapshotCanvas.height
      ).data;
      let litPixels = 0;
      for (let i = 3; i < probe.length; i += 64) {
        if (probe[i] > 20) litPixels++;
      }
      if (litPixels > 12) {
        const scale = Math.min((bW - 24) / brainSnapshotCanvas.width, brainPlotH / brainSnapshotCanvas.height);
        const dw = brainSnapshotCanvas.width * scale;
        const dh = brainSnapshotCanvas.height * scale;
        ctx.drawImage(
          brainSnapshotCanvas,
          bX + (bW - dw) * 0.5,
          brainPlotY + (brainPlotH - dh) * 0.5,
          dw,
          dh
        );
        drewSnapshot = true;
      }
    } catch (_err) {
      drewSnapshot = false;
    }
  }
  if (!drewSnapshot) {
    const offBrain = document.createElement('canvas');
    offBrain.width = bW - 24;
    offBrain.height = brainPlotH;
    renderBasicBrainEmotionMap(offBrain, result.emotion_map || [], meshData);
    ctx.drawImage(offBrain, bX + 12, brainPlotY);
  }

  // Clean compact color dot legend at bottom of brain map box
  const legendItems = EMOTION_SPECS.slice(0, 5);
  let lx = bX + 22;
  const ly = bY + bH - 22;
  ctx.font = '500 12px "Source Sans 3", -apple-system, sans-serif';
  for (const li of legendItems) {
    ctx.fillStyle = li.color;
    ctx.beginPath();
    ctx.arc(lx + 4, ly - 4, 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = 'rgba(218, 228, 245, 0.72)';
    const lbl = li.label.split(' ')[0];
    ctx.fillText(lbl, lx + 13, ly);
    lx += ctx.measureText(lbl).width + 26;
  }

  return canvas;
}
