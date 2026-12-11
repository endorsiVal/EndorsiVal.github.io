import * as THREE from '../vendor/three.module.min.js';
import { OrbitControls } from '../vendor/OrbitControls.js';

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function clamp01(x) {
  return Math.max(0, Math.min(1, x));
}

function lerpRgb(c1, c2, t) {
  const u = clamp01(t);
  return [lerp(c1[0], c2[0], u), lerp(c1[1], c2[1], u), lerp(c1[2], c2[2], u)];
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

export function luminousHex(hex) {
  const clean = String(hex || '#c8523d').toLowerCase();
  return LUMINOUS_DARK_HEX[clean] || clean;
}

function hexToRgb01(hex) {
  const clean = luminousHex(hex).replace('#', '');
  const num = parseInt(clean, 16);
  return [(num >> 16) / 255, ((num >> 8) & 255) / 255, (num & 255) / 255];
}

function decodeBase64Bytes(b64) {
  if (!b64) return null;
  const binStr = atob(b64);
  const bytes = new Uint8Array(binStr.length);
  for (let i = 0; i < binStr.length; i++) {
    bytes[i] = binStr.charCodeAt(i);
  }
  return bytes;
}

function singleActivationColor(normVal, sulc) {
  // Pearlescent alabaster gyri to deep indigo-slate sulci for Liquid Glass contrast
  const gyri = [0.86, 0.89, 0.94];
  const sulci = [0.24, 0.29, 0.40];
  const ao = clamp01(sulc * 0.82);
  const base = lerpRgb(gyri, sulci, ao);

  if (normVal >= 0) {
    const t = clamp01(normVal);
    if (t < 0.07) return base;
    let col;
    if (t < 0.42) {
      col = lerpRgb(base, [1.0, 0.72, 0.42], (t - 0.07) / 0.35);
    } else if (t < 0.78) {
      col = lerpRgb([1.0, 0.72, 0.42], [0.99, 0.40, 0.30], (t - 0.42) / 0.36);
    } else {
      col = lerpRgb([0.99, 0.40, 0.30], [1.0, 0.19, 0.38], (t - 0.78) / 0.22);
    }
    const shade = 1.0 - sulc * 0.24;
    return [col[0] * shade, col[1] * shade, col[2] * shade];
  }
  const neg = clamp01(-normVal);
  if (neg < 0.10) return base;
  const col = lerpRgb(base, [0.36, 0.68, 0.99], clamp01((neg - 0.10) / 0.90) * 0.88);
  const shade = 1.0 - sulc * 0.22;
  return [col[0] * shade, col[1] * shade, col[2] * shade];
}

function divergingDeltaColor(normDelta, sulc) {
  const gyri = [0.85, 0.88, 0.94];
  const sulci = [0.25, 0.30, 0.41];
  const base = lerpRgb(gyri, sulci, sulc * 0.78);

  const mag = Math.abs(normDelta);
  if (mag < 0.06) return base;
  const t = clamp01((mag - 0.06) / 0.94);
  let col;
  if (normDelta > 0) {
    col = t < 0.5
      ? lerpRgb(base, [1.0, 0.68, 0.40], t * 2)
      : lerpRgb([1.0, 0.68, 0.40], [0.98, 0.27, 0.33], (t - 0.5) * 2);
  } else {
    col = t < 0.5
      ? lerpRgb(base, [0.42, 0.76, 1.0], t * 2)
      : lerpRgb([0.42, 0.76, 1.0], [0.24, 0.49, 0.96], (t - 0.5) * 2);
  }
  const shade = 1.0 - sulc * 0.22;
  return [col[0] * shade, col[1] * shade, col[2] * shade];
}

const CAMERA_PRESETS = {
  lateral_r: { pos: [218, 20, 14], target: [0, 0, 0] },
  lateral_l: { pos: [-218, 20, 14], target: [0, 0, 0] },
  ventral: { pos: [18, -224, 52], target: [0, -6, 0] },
  medial: { pos: [58, 22, -214], target: [0, 0, 0] },
  split_medial: { pos: [74, 48, -268], target: [0, 0, 0] },
  posterior: { pos: [38, 20, 218], target: [0, 0, 0] },
};

const ROI_TO_PRESET = {
  face_cortex: 'ventral',
  social_perception: 'lateral_r',
  visual_fluency: 'posterior',
  salience_attention: 'lateral_l',
  executive_poise: 'medial',
  aesthetic_valuation: 'medial',
};

const CONNECTOME_PATHWAYS = [
  ['visual_fluency', 'face_cortex', '#72b4ff'],
  ['face_cortex', 'social_perception', '#ff8668'],
  ['face_cortex', 'aesthetic_valuation', '#ff85a8'],
  ['social_perception', 'salience_attention', '#4ee2cf'],
  ['social_perception', 'executive_poise', '#96b4ff'],
  ['salience_attention', 'executive_poise', '#ffb85c'],
  ['executive_poise', 'aesthetic_valuation', '#ff85a8'],
];

const XRAY_VERT = `
attribute vec3 aColor;
varying vec3 vColor;
varying float vFresnel;
void main() {
  vColor = aColor;
  vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
  vec3 viewDir = normalize(-mvPosition.xyz);
  vec3 viewNormal = normalize(normalMatrix * normal);
  vFresnel = pow(1.0 - abs(dot(viewNormal, viewDir)), 2.15);
  gl_Position = projectionMatrix * mvPosition;
}
`;

const XRAY_FRAG = `
varying vec3 vColor;
varying float vFresnel;
void main() {
  vec3 col = mix(vec3(0.45, 0.72, 1.0), vColor, 0.52);
  gl_FragColor = vec4(col * (0.24 + vFresnel * 0.76), 0.08 + vFresnel * 0.42);
}
`;

const NODE_VERT = `
uniform float uTime;
uniform float uPixelRatio;
uniform float uSizeScale;
uniform float uThreshold;
uniform float uXray;
attribute vec3 aColor;
attribute float aAct;
attribute float aPhase;
varying vec3 vColor;
varying float vAct;
varying float vAlpha;
void main() {
  float act = clamp(aAct, 0.0, 1.0);
  float pass = uThreshold <= 0.005 ? 1.0 : smoothstep(uThreshold - 0.05, uThreshold + 0.07, act);
  float pulse = 1.0 + (0.16 + 0.24 * act) * sin(uTime * 2.2 + aPhase);
  vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
  float baseSz = mix(1.35, 6.0, pow(act, 1.15)) * mix(1.0, 1.25, uXray) * pulse * uSizeScale;
  float distScale = 225.0 / max(75.0, -mvPos.z);
  gl_PointSize = clamp(baseSz * distScale * uPixelRatio * pass, 0.0, 20.0);
  vColor = aColor;
  vAct = act;
  vAlpha = pass * mix(0.24, 1.0, pow(act, 0.72));
  gl_Position = projectionMatrix * mvPos;
}
`;

const NODE_FRAG = `
uniform float uOpacity;
varying vec3 vColor;
varying float vAct;
varying float vAlpha;
void main() {
  if (vAlpha <= 0.01) discard;
  float r = length(gl_PointCoord - 0.5);
  if (r > 0.5) discard;
  float core = exp(-r * r * 28.0);
  float halo = exp(-r * r * 7.2) * 0.62;
  vec3 col = mix(vColor, vec3(1.0, 0.98, 0.95), core * (0.28 + 0.48 * vAct));
  float alpha = clamp((core + halo) * vAlpha * uOpacity, 0.0, 1.0);
  gl_FragColor = vec4(col, alpha);
}
`;

const TRACT_VERT = `
attribute float aProgress;
attribute vec3 aColor;
attribute float aWeight;
attribute float aPhase;
varying float vProgress;
varying vec3 vColor;
varying float vWeight;
varying float vPhase;
void main() {
  vProgress = aProgress;
  vColor = aColor;
  vWeight = aWeight;
  vPhase = aPhase;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const TRACT_FRAG = `
uniform float uTime;
uniform float uOpacity;
varying float vProgress;
varying vec3 vColor;
varying float vWeight;
varying float vPhase;
void main() {
  if (uOpacity <= 0.005) discard;
  float wave = fract(vProgress - uTime * 0.38 + vPhase) - 0.5;
  float pulse = exp(-(wave * wave) * 85.0) * 0.85;
  vec3 col = mix(vColor, vec3(1.0, 0.95, 0.88), pulse * 0.65);
  float alpha = clamp((0.14 + pulse * 0.86) * vWeight * uOpacity, 0.0, 1.0);
  gl_FragColor = vec4(col, alpha);
}
`;

function computeRobustScale(vals) {
  if (!vals || vals.length === 0) return 0.25;
  const n = vals.length;
  const absArr = new Float32Array(n);
  let anyNonZero = false;
  for (let i = 0; i < n; i++) {
    const av = Math.abs(vals[i]);
    absArr[i] = av;
    if (av > 1e-6) anyNonZero = true;
  }
  if (!anyNonZero) return 0.25;
  absArr.sort();
  return Math.max(absArr[Math.floor(n * 0.985)] || 0.25, 0.12);
}

function rgb01ToHex([r, g, b]) {
  const toHex = (x) => Math.max(0, Math.min(255, Math.round(x * 255))).toString(16).padStart(2, '0');
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
}

export function decodeKeyframes(keyframes) {
  if (!keyframes || !keyframes.data_b64 || !keyframes.times_s) return null;
  const bytes = decodeBase64Bytes(keyframes.data_b64);
  if (!bytes) return null;
  const int8 = new Int8Array(bytes.buffer);
  const nFrames = keyframes.times_s.length;
  const nVerts = Math.floor(int8.length / nFrames);
  const scale = keyframes.scale || 1.0;
  const frames = [];
  for (let f = 0; f < nFrames; f++) {
    const arr = new Float32Array(nVerts);
    const offset = f * nVerts;
    for (let i = 0; i < nVerts; i++) {
      arr[i] = (int8[offset + i] / 127.0) * scale;
    }
    frames.push(arr);
  }
  return { times_s: keyframes.times_s, frames };
}

export class BrainViewer {
  constructor(containerEl, meshData, options = {}) {
    this.container = containerEl;
    this.meshData = meshData;
    this.pinsOverlayEl = options.pinsOverlayEl || null;
    this.hoverProbeEl = options.hoverProbeEl || null;
    this.onPinClick = options.onPinClick || null;
    this.onNodeSelect = options.onNodeSelect || null;
    this.onStatsChange = options.onStatsChange || null;
    this.onFirstInteract = options.onFirstInteract || null;

    this.nVerts = meshData.n_vertices;
    this.nHemi = meshData.n_hemi_vertices || Math.floor(this.nVerts / 2);
    this.sulcalDepth = meshData.sulcal_depth;
    this.parcelIds = decodeBase64Bytes(meshData.parcel_ids_b64);
    this.parcelCatalog = meshData.parcel_catalog || {};

    this.roiIndices = {};
    this.vertexToRoi = new Array(this.nVerts).fill(null);
    const roiOrder = [
      'face_cortex',
      'social_perception',
      'visual_fluency',
      'salience_attention',
      'executive_poise',
      'aesthetic_valuation',
    ];
    for (const [k, arr] of Object.entries(meshData.roi_indices || {})) {
      this.roiIndices[k] = new Set(arr);
    }
    for (const rKey of roiOrder) {
      const set = this.roiIndices[rKey];
      if (!set) continue;
      for (const vi of set) {
        if (!this.vertexToRoi[vi]) this.vertexToRoi[vi] = rKey;
      }
    }

    this.emotionIndices = {};
    for (const [k, arr] of Object.entries(meshData.emotion_indices || {})) {
      this.emotionIndices[k] = new Set(arr);
    }
    this.benefitIndices = {};
    for (const [k, arr] of Object.entries(meshData.benefit_indices || {})) {
      this.benefitIndices[k] = new Set(arr);
    }

    this.roiPins = meshData.roi_pins || {};
    this.emotionPins = meshData.emotion_pins || {};
    this.benefitPins = meshData.benefit_pins || {};
    this.roiMeta = meshData.roi_meta || {};
    this.emotionMeta = meshData.emotion_meta || {};
    this.benefitMeta = meshData.benefit_meta || {};

    this.currentValues = new Float32Array(this.nVerts);
    this.peakValues = new Float32Array(this.nVerts);
    this.nodeActVals = new Float32Array(this.nVerts);
    this.peakScale = 0.25;
    this.decodedKeyframes = null;

    this.roiResults = [];
    this.emotionMap = [];
    this.lifeBenefits = [];

    this.currentMode = 'single'; // 'single' | 'compare'
    this.viewLayer = 'emotion'; // 'emotion' | 'benefit' | 'bold'
    this.renderMode = 'glass'; // 'glass' | 'xray' | 'solid'
    this.showTracts = true;
    this.nodeThreshold = 0.0;
    this.selectedNode = null;
    this.beaconLocalCoords = null;
    this.beaconHemi = 'RH';

    this.spotlightRoi = null;
    this.spotlightEmotion = null;
    this.spotlightBenefit = null;
    this.showPins = true;

    // Device capability, viewport & visibility throttling
    this.isMobile =
      Boolean(window.matchMedia?.('(pointer: coarse)')?.matches) ||
      (window.innerWidth || 1024) <= 768;
    this.reducedMotion = Boolean(window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches);
    this.isInViewport = true;
    this.isPageVisible = typeof document !== 'undefined' ? !document.hidden : true;
    this.hasInteracted = false;
    this._shaderStartMs = performance.now();
    this._lastRenderMs = 0;
    this._avgFrameCostMs = 8;

    // Animated Split-Hemisphere medial reveal
    this.splitEnabled = false;
    this.splitOffset = 0;
    this.targetSplitOffset = 0;

    // Live 3D Raycast Probe & Tap Selection
    this.raycaster = new THREE.Raycaster();
    this.pointerNdc = new THREE.Vector2(-9, -9);
    this.pointerActive = false;
    this.isDragging = false;
    this.lastProbeTime = 0;
    this._activePointers = new Set();
    this._downInfo = null;

    this.animTargetPos = null;
    this.waveAnim = null;
    this.pinElements = new Map();
    this.tractMaterials = [];
    this.disposed = false;

    this._initScene();
    this._buildHemisphereMeshes();
    this._buildConnectomeTracts();
    this._buildSelectionBeacon();
    this._bindPointerProbe();
    this._resetColors();
    this.setRenderMode('glass');
    this._startLoop();
  }

  _notifyFirstInteract() {
    if (!this.hasInteracted) {
      this.hasInteracted = true;
      if (this.onFirstInteract) this.onFirstInteract();
    }
  }

  _initScene() {
    const w = Math.max(280, this.container.clientWidth || 500);
    const h = Math.max(240, this.container.clientHeight || 340);

    this.scene = new THREE.Scene();

    this.camera = new THREE.PerspectiveCamera(w / h < 1.32 ? 44 : 35, w / h, 1, 1200);
    this.camera.position.set(...CAMERA_PRESETS.lateral_r.pos);

    this.pixelRatio = Math.min(window.devicePixelRatio || 1, this.isMobile ? 1.5 : 2);
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(this.pixelRatio);
    this.renderer.setSize(w, h);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;
    this.renderer.domElement.style.touchAction = 'none';
    this.container.innerHTML = '';
    this.container.appendChild(this.renderer.domElement);

    // 4-point liquid-glass studio lighting for sculptural sulcal depth & optical sheen
    const hemi = new THREE.HemisphereLight(0xf6f8ff, 0x1e283d, 0.95);
    this.scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfff1e4, 1.38);
    keyLight.position.set(150, 230, 175);
    this.scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0x9ec5ff, 0.88);
    fillLight.position.set(-190, -75, -145);
    this.scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight(0xffcdb8, 0.75);
    rimLight.position.set(-20, -195, 130);
    this.scene.add(rimLight);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.065;
    this.controls.enablePan = false;
    this.controls.rotateSpeed = this.isMobile ? 0.85 : 0.72;
    this.controls.zoomSpeed = this.isMobile ? 0.95 : 0.85;
    this.controls.minDistance = 95;
    this.controls.maxDistance = 350;
    this.controls.autoRotate = !this.reducedMotion;
    this.controls.autoRotateSpeed = 0.45;

    this.controls.addEventListener('start', () => {
      this.controls.autoRotate = false;
      this.animTargetPos = null;
      this.isDragging = true;
      this._hideProbe();
      this._notifyFirstInteract();
    });
    this.controls.addEventListener('end', () => {
      this.isDragging = false;
    });

    this._resizeObserver = new ResizeObserver(() => this._handleResize());
    this._resizeObserver.observe(this.container);

    if (typeof IntersectionObserver !== 'undefined') {
      this._intersectionObserver = new IntersectionObserver(
        (entries) => {
          this.isInViewport = entries[0]?.isIntersecting ?? true;
        },
        { threshold: 0.02 }
      );
      this._intersectionObserver.observe(this.container);
    }

    this._onVisChange = () => {
      this.isPageVisible = !document.hidden;
    };
    document.addEventListener('visibilitychange', this._onVisChange);
  }

  _buildHemisphereMeshes() {
    const allCoords = this.meshData.coords;
    const allFaces = this.meshData.faces;
    const nH = this.nHemi;

    const lhPos = new Float32Array(nH * 3);
    const rhPos = new Float32Array((this.nVerts - nH) * 3);
    for (let i = 0; i < nH * 3; i++) lhPos[i] = allCoords[i];
    for (let i = nH * 3; i < this.nVerts * 3; i++) rhPos[i - nH * 3] = allCoords[i];

    const lhIdx = [];
    const rhIdx = [];
    for (let i = 0; i < allFaces.length; i += 3) {
      const a = allFaces[i];
      const b = allFaces[i + 1];
      const c = allFaces[i + 2];
      if (a < nH && b < nH && c < nH) {
        lhIdx.push(a, b, c);
      } else {
        rhIdx.push(a - nH, b - nH, c - nH);
      }
    }

    const makeHemi = (pos, idx, hemiTag, vertOffset) => {
      const nLocal = Math.floor(pos.length / 3);
      const geo = new THREE.BufferGeometry();
      const colors = new Float32Array(pos.length);
      const colorAttr = new THREE.BufferAttribute(colors, 3);
      geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      geo.setAttribute('color', colorAttr);
      geo.setIndex(new THREE.BufferAttribute(new Uint32Array(idx), 1));
      geo.computeVertexNormals();

      const mat = new THREE.MeshPhysicalMaterial({
        vertexColors: true,
        roughness: 0.38,
        metalness: 0.04,
        clearcoat: 0.36,
        clearcoatRoughness: 0.32,
        sheen: 0.42,
        sheenRoughness: 0.55,
        sheenColor: new THREE.Color(0xffe4d4),
      });

      const mesh = new THREE.Mesh(geo, mat);
      mesh.userData.hemi = hemiTag;
      mesh.userData.vertOffset = vertOffset;

      // Translucent Fresnel X-Ray Glass Shell sharing identical GPU geometry buffers
      const xrayGeo = new THREE.BufferGeometry();
      xrayGeo.setAttribute('position', geo.getAttribute('position'));
      xrayGeo.setAttribute('normal', geo.getAttribute('normal'));
      xrayGeo.setAttribute('aColor', colorAttr);
      xrayGeo.setIndex(geo.getIndex());

      const xrayMat = new THREE.ShaderMaterial({
        vertexShader: XRAY_VERT,
        fragmentShader: XRAY_FRAG,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        side: THREE.FrontSide,
      });
      const xrayMesh = new THREE.Mesh(xrayGeo, xrayMat);
      xrayMesh.userData.hemi = hemiTag;
      xrayMesh.userData.vertOffset = vertOffset;
      xrayMesh.visible = false;

      // Bioluminescent GPU Cortical Point Cloud (all hemisphere vertices in 1 draw call)
      const normArr = geo.getAttribute('normal').array;
      const nodePos = new Float32Array(pos.length);
      for (let k = 0; k < pos.length; k++) {
        nodePos[k] = pos[k] + normArr[k] * 0.55;
      }
      const nodeCol = new Float32Array(pos.length);
      const nodeAct = new Float32Array(nLocal);
      const nodePhase = new Float32Array(nLocal);
      for (let i = 0; i < nLocal; i++) {
        nodePhase[i] = ((i * 0.6180339887) % 1.0) * 6.283185;
      }

      const nodeGeo = new THREE.BufferGeometry();
      const nodeColorAttr = new THREE.BufferAttribute(nodeCol, 3);
      const nodeActAttr = new THREE.BufferAttribute(nodeAct, 1);
      nodeGeo.setAttribute('position', new THREE.BufferAttribute(nodePos, 3));
      nodeGeo.setAttribute('aColor', nodeColorAttr);
      nodeGeo.setAttribute('aAct', nodeActAttr);
      nodeGeo.setAttribute('aPhase', new THREE.BufferAttribute(nodePhase, 1));

      const nodeMat = new THREE.ShaderMaterial({
        uniforms: {
          uTime: { value: 0 },
          uPixelRatio: { value: this.pixelRatio },
          uSizeScale: { value: this.isMobile ? 0.92 : 1.0 },
          uOpacity: { value: 0.94 },
          uThreshold: { value: 0.0 },
          uXray: { value: 0.0 },
        },
        vertexShader: NODE_VERT,
        fragmentShader: NODE_FRAG,
        transparent: true,
        depthWrite: false,
        depthTest: true,
        blending: THREE.AdditiveBlending,
      });

      const points = new THREE.Points(nodeGeo, nodeMat);
      points.frustumCulled = false;

      return { mesh, xrayMesh, points, colorAttr, nodeColorAttr, nodeActAttr, nodeMat };
    };

    const lh = makeHemi(lhPos, lhIdx, 'LH', 0);
    const rh = makeHemi(rhPos, rhIdx, 'RH', nH);

    this.leftMesh = lh.mesh;
    this.rightMesh = rh.mesh;
    this.leftXrayMesh = lh.xrayMesh;
    this.rightXrayMesh = rh.xrayMesh;
    this.leftNodes = lh.points;
    this.rightNodes = rh.points;
    this.leftNodeMat = lh.nodeMat;
    this.rightNodeMat = rh.nodeMat;

    this.lhColorAttr = lh.colorAttr;
    this.rhColorAttr = rh.colorAttr;
    this.lhColorArr = lh.colorAttr.array;
    this.rhColorArr = rh.colorAttr.array;

    this.lhNodeColorAttr = lh.nodeColorAttr;
    this.rhNodeColorAttr = rh.nodeColorAttr;
    this.lhNodeColorArr = lh.nodeColorAttr.array;
    this.rhNodeColorArr = rh.nodeColorAttr.array;

    this.lhNodeActAttr = lh.nodeActAttr;
    this.rhNodeActAttr = rh.nodeActAttr;
    this.lhNodeActArr = lh.nodeActAttr.array;
    this.rhNodeActArr = rh.nodeActAttr.array;

    this.leftGroup = new THREE.Group();
    this.leftGroup.add(this.leftMesh, this.leftXrayMesh, this.leftNodes);

    this.rightGroup = new THREE.Group();
    this.rightGroup.add(this.rightMesh, this.rightXrayMesh, this.rightNodes);

    this.brainGroup = new THREE.Group();
    this.brainGroup.rotation.x = -Math.PI / 2;
    this.brainGroup.add(this.leftGroup);
    this.brainGroup.add(this.rightGroup);
    this.scene.add(this.brainGroup);
  }

  _buildConnectomeTracts() {
    const coords = this.meshData.coords;
    const nH = this.nHemi;
    const sampleAnchors = (roiKey, isRight, maxCount = 5) => {
      const set = this.roiIndices[roiKey];
      const list = [];
      if (set) {
        for (const vi of set) {
          if (isRight ? vi >= nH : vi < nH) list.push(vi);
        }
      }
      if (list.length === 0) return [];
      list.sort((a, b) => a - b);
      const picked = [];
      const count = Math.min(maxCount, list.length);
      for (let k = 0; k < count; k++) {
        const idx = Math.floor(((k + 0.5) / count) * list.length);
        picked.push(list[idx]);
      }
      return picked;
    };

    const makeTractSegments = (curves, segsPerCurve = 14) => {
      const totalSegs = curves.length * segsPerCurve;
      const positions = new Float32Array(totalSegs * 2 * 3);
      const aProgress = new Float32Array(totalSegs * 2);
      const aColor = new Float32Array(totalSegs * 2 * 3);
      const aWeight = new Float32Array(totalSegs * 2);
      const aPhase = new Float32Array(totalSegs * 2);

      let pOff = 0;
      let vOff = 0;
      const ptA = new THREE.Vector3();
      const ptB = new THREE.Vector3();

      for (const spec of curves) {
        const curve = new THREE.QuadraticBezierCurve3(spec.p0, spec.ctrl, spec.p1);
        for (let s = 0; s < segsPerCurve; s++) {
          const t0 = s / segsPerCurve;
          const t1 = (s + 1) / segsPerCurve;
          curve.getPoint(t0, ptA);
          curve.getPoint(t1, ptB);

          positions[pOff] = ptA.x;
          positions[pOff + 1] = ptA.y;
          positions[pOff + 2] = ptA.z;
          positions[pOff + 3] = ptB.x;
          positions[pOff + 4] = ptB.y;
          positions[pOff + 5] = ptB.z;

          aColor[pOff] = spec.rgb[0];
          aColor[pOff + 1] = spec.rgb[1];
          aColor[pOff + 2] = spec.rgb[2];
          aColor[pOff + 3] = spec.rgb[0];
          aColor[pOff + 4] = spec.rgb[1];
          aColor[pOff + 5] = spec.rgb[2];

          aProgress[vOff] = t0;
          aProgress[vOff + 1] = t1;
          aWeight[vOff] = spec.weight;
          aWeight[vOff + 1] = spec.weight;
          aPhase[vOff] = spec.phase;
          aPhase[vOff + 1] = spec.phase;

          pOff += 6;
          vOff += 2;
        }
      }

      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      geo.setAttribute('aProgress', new THREE.BufferAttribute(aProgress, 1));
      geo.setAttribute('aColor', new THREE.BufferAttribute(aColor, 3));
      geo.setAttribute('aWeight', new THREE.BufferAttribute(aWeight, 1));
      geo.setAttribute('aPhase', new THREE.BufferAttribute(aPhase, 1));

      const mat = new THREE.ShaderMaterial({
        uniforms: {
          uTime: { value: 0 },
          uOpacity: { value: 0.62 },
        },
        vertexShader: TRACT_VERT,
        fragmentShader: TRACT_FRAG,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      });

      const lines = new THREE.LineSegments(geo, mat);
      lines.frustumCulled = false;
      return { lines, mat };
    };

    const vecAt = (vi) => new THREE.Vector3(coords[vi * 3], coords[vi * 3 + 1], coords[vi * 3 + 2]);

    const buildHemiCurves = (isRight) => {
      const curves = [];
      let seed = isRight ? 1.7 : 0.3;
      for (const [srcRoi, dstRoi, colorHex] of CONNECTOME_PATHWAYS) {
        const srcList = sampleAnchors(srcRoi, isRight, 5);
        const dstList = sampleAnchors(dstRoi, isRight, 5);
        const count = Math.min(4, srcList.length, dstList.length);
        const rgb = hexToRgb01(colorHex);
        for (let k = 0; k < count; k++) {
          const p0 = vecAt(srcList[k]);
          const p1 = vecAt(dstList[(k + 1) % dstList.length]);
          const mid = p0.clone().add(p1).multiplyScalar(0.5);
          // Alternate deep subcortical fibers with outer cortical-arc fibers
          const archFactor = k % 2 === 0 ? 0.72 : 1.045;
          const ctrl = mid.multiplyScalar(archFactor);
          curves.push({
            p0,
            p1,
            ctrl,
            rgb,
            weight: k % 2 === 0 ? 0.85 : 0.65,
            phase: (seed * 0.6180339) % 1.0,
          });
          seed += 1.0;
        }
      }
      return curves;
    };

    const lhTracts = makeTractSegments(buildHemiCurves(false), 14);
    const rhTracts = makeTractSegments(buildHemiCurves(true), 14);
    this.leftTracts = lhTracts.lines;
    this.rightTracts = rhTracts.lines;
    this.leftTractMat = lhTracts.mat;
    this.rightTractMat = rhTracts.mat;
    this.leftGroup.add(this.leftTracts);
    this.rightGroup.add(this.rightTracts);

    // Corpus callosum inter-hemispheric commissural arcs
    const callosumCurves = [];
    const callosumHubs = [
      ['face_cortex', '#ff8668'],
      ['social_perception', '#4ee2cf'],
      ['visual_fluency', '#72b4ff'],
      ['salience_attention', '#ffb85c'],
      ['executive_poise', '#96b4ff'],
      ['aesthetic_valuation', '#ff85a8'],
    ];
    let cSeed = 0.15;
    for (const [roiKey, colorHex] of callosumHubs) {
      const lhA = sampleAnchors(roiKey, false, 3);
      const rhA = sampleAnchors(roiKey, true, 3);
      const count = Math.min(3, lhA.length, rhA.length);
      const rgb = hexToRgb01(colorHex);
      for (let k = 0; k < count; k++) {
        const p0 = vecAt(lhA[k]);
        const p1 = vecAt(rhA[k]);
        const ctrl = p0.clone().add(p1).multiplyScalar(0.5).multiplyScalar(0.45);
        ctrl.z += 12;
        callosumCurves.push({
          p0,
          p1,
          ctrl,
          rgb,
          weight: 0.72,
          phase: (cSeed * 0.6180339) % 1.0,
        });
        cSeed += 1.0;
      }
    }
    const cc = makeTractSegments(callosumCurves, 14);
    this.callosumTracts = cc.lines;
    this.callosumTractMat = cc.mat;
    this.brainGroup.add(this.callosumTracts);

    this.tractMaterials = [this.leftTractMat, this.rightTractMat, this.callosumTractMat];
  }

  _buildSelectionBeacon() {
    this.beaconGroup = new THREE.Group();
    const core = new THREE.Mesh(
      new THREE.SphereGeometry(1.55, 16, 16),
      new THREE.MeshBasicMaterial({ color: 0xffffff })
    );
    const halo = new THREE.Mesh(
      new THREE.SphereGeometry(3.8, 16, 16),
      new THREE.MeshBasicMaterial({
        color: 0x4ee2cf,
        transparent: true,
        opacity: 0.36,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      })
    );
    this.beaconHalo = halo;
    this.beaconGroup.add(core, halo);
    this.beaconGroup.visible = false;
    this.brainGroup.add(this.beaconGroup);
  }

  _bindPointerProbe() {
    const dom = this.renderer.domElement;

    dom.addEventListener('pointerdown', (e) => {
      this._activePointers.add(e.pointerId);
      if (this._activePointers.size === 1) {
        this._downInfo = {
          x: e.clientX,
          y: e.clientY,
          time: performance.now(),
        };
      } else {
        this._downInfo = null;
      }
    });

    dom.addEventListener('pointercancel', (e) => {
      this._activePointers.delete(e.pointerId);
      this._downInfo = null;
    });

    dom.addEventListener('pointerup', (e) => {
      const wasSingle = this._activePointers.size === 1;
      this._activePointers.delete(e.pointerId);
      const down = this._downInfo;
      this._downInfo = null;
      if (!wasSingle || !down) return;
      const dt = performance.now() - down.time;
      const dist = Math.hypot(e.clientX - down.x, e.clientY - down.y);
      if (dt < 360 && dist < 8) {
        this._notifyFirstInteract();
        this._inspectAtClientPoint(e.clientX, e.clientY);
      }
    });

    dom.addEventListener('dblclick', (e) => {
      const rect = dom.getBoundingClientRect();
      if (rect.width < 10 || rect.height < 10) return;
      const ndc = new THREE.Vector2(
        ((e.clientX - rect.left) / rect.width) * 2 - 1,
        -((e.clientY - rect.top) / rect.height) * 2 + 1
      );
      this.raycaster.setFromCamera(ndc, this.camera);
      const targets =
        this.renderMode === 'xray'
          ? [this.leftXrayMesh, this.rightXrayMesh]
          : [this.leftMesh, this.rightMesh];
      const hits = this.raycaster.intersectObjects(targets, false);
      if (!hits || hits.length === 0) {
        this.setCameraPreset(this.splitEnabled ? 'split_medial' : 'lateral_r');
      }
    });

    if (!this.hoverProbeEl) return;
    dom.addEventListener('pointermove', (e) => {
      if (e.pointerType !== 'mouse' || this.isDragging || !this.parcelIds) return;
      const rect = dom.getBoundingClientRect();
      if (rect.width < 10 || rect.height < 10) return;
      this.pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      this.pointerActive = true;
      this._updateHoverProbe(e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height);
    });
    dom.addEventListener('pointerleave', () => {
      this.pointerActive = false;
      this._hideProbe();
    });
  }

  _inspectAtClientPoint(clientX, clientY) {
    const dom = this.renderer.domElement;
    const rect = dom.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    const ndc = new THREE.Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1
    );
    this.raycaster.setFromCamera(ndc, this.camera);
    const targets =
      this.renderMode === 'xray'
        ? [this.leftXrayMesh, this.rightXrayMesh]
        : [this.leftMesh, this.rightMesh];
    const hits = this.raycaster.intersectObjects(targets, false);
    if (!hits || hits.length === 0) {
      this.clearSelectedNode();
      return;
    }

    const hit = hits[0];
    const obj = hit.object;
    const hemi = obj.userData.hemi || 'RH';
    const vertOffset = obj.userData.vertOffset || 0;
    const localPt = hit.point.clone();
    obj.worldToLocal(localPt);

    const posAttr = obj.geometry.getAttribute('position');
    let bestLocal = hit.face ? hit.face.a : 0;
    if (hit.face) {
      let bestDistSq = Infinity;
      for (const vIdx of [hit.face.a, hit.face.b, hit.face.c]) {
        const dx = posAttr.getX(vIdx) - localPt.x;
        const dy = posAttr.getY(vIdx) - localPt.y;
        const dz = posAttr.getZ(vIdx) - localPt.z;
        const dSq = dx * dx + dy * dy + dz * dz;
        if (dSq < bestDistSq) {
          bestDistSq = dSq;
          bestLocal = vIdx;
        }
      }
    }

    const globalVert = vertOffset + bestLocal;
    const vx = posAttr.getX(bestLocal);
    const vy = posAttr.getY(bestLocal);
    const vz = posAttr.getZ(bestLocal);

    const parcelId = this.parcelIds ? this.parcelIds[globalVert] : 0;
    const meta = this.parcelCatalog[String(parcelId)] || {
      name: 'Cerebral Cortex',
      lobe: 'Cortical',
      system: 'Destrieux Atlas',
    };
    const roiKey = this.vertexToRoi[globalVert] || null;
    const val = this.currentValues[globalVert] || 0;

    let belowCount = 0;
    const vals = this.currentValues;
    for (let i = 0; i < this.nVerts; i++) {
      if (vals[i] <= val) belowCount++;
    }
    const localPct = Math.round((belowCount / Math.max(1, this.nVerts)) * 100);

    const sulc = this.sulcalDepth[globalVert] ?? 0.3;
    const sulcalLabel =
      sulc > 0.65 ? 'Deep Sulcus' : sulc > 0.35 ? 'Sulcal Wall' : 'Gyral Crown';

    const colArr = vertOffset === 0 ? this.lhNodeColorArr : this.rhNodeColorArr;
    const cOff = bestLocal * 3;
    const nodeHex = rgb01ToHex([colArr[cOff], colArr[cOff + 1], colArr[cOff + 2]]);

    this.beaconLocalCoords = [vx, vy, vz];
    this.beaconHemi = hemi;
    this.beaconGroup.position.set(
      vx + (hemi === 'LH' ? -this.splitOffset : this.splitOffset),
      vy,
      vz
    );
    this.beaconHalo.material.color.setRGB(colArr[cOff], colArr[cOff + 1], colArr[cOff + 2]);
    this.beaconGroup.visible = true;

    this.selectedNode = {
      vertexId: globalVert,
      hemi,
      coords: [vx, vy, vz],
      parcelName: meta.name,
      lobe: meta.lobe || meta.system,
      system: meta.system,
      roiKey,
      roiName: roiKey && this.roiMeta[roiKey]?.name ? this.roiMeta[roiKey].name : null,
      val,
      isCompare: this.currentMode === 'compare',
      percentile: localPct,
      sulcalLabel,
      color: nodeHex,
    };

    if (this.onNodeSelect) this.onNodeSelect(this.selectedNode);
  }

  clearSelectedNode() {
    this.selectedNode = null;
    this.beaconLocalCoords = null;
    if (this.beaconGroup) this.beaconGroup.visible = false;
    if (this.onNodeSelect) this.onNodeSelect(null);
  }

  _hideProbe() {
    if (this.hoverProbeEl) this.hoverProbeEl.classList.add('hidden');
  }

  _updateHoverProbe(px, py, w, h) {
    if (!this.hoverProbeEl || !this.parcelIds) return;
    const now = performance.now();
    if (now - this.lastProbeTime < 32) return;
    this.lastProbeTime = now;

    this.raycaster.setFromCamera(this.pointerNdc, this.camera);
    const targets =
      this.renderMode === 'xray'
        ? [this.leftXrayMesh, this.rightXrayMesh]
        : [this.leftMesh, this.rightMesh];
    const hits = this.raycaster.intersectObjects(targets, false);
    if (!hits || hits.length === 0) {
      this._hideProbe();
      return;
    }

    const hit = hits[0];
    const hemi = hit.object.userData.hemi;
    const localVert = hit.face ? hit.face.a : 0;
    const globalVert = hemi === 'RH' ? localVert + this.nHemi : localVert;
    const parcelId = this.parcelIds[globalVert];
    const meta = this.parcelCatalog[String(parcelId)] || {
      name: 'Cerebral Cortex',
      system: 'Destrieux Atlas',
    };
    const val = this.currentValues[globalVert] || 0;
    const valLabel = this.currentMode === 'compare' ? 'Δ BOLD' : 'BOLD';
    const sign = val >= 0 ? '+' : '';

    this.hoverProbeEl.innerHTML =
      `<div class="probe-top"><span class="probe-hemi">${hemi} · #${globalVert}</span><span>${meta.name}</span></div>` +
      `<div class="probe-sub"><span>${meta.system}</span><span class="probe-bold">${valLabel} ${sign}${val.toFixed(3)}</span></div>`;
    this.hoverProbeEl.classList.remove('hidden');

    const tipW = Math.min(264, this.hoverProbeEl.offsetWidth || 230);
    const tipH = this.hoverProbeEl.offsetHeight || 50;
    let tx = px + 14;
    let ty = py - tipH - 10;
    if (tx + tipW > w - 8) tx = Math.max(8, px - tipW - 14);
    if (ty < 8) ty = Math.min(h - tipH - 8, py + 16);
    this.hoverProbeEl.style.transform = `translate3d(${tx.toFixed(0)}px, ${ty.toFixed(0)}px, 0)`;
  }

  _handleResize() {
    if (this.disposed || !this.container) return;
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    if (w < 10 || h < 10) return;
    const aspect = w / h;
    this.camera.fov = aspect < 1.32 ? 44 : 35;
    this.camera.aspect = aspect;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  _setVertexVisual(globalIdx, r, g, b, act = 0.0) {
    const clampedAct = clamp01(act);
    // Boost subtle cool-sapphire luminescence on quiet nodes in 3D cloud so all 20,484 nodes stay legible
    const nr = clampedAct < 0.14 ? Math.min(1, r * 0.88 + 0.04) : r;
    const ng = clampedAct < 0.14 ? Math.min(1, g * 0.94 + 0.06) : g;
    const nb = clampedAct < 0.14 ? Math.min(1, b * 1.08 + 0.12) : b;

    if (globalIdx < this.nHemi) {
      const k = globalIdx * 3;
      this.lhColorArr[k] = r;
      this.lhColorArr[k + 1] = g;
      this.lhColorArr[k + 2] = b;
      this.lhNodeColorArr[k] = nr;
      this.lhNodeColorArr[k + 1] = ng;
      this.lhNodeColorArr[k + 2] = nb;
      this.lhNodeActArr[globalIdx] = clampedAct;
    } else {
      const li = globalIdx - this.nHemi;
      const k = li * 3;
      this.rhColorArr[k] = r;
      this.rhColorArr[k + 1] = g;
      this.rhColorArr[k + 2] = b;
      this.rhNodeColorArr[k] = nr;
      this.rhNodeColorArr[k + 1] = ng;
      this.rhNodeColorArr[k + 2] = nb;
      this.rhNodeActArr[li] = clampedAct;
    }
  }

  _commitColors() {
    this.lhColorAttr.needsUpdate = true;
    this.rhColorAttr.needsUpdate = true;
    this.lhNodeColorAttr.needsUpdate = true;
    this.rhNodeColorAttr.needsUpdate = true;
    this.lhNodeActAttr.needsUpdate = true;
    this.rhNodeActAttr.needsUpdate = true;
  }

  _resetColors() {
    for (let i = 0; i < this.nVerts; i++) {
      const [r, g, b] = singleActivationColor(0, this.sulcalDepth[i]);
      this.nodeActVals[i] = 0.05;
      this._setVertexVisual(i, r, g, b, 0.05);
    }
    this._commitColors();
  }

  _countActiveNodes(threshold = this.nodeThreshold) {
    if (threshold <= 0.005) return this.nVerts;
    let count = 0;
    const vals = this.nodeActVals;
    for (let i = 0; i < this.nVerts; i++) {
      if (vals[i] >= threshold) count++;
    }
    return count;
  }

  _emitStats() {
    if (!this.onStatsChange) return;
    const activeCount = this._countActiveNodes(this.nodeThreshold);
    this.onStatsChange({
      activeCount,
      totalCount: this.nVerts,
      threshold: this.nodeThreshold,
      renderMode: this.renderMode,
    });
  }

  setRenderMode(mode) {
    if (mode !== 'glass' && mode !== 'xray' && mode !== 'solid') return;
    this.renderMode = mode;
    const isXray = mode === 'xray';
    const isSolid = mode === 'solid';

    this.leftMesh.visible = !isXray;
    this.rightMesh.visible = !isXray;
    this.leftXrayMesh.visible = isXray;
    this.rightXrayMesh.visible = isXray;

    this.leftNodes.visible = !isSolid;
    this.rightNodes.visible = !isSolid;
    this.leftNodeMat.depthTest = !isXray;
    this.rightNodeMat.depthTest = !isXray;
    this.leftNodeMat.uniforms.uXray.value = isXray ? 1.0 : 0.0;
    this.rightNodeMat.uniforms.uXray.value = isXray ? 1.0 : 0.0;

    this._syncTractVisibility();
    this._emitStats();
  }

  setTractsVisible(visible) {
    this.showTracts = Boolean(visible);
    this._syncTractVisibility();
  }

  _syncTractVisibility() {
    const visible = this.showTracts && this.renderMode !== 'solid';
    if (this.leftTracts) this.leftTracts.visible = visible;
    if (this.rightTracts) this.rightTracts.visible = visible;
    if (this.callosumTracts) this.callosumTracts.visible = visible;
    const baseOpacity = !visible ? 0.0 : this.renderMode === 'xray' ? 0.96 : 0.68;
    if (this.leftTractMat) this.leftTractMat.uniforms.uOpacity.value = baseOpacity;
    if (this.rightTractMat) this.rightTractMat.uniforms.uOpacity.value = baseOpacity;
    if (this.callosumTractMat) {
      const splitFade = Math.max(0, 1 - this.splitOffset / 14);
      this.callosumTractMat.uniforms.uOpacity.value = baseOpacity * splitFade;
    }
  }

  setNodeThreshold(thresh) {
    this.nodeThreshold = clamp01(Number(thresh) || 0);
    if (this.leftNodeMat) this.leftNodeMat.uniforms.uThreshold.value = this.nodeThreshold;
    if (this.rightNodeMat) this.rightNodeMat.uniforms.uThreshold.value = this.nodeThreshold;
    const stats = {
      activeCount: this._countActiveNodes(this.nodeThreshold),
      totalCount: this.nVerts,
      threshold: this.nodeThreshold,
      renderMode: this.renderMode,
    };
    if (this.onStatsChange) this.onStatsChange(stats);
    return stats;
  }

  setAutoRotate(enabled) {
    if (this.controls) this.controls.autoRotate = Boolean(enabled);
  }

  setSplitHemispheres(enabled) {
    this.splitEnabled = Boolean(enabled);
    this.targetSplitOffset = this.splitEnabled ? 25.0 : 0.0;
    this.setCameraPreset(this.splitEnabled ? 'split_medial' : 'lateral_r');
  }

  setActivations(values, rois = [], emotionMap = [], lifeBenefits = [], keyframes = null) {
    this.stopWave();
    this.currentMode = 'single';
    this.currentValues = Float32Array.from(values);
    this.peakValues = Float32Array.from(values);
    this.peakScale = computeRobustScale(this.peakValues);
    this.decodedKeyframes = decodeKeyframes(keyframes);
    this.roiResults = rois || [];
    this.emotionMap = emotionMap || [];
    this.lifeBenefits = lifeBenefits || [];
    this.spotlightRoi = null;
    this.spotlightEmotion = null;
    this.spotlightBenefit = null;
    this.clearSelectedNode();
    this._rebuildPinElements();
    this._syncTractVisibility();
    this._paint();
  }

  setContrast(deltaValues, spotlightRoi = null) {
    this.stopWave();
    this.currentMode = 'compare';
    this.viewLayer = 'bold';
    this.currentValues = Float32Array.from(deltaValues);
    this.peakValues = Float32Array.from(deltaValues);
    this.peakScale = computeRobustScale(this.peakValues);
    this.decodedKeyframes = null;
    this.spotlightRoi = spotlightRoi;
    this.spotlightEmotion = null;
    this.spotlightBenefit = null;
    this.clearSelectedNode();
    this._rebuildPinElements();
    this._syncTractVisibility();
    this._paint();
  }

  setViewLayer(layer) {
    if (layer !== 'bold' && layer !== 'emotion' && layer !== 'benefit') return;
    this.stopWave();
    this.viewLayer = layer;
    this.spotlightRoi = null;
    this.spotlightEmotion = null;
    this.spotlightBenefit = null;
    this._rebuildPinElements();
    this._paint();
  }

  setPinsVisible(visible) {
    this.showPins = Boolean(visible);
    if (this.pinsOverlayEl) {
      this.pinsOverlayEl.classList.toggle('hidden', !this.showPins);
    }
  }

  setSpotlight(roiKey) {
    this.stopWave();
    if (this.currentMode === 'single') {
      this.viewLayer = 'bold';
      this.spotlightEmotion = null;
      this.spotlightBenefit = null;
    }
    this.spotlightRoi = this.spotlightRoi === roiKey ? null : roiKey;
    this._rebuildPinElements();
    this._paint();
    const preset = this.roiMeta[this.spotlightRoi]?.preset || ROI_TO_PRESET[this.spotlightRoi];
    if (this.spotlightRoi && preset) {
      this.setCameraPreset(preset);
    }
    return this.spotlightRoi;
  }

  setEmotionSpotlight(emoKey) {
    this.stopWave();
    this.viewLayer = 'emotion';
    this.spotlightRoi = null;
    this.spotlightBenefit = null;
    this.spotlightEmotion = this.spotlightEmotion === emoKey ? null : emoKey;
    this._rebuildPinElements();
    this._paint();
    const targetPreset = this.emotionMeta[this.spotlightEmotion]?.preset;
    if (this.spotlightEmotion && targetPreset) {
      this.setCameraPreset(targetPreset);
    }
    return this.spotlightEmotion;
  }

  setBenefitSpotlight(benKey) {
    this.stopWave();
    this.viewLayer = 'benefit';
    this.spotlightRoi = null;
    this.spotlightEmotion = null;
    this.spotlightBenefit = this.spotlightBenefit === benKey ? null : benKey;
    this._rebuildPinElements();
    this._paint();
    const targetPreset = this.benefitMeta[this.spotlightBenefit]?.preset;
    if (this.spotlightBenefit && targetPreset) {
      this.setCameraPreset(targetPreset);
    }
    return this.spotlightBenefit;
  }

  setCameraPreset(presetName) {
    const preset = CAMERA_PRESETS[presetName];
    if (!preset) return;
    this.controls.autoRotate = false;
    this.animTargetPos = new THREE.Vector3(...preset.pos);
    this.controls.target.set(...preset.target);
  }

  scrubToTime(tSec) {
    if (!this.decodedKeyframes || this.currentMode !== 'single') return false;
    if (this.waveAnim) {
      this.waveAnim = null;
    }
    this.viewLayer = 'bold';
    const { times_s, frames } = this.decodedKeyframes;
    const maxT = times_s[times_s.length - 1];
    const clampedT = Math.max(times_s[0], Math.min(maxT, Number(tSec) || 0));
    let f0 = 0;
    for (let i = 0; i < times_s.length - 1; i++) {
      if (clampedT >= times_s[i]) f0 = i;
    }
    const f1 = Math.min(frames.length - 1, f0 + 1);
    const span = Math.max(1e-4, times_s[f1] - times_s[f0]);
    const alpha = f0 === f1 ? 0 : clamp01((clampedT - times_s[f0]) / span);

    const a0 = frames[f0];
    const a1 = frames[f1];
    for (let i = 0; i < this.nVerts; i++) {
      this.currentValues[i] = lerp(a0[i], a1[i], alpha);
    }
    this._paintBoldColors();
    return true;
  }

  restorePeak() {
    this.stopWave();
    this.currentValues = Float32Array.from(this.peakValues);
    this._paint();
  }

  playStimulationWave(keyframes, onTick, onDone) {
    const decoded = this.decodedKeyframes || decodeKeyframes(keyframes);
    if (!decoded) return false;
    this.decodedKeyframes = decoded;
    this.stopWave();
    this.viewLayer = 'bold';
    this.spotlightRoi = null;
    this.spotlightEmotion = null;
    this.spotlightBenefit = null;
    this._rebuildPinElements();

    const durationMs = 5200;
    this.waveAnim = {
      decoded,
      startMs: performance.now(),
      durationMs,
      onTick,
      onDone,
    };
    return true;
  }

  stopWave() {
    if (this.waveAnim) {
      const doneCb = this.waveAnim.onDone;
      this.waveAnim = null;
      this.currentValues = Float32Array.from(this.peakValues);
      this._paint();
      if (doneCb) doneCb();
    }
  }

  _paint() {
    if (this.currentMode === 'single' && this.viewLayer === 'emotion' && this.emotionMap.length > 0) {
      this._paintCircuitLayer(this.emotionMap, this.emotionIndices, this.spotlightEmotion, 'intensity_pct');
    } else if (this.currentMode === 'single' && this.viewLayer === 'benefit' && this.lifeBenefits.length > 0) {
      this._paintCircuitLayer(this.lifeBenefits, this.benefitIndices, this.spotlightBenefit, 'score_100');
    } else {
      this._paintBoldColors();
    }
  }

  _paintBoldColors() {
    const vals = this.currentValues;
    const n = this.nVerts;
    const scale = this.peakScale || computeRobustScale(vals);
    const activeSet = this.spotlightRoi ? this.roiIndices[this.spotlightRoi] : null;
    const isCompare = this.currentMode === 'compare';

    for (let i = 0; i < n; i++) {
      const norm = Math.max(-1, Math.min(1, vals[i] / scale));
      const sulc = this.sulcalDepth[i];
      let [r, g, b] = isCompare
        ? divergingDeltaColor(norm, sulc)
        : singleActivationColor(norm, sulc);
      let act = Math.abs(norm);

      if (activeSet && !activeSet.has(i)) {
        const grey = 0.34 - sulc * 0.14;
        r = lerp(r, grey, 0.74);
        g = lerp(g, grey + 0.015, 0.74);
        b = lerp(b, grey + 0.045, 0.74);
        act *= 0.16;
      }

      this.nodeActVals[i] = act;
      this._setVertexVisual(i, r, g, b, act);
    }
    this._commitColors();
    this._emitStats();
  }

  _paintCircuitLayer(items, indicesMap, spotlightKey, scoreField) {
    const n = this.nVerts;
    const activeSet = spotlightKey ? indicesMap[spotlightKey] : null;

    const accumR = new Float32Array(n);
    const accumG = new Float32Array(n);
    const accumB = new Float32Array(n);
    const accumW = new Float32Array(n);

    for (const item of items) {
      if (spotlightKey && item.key !== spotlightKey) continue;
      const idxSet = indicesMap[item.key];
      if (!idxSet) continue;
      const strength = clamp01(((item[scoreField] || 50) - 18) / 76);
      const boost = spotlightKey === item.key ? Math.max(0.84, strength) : Math.max(0.28, strength);
      const [er, eg, eb] = hexToRgb01(item.color);

      for (const vi of idxSet) {
        accumR[vi] += er * boost;
        accumG[vi] += eg * boost;
        accumB[vi] += eb * boost;
        accumW[vi] += boost;
      }
    }

    for (let i = 0; i < n; i++) {
      const sulc = this.sulcalDepth[i];
      const base = lerpRgb([0.85, 0.88, 0.94], [0.25, 0.30, 0.41], sulc * 0.78);
      let [r, g, b] = base;
      let act = 0.12;

      if (accumW[i] > 1e-4) {
        const tr = accumR[i] / accumW[i];
        const tg = accumG[i] / accumW[i];
        const tb = accumB[i] / accumW[i];
        const mixAmt = clamp01(accumW[i] * 0.86);
        [r, g, b] = lerpRgb(base, [tr, tg, tb], mixAmt);
        const shade = 1.0 - sulc * 0.22;
        r *= shade;
        g *= shade;
        b *= shade;
        act = clamp01(0.28 + accumW[i] * 0.72);
      } else if (activeSet) {
        const grey = 0.34 - sulc * 0.14;
        r = lerp(r, grey, 0.72);
        g = lerp(g, grey + 0.015, 0.72);
        b = lerp(b, grey + 0.045, 0.72);
        act = 0.08;
      }

      this.nodeActVals[i] = act;
      this._setVertexVisual(i, r, g, b, act);
    }
    this._commitColors();
    this._emitStats();
  }

  _rebuildPinElements() {
    if (!this.pinsOverlayEl) return;
    this.pinsOverlayEl.innerHTML = '';
    this.pinElements.clear();

    if (this.currentMode === 'compare') return;

    let items = [];
    if (this.viewLayer === 'emotion' && this.emotionMap.length > 0) {
      const sorted = [...this.emotionMap].sort((a, b) => b.intensity_pct - a.intensity_pct);
      const selected = new Set(sorted.slice(0, 4).map((e) => e.key));
      if (this.spotlightEmotion) selected.add(this.spotlightEmotion);
      items = this.emotionMap
        .filter((e) => selected.has(e.key) && this.emotionPins[e.key])
        .map((e) => ({
          key: e.key,
          kind: 'emotion',
          label: `${e.label} · ${Math.round(e.intensity_pct)}%`,
          color: luminousHex(e.color),
          coords: this.emotionPins[e.key],
          active: this.spotlightEmotion === e.key,
        }));
    } else if (this.viewLayer === 'benefit' && this.lifeBenefits.length > 0) {
      items = this.lifeBenefits
        .filter((b) => this.benefitPins[b.key])
        .map((b) => ({
          key: b.key,
          kind: 'benefit',
          label: `${b.label.split(' ')[0]} · ${Math.round(b.score_100)}`,
          color: luminousHex(b.color),
          coords: this.benefitPins[b.key],
          active: this.spotlightBenefit === b.key,
        }));
    } else if (this.roiResults.length > 0) {
      // Keep clean uncluttered 4 highest-relevance pins + spotlighted ROI
      const sorted = [...this.roiResults].sort((a, b) => b.percentile - a.percentile);
      const selected = new Set(sorted.slice(0, 4).map((r) => r.key));
      if (this.spotlightRoi) selected.add(this.spotlightRoi);
      items = this.roiResults
        .filter((r) => selected.has(r.key) && this.roiPins[r.key])
        .map((r) => ({
          key: r.key,
          kind: 'roi',
          label: `${r.region_code.split(' ')[0]} · ${Math.round(r.percentile)}%`,
          color: luminousHex(r.color || '#c8523d'),
          coords: this.roiPins[r.key],
          active: this.spotlightRoi === r.key,
        }));
    }

    for (const item of items) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `brain-pin${item.active ? ' active' : ''}`;
      btn.dataset.pinKey = item.key;
      btn.dataset.pinKind = item.kind;
      btn.innerHTML = `<span class="pin-dot" style="background:${item.color}"></span><span>${item.label}</span>`;
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        if (this.onPinClick) this.onPinClick(item.kind, item.key);
      });
      this.pinsOverlayEl.appendChild(btn);
      this.pinElements.set(item.key, { el: btn, coords: item.coords });
    }
  }

  _updatePins() {
    if (!this.pinsOverlayEl || !this.showPins || this.pinElements.size === 0) return;
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    if (w < 10 || h < 10) return;

    this.brainGroup.updateMatrixWorld();
    const worldVec = new THREE.Vector3();
    const ndcVec = new THREE.Vector3();
    const camPos = this.camera.position;
    const centerDist = camPos.length();

    const projected = [];
    for (const [key, entry] of this.pinElements.entries()) {
      const xOff = entry.coords[0] < 0 ? -this.splitOffset : this.splitOffset;
      worldVec.set(entry.coords[0] + xOff, entry.coords[1], entry.coords[2]);
      worldVec.applyMatrix4(this.brainGroup.matrixWorld);
      const dist = worldVec.distanceTo(camPos);

      ndcVec.copy(worldVec).project(this.camera);
      const hw = Math.max(46, (entry.el.offsetWidth || 112) * 0.5 + 8);
      const hh = Math.max(14, (entry.el.offsetHeight || 26) * 0.5 + 4);
      const sx = Math.max(hw, Math.min(w - hw, (ndcVec.x * 0.5 + 0.5) * w));
      const sy = Math.max(hh + 4, Math.min(h - hh - 4, (-ndcVec.y * 0.5 + 0.5) * h));
      const isFront = dist < centerDist + 14;

      projected.push({ key, el: entry.el, sx, sy, hw, hh, dist, isFront });
    }

    projected.sort((a, b) => a.dist - b.dist);
    for (let pass = 0; pass < 4; pass++) {
      for (let i = 0; i < projected.length; i++) {
        const pi = projected[i];
        for (let j = 0; j < i; j++) {
          const pj = projected[j];
          const dx = pi.sx - pj.sx;
          const dy = pi.sy - pj.sy;
          const minDx = pi.hw + pj.hw + 6;
          const minDy = pi.hh + pj.hh + 6;
          if (Math.abs(dx) < minDx && Math.abs(dy) < minDy) {
            const roomBelow = (h - pi.hh - 4) - pj.sy;
            const roomAbove = pj.sy - (pi.hh + 4);
            const pushDown = dy >= 0 ? roomBelow >= minDy : roomAbove < minDy;
            pi.sy = pushDown ? pj.sy + minDy : pj.sy - minDy;
            pi.sy = Math.max(pi.hh + 4, Math.min(h - pi.hh - 4, pi.sy));
          }
        }
      }
    }

    for (const p of projected) {
      const clampedX = Math.max(p.hw, Math.min(w - p.hw, p.sx));
      const clampedY = Math.max(p.hh + 4, Math.min(h - p.hh - 4, p.sy));
      p.el.style.transform = `translate3d(${clampedX.toFixed(1)}px, ${clampedY.toFixed(1)}px, 0) translate(-50%, -50%)`;
      p.el.style.opacity = p.isFront ? '1' : '0.32';
      p.el.style.zIndex = p.isFront ? '10' : '2';
    }
  }

  _startLoop() {
    const tick = (now) => {
      if (this.disposed) return;
      requestAnimationFrame(tick);

      if (!this.isInViewport || !this.isPageVisible) {
        return;
      }

      const isInteractive =
        this.isDragging ||
        Boolean(this.waveAnim) ||
        Boolean(this.animTargetPos) ||
        Math.abs(this.splitOffset - this.targetSplitOffset) > 0.05;

      if (!isInteractive && this._avgFrameCostMs > 22) {
        const minGap = Math.min(95, this._avgFrameCostMs * 2.2);
        if (now - this._lastRenderMs < minGap) return;
      }

      const elapsedSec = this.reducedMotion ? 0 : (now - this._shaderStartMs) * 0.001;

      if (this.leftNodeMat) this.leftNodeMat.uniforms.uTime.value = elapsedSec;
      if (this.rightNodeMat) this.rightNodeMat.uniforms.uTime.value = elapsedSec;
      for (const tMat of this.tractMaterials) {
        tMat.uniforms.uTime.value = elapsedSec;
      }

      // Smooth hemisphere split animation across all synchronized layers
      if (Math.abs(this.splitOffset - this.targetSplitOffset) > 0.05) {
        this.splitOffset = lerp(this.splitOffset, this.targetSplitOffset, 0.12);
        this.leftGroup.position.x = -this.splitOffset;
        this.rightGroup.position.x = this.splitOffset;
        if (this.beaconGroup?.visible && this.beaconLocalCoords) {
          this.beaconGroup.position.x =
            this.beaconLocalCoords[0] + (this.beaconHemi === 'LH' ? -this.splitOffset : this.splitOffset);
        }
        this._syncTractVisibility();
      }

      if (this.beaconGroup?.visible && this.beaconHalo && !this.reducedMotion) {
        const s = 1.0 + 0.24 * Math.sin(elapsedSec * 5.0);
        this.beaconHalo.scale.set(s, s, s);
      }

      if (this.waveAnim) {
        const { decoded, startMs, durationMs, onTick, onDone } = this.waveAnim;
        const progress = clamp01((now - startMs) / durationMs);
        const nFrames = decoded.frames.length;
        const fPos = progress * (nFrames - 1);
        const f0 = Math.min(nFrames - 1, Math.floor(fPos));
        const f1 = Math.min(nFrames - 1, f0 + 1);
        const alpha = fPos - f0;

        const a0 = decoded.frames[f0];
        const a1 = decoded.frames[f1];
        for (let i = 0; i < this.nVerts; i++) {
          this.currentValues[i] = lerp(a0[i], a1[i], alpha);
        }
        this._paintBoldColors();

        const tSec = lerp(decoded.times_s[f0], decoded.times_s[f1], alpha);
        if (onTick) onTick(tSec, progress);

        if (progress >= 1.0) {
          this.waveAnim = null;
          this.currentValues = Float32Array.from(this.peakValues);
          this._paint();
          if (onDone) onDone();
        }
      }

      if (this.animTargetPos) {
        this.camera.position.lerp(this.animTargetPos, 0.09);
        if (this.camera.position.distanceTo(this.animTargetPos) < 0.8) {
          this.camera.position.copy(this.animTargetPos);
          this.animTargetPos = null;
        }
      }

      const t0 = performance.now();
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
      this._updatePins();
      const cost = performance.now() - t0;
      this._avgFrameCostMs = this._avgFrameCostMs * 0.85 + cost * 0.15;
      this._lastRenderMs = now;
    };
    requestAnimationFrame(tick);
  }

  captureEmotionMapImage(outW = 540, outH = 420) {
    if (this.disposed || !this.renderer || !this.scene || !this.camera) return null;
    const prevState = {
      viewLayer: this.viewLayer,
      spotlightRoi: this.spotlightRoi,
      spotlightEmotion: this.spotlightEmotion,
      spotlightBenefit: this.spotlightBenefit,
      renderMode: this.renderMode,
      showTracts: this.showTracts,
      nodeThreshold: this.nodeThreshold,
      splitOffset: this.splitOffset,
      targetSplitOffset: this.targetSplitOffset,
      splitEnabled: this.splitEnabled,
      autoRotate: this.controls?.autoRotate,
      camPos: this.camera.position.clone(),
      target: this.controls?.target?.clone(),
      beaconVisible: this.beaconGroup?.visible ?? false,
      animTargetPos: this.animTargetPos ? this.animTargetPos.clone() : null,
    };

    try {
      this.viewLayer = 'emotion';
      this.spotlightRoi = null;
      this.spotlightEmotion = null;
      this.spotlightBenefit = null;
      this.splitEnabled = false;
      this.splitOffset = 0;
      this.targetSplitOffset = 0;
      this.leftGroup.position.x = 0;
      this.rightGroup.position.x = 0;
      if (this.beaconGroup) this.beaconGroup.visible = false;
      this.nodeThreshold = 0;
      if (this.leftNodeMat) this.leftNodeMat.uniforms.uThreshold.value = 0;
      if (this.rightNodeMat) this.rightNodeMat.uniforms.uThreshold.value = 0;
      this.setRenderMode('glass');
      this.showTracts = true;
      this._syncTractVisibility();
      this._paint();

      this.animTargetPos = null;
      if (this.controls) {
        this.controls.autoRotate = false;
        this.controls.target.set(0, 0, 0);
      }
      this.camera.position.set(196, 26, 48);
      this.camera.lookAt(0, 0, 0);
      this.renderer.render(this.scene, this.camera);

      const src = this.renderer.domElement;
      const outCanvas = document.createElement('canvas');
      outCanvas.width = outW;
      outCanvas.height = outH;
      const ctx = outCanvas.getContext('2d');
      const sw = src.width || outW;
      const sh = src.height || outH;
      const scale = Math.min(outW / sw, outH / sh);
      const dw = sw * scale;
      const dh = sh * scale;
      ctx.drawImage(src, 0, 0, sw, sh, (outW - dw) * 0.5, (outH - dh) * 0.5, dw, dh);
      return outCanvas;
    } catch (_err) {
      return null;
    } finally {
      this.viewLayer = prevState.viewLayer;
      this.spotlightRoi = prevState.spotlightRoi;
      this.spotlightEmotion = prevState.spotlightEmotion;
      this.spotlightBenefit = prevState.spotlightBenefit;
      this.splitEnabled = prevState.splitEnabled;
      this.splitOffset = prevState.splitOffset;
      this.targetSplitOffset = prevState.targetSplitOffset;
      this.leftGroup.position.x = -this.splitOffset;
      this.rightGroup.position.x = this.splitOffset;
      if (this.beaconGroup) this.beaconGroup.visible = prevState.beaconVisible;
      this.nodeThreshold = prevState.nodeThreshold;
      if (this.leftNodeMat) this.leftNodeMat.uniforms.uThreshold.value = this.nodeThreshold;
      if (this.rightNodeMat) this.rightNodeMat.uniforms.uThreshold.value = this.nodeThreshold;
      this.setRenderMode(prevState.renderMode);
      this.showTracts = prevState.showTracts;
      this._syncTractVisibility();
      this._paint();
      this.camera.position.copy(prevState.camPos);
      if (this.controls && prevState.target) {
        this.controls.target.copy(prevState.target);
        this.controls.autoRotate = Boolean(prevState.autoRotate);
        this.controls.update();
      }
      this.animTargetPos = prevState.animTargetPos;
      this.renderer.render(this.scene, this.camera);
    }
  }

  dispose() {
    this.disposed = true;
    this._resizeObserver?.disconnect();
    this._intersectionObserver?.disconnect();
    if (this._onVisChange) {
      document.removeEventListener('visibilitychange', this._onVisChange);
    }
    this.controls?.dispose();
    this.renderer?.dispose();
  }
}

export function renderTimelineSvg(svgEl, timeline, activeTimeSec = null) {
  if (!svgEl || !timeline || !timeline.times_s) return;
  const times = timeline.times_s;
  const seriesSpecs = [
    { key: 'face_cortex', color: '#ff8668' },
    { key: 'social_perception', color: '#4ee2cf' },
    { key: 'visual_fluency', color: '#72b4ff' },
    { key: 'salience_attention', color: '#ffb85c' },
    { key: 'executive_poise', color: '#96b4ff' },
    { key: 'aesthetic_valuation', color: '#ff85a8' },
  ];

  let minV = Infinity;
  let maxV = -Infinity;
  for (const s of seriesSpecs) {
    const arr = timeline[s.key] || [];
    for (const v of arr) {
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
  }
  if (!Number.isFinite(minV) || maxV - minV < 1e-4) {
    minV = -0.3;
    maxV = 0.3;
  }
  const pad = (maxV - minV) * 0.14;
  minV -= pad;
  maxV += pad;

  const w = 420;
  const h = 68;
  const xAt = (t) => (t / Math.max(1, times[times.length - 1])) * (w - 14) + 7;
  const yAt = (v) => h - 6 - ((v - minV) / (maxV - minV)) * (h - 12);

  // Subtle shaded stimulus window (t = 2s..7s)
  const sx0 = xAt(2);
  const sx1 = xAt(7);
  let html = `<rect x="${sx0.toFixed(1)}" y="2" width="${(sx1 - sx0).toFixed(1)}" height="${h - 4}" rx="4" fill="rgba(255,134,104,0.14)" />`;

  const zeroY = yAt(0);
  if (zeroY > 4 && zeroY < h - 4) {
    html += `<line x1="7" y1="${zeroY.toFixed(1)}" x2="${w - 7}" y2="${zeroY.toFixed(1)}" stroke="rgba(255,255,255,0.22)" stroke-dasharray="3 3" />`;
  }

  for (const s of seriesSpecs) {
    const arr = timeline[s.key];
    if (!arr || arr.length !== times.length) continue;
    const pts = arr.map((v, i) => `${xAt(times[i]).toFixed(1)},${yAt(v).toFixed(1)}`).join(' ');
    html += `<polyline fill="none" stroke="${s.color}" stroke-width="1.95" stroke-linecap="round" stroke-linejoin="round" points="${pts}" opacity="0.94" />`;
  }

  if (activeTimeSec !== null && Number.isFinite(activeTimeSec)) {
    const px = xAt(Math.max(0, Math.min(times[times.length - 1], activeTimeSec)));
    html += `<line x1="${px.toFixed(1)}" y1="2" x2="${px.toFixed(1)}" y2="${h - 2}" stroke="#ffffff" stroke-width="1.6" stroke-dasharray="2 2" opacity="0.92" />`;
    html += `<circle cx="${px.toFixed(1)}" cy="6" r="3" fill="#ff8668" />`;
  }

  svgEl.innerHTML = html;
}
