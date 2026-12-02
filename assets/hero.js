// Hero point cloud: one particle system that morphs between a chest (lungs), a white
// blood cell and a brain, the three cases shown live further down the page.
// WebGL through three.js when available; the same simulation drawn on a 2D canvas otherwise.
// Animation always runs while the hero is on screen.

const N = 2600;
const HOLD = 4.6;
const MORPH = 1.7;
export const SHAPES = [
  { key: 'tb', label: 'Chest X-ray', model: 'TBFuseFormer', color: [0.37, 0.92, 0.83] },
  { key: 'wbc', label: 'Blood smear', model: 'Attention-guided WBC fusion', color: [0.96, 0.55, 0.78] },
  { key: 'mri', label: 'Brain MRI', model: 'Illustrative segmentation', color: [0.66, 0.6, 1.0] },
];

function seeded(seed) {
  return () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}

function lungs(rnd) {
  const out = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    let x, y, z;
    if (i % 13 === 0) {
      // trachea and bronchi
      const t = rnd();
      if (t < 0.5) { x = 0; y = 1.25 + t * 1.6; z = 0; }
      else { const d = rnd() < 0.5 ? -1 : 1, u = (t - 0.5) * 2; x = d * 0.55 * u; y = 1.25 - 0.6 * u; z = 0.05 * u; }
      const a = rnd() * Math.PI * 2;
      x += 0.09 * Math.cos(a); z += 0.09 * Math.sin(a);
    } else {
      const d = i % 2 ? 1 : -1;
      const t = rnd(), a = rnd() * Math.PI * 2;
      const radius = Math.pow(Math.max(0, Math.sin(Math.PI * Math.pow(t, 0.55))), 0.55) * (1.05 - 0.12 * t);
      const inner = Math.max(0, -d * Math.cos(a));
      const notch = (d === 1 ? 0.22 : 0.08) * inner * Math.exp(-Math.pow((t - 0.47) / 0.19, 2));
      const shell = 0.82 + 0.18 * Math.sqrt(rnd());
      x = d * (0.62 + 0.12 * (1 - t)) + 0.72 * radius * Math.cos(a) * shell + d * notch;
      y = -1.75 + 3.2 * t;
      z = 0.72 * radius * Math.sin(a) * shell;
    }
    out.set([x, y, z], i * 3);
  }
  return out;
}

function cell(rnd) {
  const out = new Float32Array(N * 3);
  const lobes = [[-0.42, 0.08, 0.35], [0.05, 0.38, 0.45], [0.47, -0.06, 0.38]];
  for (let i = 0; i < N; i++) {
    const u = rnd(), a = rnd() * Math.PI * 2, b = Math.acos(2 * rnd() - 1);
    let p;
    if (u < 0.5) {
      const r = 0.96 + 0.04 * rnd();
      p = [1.55 * r * Math.sin(b) * Math.cos(a), 1.25 * r * Math.cos(b), 1.4 * r * Math.sin(b) * Math.sin(a)];
    } else if (u < 0.86) {
      const c = lobes[i % 3], r = Math.cbrt(rnd());
      p = [c[0] + 0.42 * r * Math.sin(b) * Math.cos(a), c[1] + 0.4 * r * Math.cos(b), c[2] + 0.34 * r * Math.sin(b) * Math.sin(a)];
    } else {
      const r = Math.cbrt(rnd()) * 0.9;
      p = [1.5 * r * Math.sin(b) * Math.cos(a), 1.2 * r * Math.cos(b), 1.35 * r * Math.sin(b) * Math.sin(a)];
    }
    out.set(p, i * 3);
  }
  return out;
}

function brain(rnd) {
  const out = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    if (i % 17 === 0) {
      const t = rnd(), a = rnd() * Math.PI * 2;
      out.set([0.12 * Math.cos(a), -0.7 - 1.0 * t, -0.25 + 0.12 * Math.sin(a) - 0.2 * t], i * 3);
      continue;
    }
    const d = i % 2 ? 1 : -1;
    const a = rnd() * Math.PI * 2, b = Math.acos(2 * rnd() - 1);
    const gyri = 1 + 0.07 * Math.sin(9 * b + 3 * a) * Math.sin(7 * a);
    const r = gyri * (0.93 + 0.07 * rnd());
    let x = 0.78 * r * Math.sin(b) * Math.cos(a), y = 1.05 * r * Math.cos(b), z = 1.35 * r * Math.sin(b) * Math.sin(a);
    if (d * x < -0.62) x = -d * 0.62 + (x + d * 0.62) * 0.15; // flatten the medial wall
    out.set([x + d * 0.66, y + 0.15, z], i * 3);
  }
  return out;
}

export function buildShapes(seed = 20260) {
  const rnd = seeded(seed);
  return [lungs(rnd), cell(rnd), brain(rnd)];
}

const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

/** Advance the simulation to time t (seconds). Writes positions and colors; returns the shape index on show. */
export function simulate(shapes, t, positions, colors) {
  const cycle = HOLD + MORPH;
  const k = Math.floor(t / cycle);
  const local = t - k * cycle;
  const from = k % 3, to = (k + 1) % 3;
  const m = local < HOLD ? 0 : ease((local - HOLD) / MORPH);
  const A = shapes[from], B = shapes[to];
  const ca = SHAPES[from].color, cb = SHAPES[to].color;
  const scanY = 1.9 * Math.sin(t * 0.9);
  for (let i = 0; i < N; i++) {
    const j = i * 3;
    // Particles leave their shape mid-morph along a small swirl, then settle.
    const swirl = Math.sin(m * Math.PI) * 0.35;
    const ang = (i % 7) * 0.9 + t;
    const x = A[j] + (B[j] - A[j]) * m + swirl * Math.cos(ang);
    const y = A[j + 1] + (B[j + 1] - A[j + 1]) * m + 0.02 * Math.sin(t * 1.3 + i);
    const z = A[j + 2] + (B[j + 2] - A[j + 2]) * m + swirl * Math.sin(ang);
    positions[j] = x; positions[j + 1] = y; positions[j + 2] = z;
    const glow = 0.55 + 1.1 * Math.exp(-Math.pow((y - scanY) / 0.16, 2));
    for (let c = 0; c < 3; c++) colors[j + c] = Math.min(1, (ca[c] + (cb[c] - ca[c]) * m) * glow);
  }
  return { index: m < 0.5 ? from : to, scanY, morph: m };
}

function updateLabel(el, index) {
  if (!el || el.dataset.index === String(index)) return;
  el.dataset.index = String(index);
  const s = SHAPES[index];
  const name = el.querySelector('[data-hero="name"]');
  const model = el.querySelector('[data-hero="model"]');
  if (name) name.textContent = s.label;
  if (model) model.textContent = s.model;
  el.querySelectorAll('[data-hero-dot]').forEach((d) => d.classList.toggle('on', Number(d.dataset.heroDot) === index));
}

function sprite(THREE) {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const g = c.getContext('2d');
  const grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grad.addColorStop(0, 'rgba(255,255,255,1)');
  grad.addColorStop(0.35, 'rgba(255,255,255,.55)');
  grad.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = grad;
  g.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function ringPoints(THREE, radius, segments = 128) {
  const pts = [];
  for (let i = 0; i <= segments; i++) {
    const a = (i / segments) * Math.PI * 2;
    pts.push(new THREE.Vector3(Math.cos(a) * radius, 0, Math.sin(a) * radius));
  }
  return new THREE.BufferGeometry().setFromPoints(pts);
}

function startWebGL(THREE, canvas, label, shapes) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 100);
  camera.position.set(0, 0.2, 8.4);

  const group = new THREE.Group();
  scene.add(group);
  const geo = new THREE.BufferGeometry();
  const positions = new Float32Array(N * 3), colors = new Float32Array(N * 3);
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3).setUsage(THREE.DynamicDrawUsage));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3).setUsage(THREE.DynamicDrawUsage));
  const mat = new THREE.PointsMaterial({
    size: 0.075, map: sprite(THREE), vertexColors: true, transparent: true,
    depthWrite: false, blending: THREE.AdditiveBlending, sizeAttenuation: true,
  });
  group.add(new THREE.Points(geo, mat));

  const ringMat = new THREE.LineBasicMaterial({ color: 0x5eead4, transparent: true, opacity: 0.35 });
  const rings = [2.45, 2.75].map((r, i) => {
    const line = new THREE.LineLoop(ringPoints(THREE, r), ringMat.clone());
    line.material.opacity = i ? 0.18 : 0.32;
    line.rotation.x = i ? 1.2 : 1.45;
    line.rotation.z = i ? 0.4 : -0.2;
    scene.add(line);
    return line;
  });
  const scan = new THREE.LineLoop(ringPoints(THREE, 2.1), new THREE.LineBasicMaterial({ color: 0xbffcf0, transparent: true, opacity: 0.55 }));
  group.add(scan);

  const pointer = { x: 0, y: 0, tx: 0, ty: 0 };
  window.addEventListener('pointermove', (e) => {
    pointer.tx = (e.clientX / innerWidth - 0.5) * 2;
    pointer.ty = (e.clientY / innerHeight - 0.5) * 2;
  }, { passive: true });

  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.position.z = w / h < 0.9 ? 10.2 : 8.4;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(canvas);
  resize();

  let visible = true, frame = 0, t0 = performance.now();
  new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (visible && !frame) frame = requestAnimationFrame(loop); }).observe(canvas);
  function loop(now) {
    frame = 0;
    if (!visible) return;
    const t = Math.max(0, (now - t0) / 1000);
    const info = simulate(shapes, t, positions, colors);
    geo.attributes.position.needsUpdate = true;
    geo.attributes.color.needsUpdate = true;
    pointer.x += (pointer.tx - pointer.x) * 0.04;
    pointer.y += (pointer.ty - pointer.y) * 0.04;
    group.rotation.y = t * 0.22 + pointer.x * 0.45;
    group.rotation.x = -0.08 + pointer.y * 0.18;
    scan.position.y = info.scanY;
    rings[0].rotation.z = -0.2 + t * 0.15;
    rings[1].rotation.y = t * -0.1;
    const c = SHAPES[info.index].color;
    rings.forEach((r) => r.material.color.setRGB(c[0], c[1], c[2]));
    updateLabel(label, info.index);
    renderer.render(scene, camera);
    canvas.dataset.frames = String(Number(canvas.dataset.frames || 0) + 1);
    frame = requestAnimationFrame(loop);
  }
  frame = requestAnimationFrame(loop);
  return 'webgl';
}

function start2D(canvas, label, shapes) {
  const g = canvas.getContext('2d');
  if (!g) return 'none';
  const positions = new Float32Array(N * 3), colors = new Float32Array(N * 3);
  let visible = true, frame = 0;
  const t0 = performance.now();
  new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (visible && !frame) frame = requestAnimationFrame(loop); }).observe(canvas);
  function loop(now) {
    frame = 0;
    if (!visible) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const t = Math.max(0, (now - t0) / 1000);
    const info = simulate(shapes, t, positions, colors);
    const rot = t * 0.22, cr = Math.cos(rot), sr = Math.sin(rot);
    const scale = Math.min(w, h) / 6.2, cx = w / 2, cy = h / 2;
    g.globalCompositeOperation = 'lighter';
    for (let i = 0; i < N; i++) {
      const j = i * 3, x = positions[j], y = positions[j + 1], z = positions[j + 2];
      const rx = x * cr + z * sr, rz = -x * sr + z * cr;
      const p = 6 / (6 - rz);
      const s = Math.max(1, 1.6 * p);
      g.fillStyle = `rgba(${(colors[j] * 255) | 0},${(colors[j + 1] * 255) | 0},${(colors[j + 2] * 255) | 0},.55)`;
      g.fillRect(cx + rx * scale * p - s / 2, cy - y * scale * p - s / 2, s, s);
    }
    g.globalCompositeOperation = 'source-over';
    updateLabel(label, info.index);
    canvas.dataset.frames = String(Number(canvas.dataset.frames || 0) + 1);
    frame = requestAnimationFrame(loop);
  }
  frame = requestAnimationFrame(loop);
  return '2d';
}

export async function startHero(canvas, label) {
  const shapes = buildShapes();
  try {
    const THREE = await import('./vendor/three.module.min.js');
    canvas.dataset.renderer = startWebGL(THREE, canvas, label, shapes);
  } catch (err) {
    // No WebGL (or the module failed to load): swap in a fresh canvas for the 2D renderer,
    // since a canvas that already tried for a WebGL context cannot return a 2D one.
    const fresh = canvas.cloneNode(false);
    canvas.replaceWith(fresh);
    fresh.dataset.renderer = start2D(fresh, label, shapes);
    fresh.dataset.fallbackReason = String(err && err.message ? err.message : err).slice(0, 120);
  }
}
