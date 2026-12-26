/**
 * Escena multicapa 3D en Three.js para Vector Atlas 3D (HNSW).
 * Dibuja los planos translúcidos de cada capa (Capa 0..3), nodos proyectados vía PCA
 * desde R^D a 3D coloreados por dominio, aristas de grafo, ejes verticales entre capas
 * y la trayectoria animada paso a paso de búsqueda HNSW.
 */

import { DOMAINS } from './datasets.js';
import { I18N } from './i18n.js';

const LAYER_GAP = 10.5;

function prefersReducedMotion() {
  return typeof window !== 'undefined' && typeof window.matchMedia === 'function'
    ? window.matchMedia('(prefers-reduced-motion: reduce)').matches
    : false;
}

function makeLayerLabel(text, dark) {
  const c = document.createElement('canvas');
  c.width = 440;
  c.height = 72;
  const ctx = c.getContext('2d');
  ctx.font = '600 26px "IBM Plex Mono", monospace';
  ctx.fillStyle = dark ? '#ece7dc' : '#171511';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 12, 36);
  const tex = new window.THREE.CanvasTexture(c);
  const mat = new window.THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
  const sp = new window.THREE.Sprite(mat);
  sp.scale.set(11, 1.8, 1);
  return sp;
}

function nodeY(node, layer) {
  const py = Number.isFinite(node?.meta?.py) ? node.meta.py : 0.4;
  return layer * LAYER_GAP + (layer === 0 ? py : py * 0.55);
}

export class HNSWScene3D {
  constructor(container, callbacks) {
    this.container = container;
    this.callbacks = callbacks;
    this.index = null;
    this.dark = false;
    this.lang = 'es';
    this.showEdges = true;
    this.autoOrbit = false;
    this.isWebGL = false;

    this.target = { x: 0, y: 11, z: 0 };
    this.desiredTarget = { x: 0, y: 11, z: 0 };
    this.spherical = { radius: 52, theta: 0.65, phi: 1.05 };
    this.desiredSpherical = { radius: 52, theta: 0.65, phi: 1.05 };

    this._nodeMeshes = [];
    this._edgeGroup = null;
    this._traceGroup = null;
    this._sweepGroup = null;
    this._sweepUntil = 0;
    this._beacon = null;
    this._currentSearch = null;
    this._stepIdx = 0;

    this._initRenderer();
    this._bindPointer();
    this._startLoop();
  }

  _initRenderer() {
    const THREE = window.THREE;
    try {
      if (!THREE) throw new Error('THREE no disponible');
      this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      this.canvas = this.renderer.domElement;
      this.canvas.style.width = '100%';
      this.canvas.style.height = '100%';
      this.canvas.style.display = 'block';
      this.container.innerHTML = '';
      this.container.appendChild(this.canvas);

      this.scene = new THREE.Scene();
      this.camera = new THREE.PerspectiveCamera(45, 16 / 10, 0.5, 320);
      this.raycaster = new THREE.Raycaster();
      this.pointerNdc = new THREE.Vector2(-9, -9);

      this.scene.add(new THREE.HemisphereLight(0xffffff, 0x888074, 0.9));
      const dir = new THREE.DirectionalLight(0xfff8ec, 0.85);
      dir.position.set(28, 52, 32);
      this.scene.add(dir);

      this.graphGroup = new THREE.Group();
      this.traceGroup = new THREE.Group();
      this.sweepGroup = new THREE.Group();
      this.scene.add(this.graphGroup);
      this.scene.add(this.traceGroup);
      this.scene.add(this.sweepGroup);

      this.isWebGL = true;
      this.applyTheme(this.dark);
    } catch {
      this.isWebGL = false;
      this.canvas = document.createElement('canvas');
      this.canvas.style.width = '100%';
      this.canvas.style.height = '100%';
      this.canvas.style.display = 'block';
      this.container.innerHTML = '';
      this.container.appendChild(this.canvas);
    }

    this.resize();
    window.addEventListener('resize', () => this.resize());
  }

  resize() {
    const w = Math.max(200, this.container.clientWidth || 780);
    const h = Math.max(240, this.container.clientHeight || 460);
    if (this.isWebGL) {
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h, false);
    } else {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
      this._draw2DFallback();
    }
  }

  setLanguage(lang) {
    this.lang = lang === 'en' ? 'en' : 'es';
    if (this.index) {
      this.setIndex(this.index);
      if (this._currentSearch) this.renderSearchStep(this._currentSearch, this._stepIdx);
    }
  }

  applyTheme(dark) {
    this.dark = Boolean(dark);
    if (!this.isWebGL) {
      this._draw2DFallback();
      return;
    }
    const hex = this.dark ? 0x141311 : 0xf2ede2;
    this.scene.background = new window.THREE.Color(hex);
    if (this.index) {
      this.setIndex(this.index);
      if (this._currentSearch) this.renderSearchStep(this._currentSearch, this._stepIdx);
    }
  }

  _bindPointer() {
    let dragging = false;
    let downX = 0;
    let downY = 0;
    let lastX = 0;
    let lastY = 0;

    this.canvas.addEventListener('pointerdown', (ev) => {
      dragging = true;
      downX = lastX = ev.clientX;
      downY = lastY = ev.clientY;
      this.autoOrbit = false;
    });

    window.addEventListener('pointermove', (ev) => {
      const rect = this.canvas.getBoundingClientRect();
      if (this.isWebGL && rect.width > 0) {
        this.pointerNdc.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
        this.pointerNdc.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      }
      if (!dragging) return;
      const dx = ev.clientX - lastX;
      const dy = ev.clientY - lastY;
      lastX = ev.clientX;
      lastY = ev.clientY;
      this.desiredSpherical.theta -= dx * 0.0065;
      this.desiredSpherical.phi = Math.max(0.22, Math.min(1.45, this.desiredSpherical.phi - dy * 0.0055));
    });

    window.addEventListener('pointerup', (ev) => {
      if (!dragging) return;
      dragging = false;
      if (Math.hypot(ev.clientX - downX, ev.clientY - downY) < 6 && this.isWebGL && this._nodeMeshes.length) {
        this.raycaster.setFromCamera(this.pointerNdc, this.camera);
        const hits = this.raycaster.intersectObjects(this._nodeMeshes, false);
        if (hits.length) {
          this.callbacks.onSelectNode?.(hits[0].object.userData.nodeId);
        }
      }
    });

    this.canvas.addEventListener(
      'wheel',
      (ev) => {
        ev.preventDefault();
        this.desiredSpherical.radius = Math.max(
          20,
          Math.min(115, this.desiredSpherical.radius * (ev.deltaY > 0 ? 1.09 : 0.92))
        );
      },
      { passive: false }
    );
  }

  _clearGroup(g) {
    while (g.children.length) {
      const ch = g.children.pop();
      ch.traverse?.((o) => {
        if (o.geometry) o.geometry.dispose();
        if (o.material) {
          if (Array.isArray(o.material)) o.material.forEach((m) => m.dispose());
          else o.material.dispose();
        }
      });
    }
  }

  setShowEdges(show) {
    this.showEdges = show;
    if (this._edgeGroup) this._edgeGroup.visible = show;
    if (!this.isWebGL) this._draw2DFallback();
  }

  setIndex(index) {
    this.index = index;
    if (!this.isWebGL) {
      this._draw2DFallback();
      return;
    }
    const THREE = window.THREE;
    this._clearGroup(this.graphGroup);
    this._clearGroup(this.traceGroup);
    this._nodeMeshes = [];

    const maxL = Math.max(0, index.maxLevel);
    this.desiredTarget.y = (maxL * LAYER_GAP) / 2;

    // 1. Planos de cristal por capa
    const planeSize = 36;
    for (let l = 0; l <= maxL; l++) {
      const y = l * LAYER_GAP;
      const geo = new THREE.PlaneGeometry(planeSize, planeSize);
      geo.rotateX(-Math.PI / 2);
      const mat = new THREE.MeshBasicMaterial({
        color: this.dark ? 0x2a2722 : 0xffffff,
        transparent: true,
        opacity: this.dark ? 0.32 : 0.48,
        side: THREE.DoubleSide,
      });
      const plane = new THREE.Mesh(geo, mat);
      plane.position.y = y - 0.08;
      this.graphGroup.add(plane);

      const borderGeo = new THREE.EdgesGeometry(new THREE.BoxGeometry(planeSize, 0.05, planeSize));
      const borderMat = new THREE.LineBasicMaterial({
        color: this.dark ? 0x5c5549 : 0xbdb5a6,
        transparent: true,
        opacity: 0.65,
      });
      const frame = new THREE.LineSegments(borderGeo, borderMat);
      frame.position.y = y - 0.08;
      this.graphGroup.add(frame);

      const L = I18N[this.lang] || I18N.es;
      const labelText = l === 0 ? L.layer0 : l === 1 ? L.layer1 : L.layerN.replace('{l}', String(l));
      const lbl = makeLayerLabel(labelText, this.dark);
      lbl.position.set(-planeSize / 2 + 5.7, y + 0.9, -planeSize / 2 + 1.2);
      this.graphGroup.add(lbl);
    }

    // 2. Aristas del grafo por capa + ejes verticales entre capas
    const edgeGroup = new THREE.Group();
    edgeGroup.visible = this.showEdges;
    for (let l = 0; l <= maxL; l++) {
      const pts = [];
      for (const n of index.nodes) {
        if (n.level < l) continue;
        const ny = nodeY(n, l);
        for (const nbId of n.neighbors[l]) {
          if (nbId <= n.id) continue;
          const nb = index.nodes[nbId];
          pts.push(n.meta.px, ny, n.meta.pz, nb.meta.px, nodeY(nb, l), nb.meta.pz);
        }
      }
      if (pts.length) {
        const geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
        const mat = new THREE.LineBasicMaterial({
          color: l === 0 ? (this.dark ? 0x575249 : 0xc0b7a6) : this.dark ? 0x5c98dc : 0x1b4d89,
          transparent: true,
          opacity: l === 0 ? 0.24 : 0.56,
        });
        edgeGroup.add(new THREE.LineSegments(geo, mat));
      }
    }

    // Pilares verticales conectando el mismo vector a través de sus capas
    const shaftPts = [];
    for (const n of index.nodes) {
      if (n.level > 0) {
        shaftPts.push(n.meta.px, nodeY(n, 0), n.meta.pz, n.meta.px, nodeY(n, n.level), n.meta.pz);
      }
    }
    if (shaftPts.length) {
      const sGeo = new THREE.BufferGeometry();
      sGeo.setAttribute('position', new THREE.Float32BufferAttribute(shaftPts, 3));
      const sMat = new THREE.LineBasicMaterial({
        color: this.dark ? 0x877f72 : 0x999082,
        transparent: true,
        opacity: 0.35,
      });
      edgeGroup.add(new THREE.LineSegments(sGeo, sMat));
    }
    this._edgeGroup = edgeGroup;
    this.graphGroup.add(edgeGroup);

    // 3. Esferas de nodos por capa (tamaño ligeramente adaptado a N)
    const radiusScale = index.nodes.length > 320 ? 0.34 : 0.42;
    const sphereGeo = new THREE.SphereGeometry(radiusScale, 11, 9);
    const matCache = new Map();
    const matFor = (domId) => {
      if (!matCache.has(domId)) {
        const dom = DOMAINS[domId % DOMAINS.length];
        const hex = parseInt((this.dark ? dom.darkColor : dom.color).slice(1), 16);
        matCache.set(domId, new THREE.MeshStandardMaterial({ color: hex, roughness: 0.45, metalness: 0.1 }));
      }
      return matCache.get(domId);
    };

    for (const n of index.nodes) {
      const mat = matFor(n.meta.domain ?? 0);
      for (let l = 0; l <= n.level; l++) {
        const mesh = new THREE.Mesh(sphereGeo, mat);
        mesh.position.set(n.meta.px, nodeY(n, l), n.meta.pz);
        if (l > 0) mesh.scale.setScalar(1.22);
        mesh.userData = { nodeId: n.id, layer: l };
        this.graphGroup.add(mesh);
        this._nodeMeshes.push(mesh);
      }
    }
  }

  /** Dibuja el recorrido HNSW hasta el paso `stepIdx` (saltos expreso, descensos y ganadores Top-K). */
  renderSearchStep(searchResult, stepIdx) {
    this._currentSearch = searchResult;
    this._stepIdx = stepIdx;
    if (!this.isWebGL) {
      this._draw2DFallback();
      return;
    }
    if (!this.index || !searchResult) return;

    const THREE = window.THREE;
    this._clearGroup(this.traceGroup);

    const trace = searchResult.trace || [];
    const upto = Math.min(stepIdx, trace.length - 1);
    const hopPts = [];
    const dropPts = [];
    const visitPts = [];
    let headPos = null;

    for (let i = 0; i <= upto; i++) {
      const ev = trace[i];
      if (ev.type === 'enter') {
        const n = this.index.nodes[ev.nodeId];
        headPos = new THREE.Vector3(n.meta.px, nodeY(n, ev.layer), n.meta.pz);
      } else if (ev.type === 'hop') {
        const a = this.index.nodes[ev.from];
        const b = this.index.nodes[ev.to];
        const ya = nodeY(a, ev.layer) + 0.16;
        const yb = nodeY(b, ev.layer) + 0.16;
        hopPts.push(a.meta.px, ya, a.meta.pz, b.meta.px, yb, b.meta.pz);
        headPos = new THREE.Vector3(b.meta.px, yb, b.meta.pz);
      } else if (ev.type === 'drop') {
        const n = this.index.nodes[ev.nodeId];
        dropPts.push(n.meta.px, nodeY(n, ev.fromLayer), n.meta.pz, n.meta.px, nodeY(n, ev.toLayer), n.meta.pz);
        headPos = new THREE.Vector3(n.meta.px, nodeY(n, ev.toLayer), n.meta.pz);
      } else if (ev.type === 'visit') {
        const a = this.index.nodes[ev.from];
        const b = this.index.nodes[ev.to];
        const ya = nodeY(a, 0) + 0.18;
        const yb = nodeY(b, 0) + 0.18;
        if (ev.accepted) hopPts.push(a.meta.px, ya, a.meta.pz, b.meta.px, yb, b.meta.pz);
        else visitPts.push(a.meta.px, ya, a.meta.pz, b.meta.px, yb, b.meta.pz);
        headPos = new THREE.Vector3(b.meta.px, yb, b.meta.pz);
      }
    }

    const addSegs = (pts, color, opacity = 0.95) => {
      if (!pts.length) return;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
      const mat = new THREE.LineBasicMaterial({ color, transparent: true, opacity });
      this.traceGroup.add(new THREE.LineSegments(geo, mat));
    };

    addSegs(visitPts, this.dark ? 0x7a7366 : 0x999082, 0.45);
    addSegs(hopPts, 0xe06d49, 0.96);
    addSegs(dropPts, 0x49b3a9, 0.98);

    if (headPos) {
      const ringGeo = new THREE.SphereGeometry(0.75, 14, 12);
      const ringMat = new THREE.MeshBasicMaterial({ color: 0xe06d49, wireframe: true });
      const beacon = new THREE.Mesh(ringGeo, ringMat);
      beacon.position.copy(headPos);
      this.traceGroup.add(beacon);
      this._beacon = beacon;
    }

    if (upto >= trace.length - 1) {
      const winGeo = new THREE.SphereGeometry(0.72, 14, 12);
      const winMat = new THREE.MeshBasicMaterial({ color: 0x1b4d89, transparent: true, opacity: 0.72 });
      for (const r of searchResult.results) {
        const n = r.node;
        const m = new THREE.Mesh(winGeo, winMat);
        m.position.set(n.meta.px, nodeY(n, 0), n.meta.pz);
        this.traceGroup.add(m);
      }
    }
  }

  /** Respaldo ligero en Canvas 2D isométrico si WebGL no estuviera disponible. */
  _draw2DFallback() {
    if (this.isWebGL || !this.canvas) return;
    const ctx = this.canvas.getContext('2d');
    if (!ctx) return;
    const W = this.canvas.width;
    const H = this.canvas.height;
    ctx.fillStyle = this.dark ? '#141311' : '#f2ede2';
    ctx.fillRect(0, 0, W, H);
    if (!this.index) return;

    const maxL = Math.max(0, this.index.maxLevel);
    const scale = Math.min(W, H) * 0.02;
    const cx = W * 0.5;
    const baseY = H * 0.78;
    const gap = (H * 0.55) / Math.max(1, maxL + 0.4);
    const proj = (px, pz, l) => [cx + (px - pz * 0.45) * scale, baseY - l * gap + (px * 0.22 + pz * 0.52) * scale * 0.5];

    for (let l = 0; l <= maxL; l++) {
      for (const n of this.index.nodes) {
        if (n.level < l) continue;
        const [x, y] = proj(n.meta.px, n.meta.pz, l);
        const dom = DOMAINS[(n.meta.domain ?? 0) % DOMAINS.length];
        ctx.fillStyle = this.dark ? dom.darkColor : dom.color;
        ctx.beginPath();
        ctx.arc(x, y, l > 0 ? 4.5 : 3.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  /** Pulso visual temporal sobre todos los nodos de Capa 0 para ilustrar Fuerza Bruta (N/N). */
  triggerBruteSweep(durationMs = 1500) {
    if (prefersReducedMotion()) return;
    if (!this.isWebGL || !this.index || !this.sweepGroup) return;
    const THREE = window.THREE;
    this._clearGroup(this.sweepGroup);
    const haloGeo = new THREE.SphereGeometry(0.68, 8, 8);
    const haloMat = new THREE.MeshBasicMaterial({
      color: 0xe06d49,
      wireframe: true,
      transparent: true,
      opacity: 0.55,
    });
    for (const n of this.index.nodes) {
      const m = new THREE.Mesh(haloGeo, haloMat);
      m.position.set(n.meta.px, nodeY(n, 0), n.meta.pz);
      this.sweepGroup.add(m);
    }
    this._sweepUntil = performance.now() + durationMs;
  }

  _startLoop() {
    const tick = () => {
      const reduced = prefersReducedMotion();
      if (this.autoOrbit && !reduced) this.desiredSpherical.theta += 0.003;
      const k = reduced ? 1 : 0.1;
      this.target.y += (this.desiredTarget.y - this.target.y) * k;
      this.spherical.radius += (this.desiredSpherical.radius - this.spherical.radius) * k;
      this.spherical.theta += (this.desiredSpherical.theta - this.spherical.theta) * k;
      this.spherical.phi += (this.desiredSpherical.phi - this.spherical.phi) * k;

      if (this._sweepUntil && performance.now() > this._sweepUntil) {
        this._clearGroup(this.sweepGroup);
        this._sweepUntil = 0;
      }

      if (this.isWebGL) {
        const { radius, theta, phi } = this.spherical;
        const sp = Math.sin(phi);
        this.camera.position.set(
          this.target.x + radius * sp * Math.sin(theta),
          this.target.y + radius * Math.cos(phi),
          this.target.z + radius * sp * Math.cos(theta)
        );
        this.camera.lookAt(this.target.x, this.target.y, this.target.z);
        if (this._beacon && !reduced) this._beacon.rotation.y += 0.04;
        this.renderer.render(this.scene, this.camera);
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
}
