/**
 * Implementación real desde cero del índice vectorial HNSW
 * (Hierarchical Navigable Small World — Malkov & Yashunin, 2018).
 *
 * Sin librerías externas. Soporta métricas Coseno y L2, trazado completo de cada
 * salto entre capas y evaluación de vecinos, además de búsqueda exacta por fuerza bruta
 * para medir Recall@K y reducción de cómputo en tiempo real.
 */

export class PRNG {
  constructor(seed = 2026) {
    this.state = (seed >>> 0) || 1;
  }
  next() {
    let t = (this.state += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
}

class BinaryHeap {
  constructor(compare) {
    this.compare = compare;
    this.items = [];
  }
  get size() {
    return this.items.length;
  }
  peek() {
    return this.items[0];
  }
  push(val) {
    this.items.push(val);
    let i = this.items.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (this.compare(this.items[i], this.items[p]) >= 0) break;
      [this.items[i], this.items[p]] = [this.items[p], this.items[i]];
      i = p;
    }
  }
  pop() {
    if (!this.items.length) return undefined;
    const top = this.items[0];
    const last = this.items.pop();
    if (this.items.length) {
      this.items[0] = last;
      let i = 0;
      const n = this.items.length;
      while (true) {
        let best = i;
        const l = 2 * i + 1;
        const r = l + 1;
        if (l < n && this.compare(this.items[l], this.items[best]) < 0) best = l;
        if (r < n && this.compare(this.items[r], this.items[best]) < 0) best = r;
        if (best === i) break;
        [this.items[i], this.items[best]] = [this.items[best], this.items[i]];
        i = best;
      }
    }
    return top;
  }
}

export function cosineDistance(a, b) {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 1e-12 ? Math.max(0, 1 - dot / denom) : 1;
}

export function l2Distance(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return Math.sqrt(s);
}

export class HNSWIndex {
  /**
   * @param {{ M?: number, efConstruction?: number, metric?: 'cosine' | 'l2', seed?: number, maxLevelCap?: number }} [options]
   */
  constructor({ M = 8, efConstruction = 48, metric = 'cosine', seed = 2026, maxLevelCap = 3 } = {}) {
    this.M = Math.max(2, M);
    this.Mmax0 = this.M * 2;
    this.efConstruction = Math.max(this.M, efConstruction);
    this.metric = metric;
    this.distFn = metric === 'l2' ? l2Distance : cosineDistance;
    this.mL = 1 / Math.log(Math.max(2, this.M));
    this.maxLevelCap = maxLevelCap;
    this.rng = new PRNG(seed);

    /** @type {Array<{ id: number, vector: Float64Array, level: number, meta: any, neighbors: number[][] }>} */
    this.nodes = [];
    this.entryPoint = -1;
    this.maxLevel = -1;
  }

  _sampleLevel() {
    const u = Math.max(1e-9, this.rng.next());
    return Math.min(this.maxLevelCap, Math.floor(-Math.log(u) * this.mL));
  }

  /** Inserta un vector con metadatos en todas las capas 0..level. */
  insert(vector, meta = {}) {
    const vec = vector instanceof Float64Array ? vector : Float64Array.from(vector);
    const id = this.nodes.length;
    const level = this._sampleLevel();
    const neighbors = Array.from({ length: level + 1 }, () => []);
    const node = { id, vector: vec, level, meta, neighbors };
    this.nodes.push(node);

    if (this.entryPoint === -1) {
      this.entryPoint = id;
      this.maxLevel = level;
      return id;
    }

    let currObj = this.entryPoint;
    let currDist = this.distFn(vec, this.nodes[currObj].vector);

    // 1. Descenso codicioso por capas superiores (> level)
    for (let l = this.maxLevel; l > level; l--) {
      let improved = true;
      while (improved) {
        improved = false;
        const nbs = this.nodes[currObj].neighbors[l] || [];
        for (const nbId of nbs) {
          const d = this.distFn(vec, this.nodes[nbId].vector);
          if (d < currDist) {
            currDist = d;
            currObj = nbId;
            improved = true;
          }
        }
      }
    }

    // 2. Búsqueda de haz efConstruction + enlace bidireccional en capas min(level, maxLevel)..0
    const topLayer = Math.min(level, this.maxLevel);
    for (let l = topLayer; l >= 0; l--) {
      const { results } = this._searchLayer(vec, currObj, this.efConstruction, l, null);
      const maxConn = l === 0 ? this.Mmax0 : this.M;
      const selected = this._selectNeighborsHeuristic(results, maxConn);

      node.neighbors[l] = selected.map((c) => c.id);
      for (const cand of selected) {
        const nbNode = this.nodes[cand.id];
        if (!nbNode.neighbors[l].includes(id)) {
          nbNode.neighbors[l].push(id);
          if (nbNode.neighbors[l].length > maxConn) {
            // Podar vecinos sobrantes conservando los más cercanos/diversos
            const nbScored = nbNode.neighbors[l].map((nid) => ({
              id: nid,
              dist: this.distFn(nbNode.vector, this.nodes[nid].vector),
            }));
            nbScored.sort((a, b) => a.dist - b.dist);
            nbNode.neighbors[l] = this._selectNeighborsHeuristic(nbScored, maxConn).map((x) => x.id);
          }
        }
      }

      if (results.length) {
        currObj = results[0].id;
        currDist = results[0].dist;
      }
    }

    if (level > this.maxLevel) {
      this.maxLevel = level;
      this.entryPoint = id;
    }
    return id;
  }

  /** Selección heurística (Algoritmo 4 de Malkov & Yashunin) para preservar diversidad angular. */
  _selectNeighborsHeuristic(candidates, M) {
    if (candidates.length <= M) return candidates;
    const sorted = [...candidates].sort((a, b) => a.dist - b.dist);
    const chosen = [];
    const discarded = [];

    for (const cand of sorted) {
      if (chosen.length >= M) break;
      let closerToChosen = false;
      for (const sel of chosen) {
        const dBetween = this.distFn(this.nodes[cand.id].vector, this.nodes[sel.id].vector);
        if (dBetween < cand.dist) {
          closerToChosen = true;
          break;
        }
      }
      if (!closerToChosen) chosen.push(cand);
      else discarded.push(cand);
    }

    // Rellenar hasta M si la heurística dejó huecos
    for (const rem of discarded) {
      if (chosen.length >= M) break;
      chosen.push(rem);
    }
    return chosen;
  }

  _searchLayer(queryVec, entryId, ef, layer, traceAcc) {
    const visited = new Set([entryId]);
    const entryDist = this.distFn(queryVec, this.nodes[entryId].vector);
    let evals = 1;

    // candidates: min-heap (más cercano primero)
    const candidates = new BinaryHeap((a, b) => a.dist - b.dist);
    // best: max-heap (más lejano en la cima para podar en O(log ef))
    const best = new BinaryHeap((a, b) => b.dist - a.dist);

    candidates.push({ id: entryId, dist: entryDist });
    best.push({ id: entryId, dist: entryDist });

    while (candidates.size > 0) {
      const curr = candidates.pop();
      const worstBest = best.peek();
      if (curr.dist > worstBest.dist && best.size >= ef) break;

      const nbs = this.nodes[curr.id].neighbors[layer] || [];
      for (const nbId of nbs) {
        if (visited.has(nbId)) continue;
        visited.add(nbId);
        const d = this.distFn(queryVec, this.nodes[nbId].vector);
        evals++;

        const accepted = best.size < ef || d < best.peek().dist;
        if (traceAcc) {
          traceAcc.push({ type: 'visit', layer, from: curr.id, to: nbId, dist: d, accepted });
        }
        if (accepted) {
          candidates.push({ id: nbId, dist: d });
          best.push({ id: nbId, dist: d });
          if (best.size > ef) best.pop();
        }
      }
    }

    const results = [];
    while (best.size > 0) results.push(best.pop());
    results.sort((a, b) => a.dist - b.dist);
    return { results, evals };
  }

  /**
   * Consulta aproximada HNSW con traza completa paso a paso de saltos entre capas.
   */
  search(queryVector, k = 8, efSearch = 32, recordTrace = true) {
    if (this.entryPoint === -1 || !this.nodes.length) {
      return { results: [], trace: [], distComputations: 0 };
    }
    const q = queryVector instanceof Float64Array ? queryVector : Float64Array.from(queryVector);
    const trace = recordTrace ? [] : null;
    let currObj = this.entryPoint;
    let currDist = this.distFn(q, this.nodes[currObj].vector);
    let distComputations = 1;

    if (trace) trace.push({ type: 'enter', layer: this.maxLevel, nodeId: currObj, dist: currDist });

    // Descenso codicioso desde maxLevel hasta capa 1
    for (let l = this.maxLevel; l >= 1; l--) {
      let improved = true;
      while (improved) {
        improved = false;
        const nbs = this.nodes[currObj].neighbors[l] || [];
        for (const nbId of nbs) {
          const d = this.distFn(q, this.nodes[nbId].vector);
          distComputations++;
          if (d < currDist) {
            if (trace) trace.push({ type: 'hop', layer: l, from: currObj, to: nbId, dist: d });
            currDist = d;
            currObj = nbId;
            improved = true;
          }
        }
      }
      if (trace) trace.push({ type: 'drop', fromLayer: l, toLayer: l - 1, nodeId: currObj, dist: currDist });
    }

    // Expansión de haz efSearch en capa 0
    const eff = Math.max(k, efSearch);
    const { results, evals } = this._searchLayer(q, currObj, eff, 0, trace);
    distComputations += evals;

    return {
      results: results.slice(0, k).map((r) => ({ ...r, node: this.nodes[r.id] })),
      trace: trace || [],
      distComputations,
    };
  }

  /** Búsqueda exacta por fuerza bruta O(N) para calcular Recall@K real. */
  bruteForceSearch(queryVector, k = 8) {
    const q = queryVector instanceof Float64Array ? queryVector : Float64Array.from(queryVector);
    const all = this.nodes.map((n) => ({ id: n.id, dist: this.distFn(q, n.vector), node: n }));
    all.sort((a, b) => a.dist - b.dist);
    return { results: all.slice(0, k), distComputations: this.nodes.length };
  }

  getLayerStats() {
    const counts = Array.from({ length: Math.max(1, this.maxLevel + 1) }, () => ({ nodes: 0, edges: 0 }));
    for (const n of this.nodes) {
      for (let l = 0; l <= n.level; l++) {
        counts[l].nodes++;
        counts[l].edges += n.neighbors[l].length;
      }
    }
    return counts.map((c, layer) => ({ layer, nodes: c.nodes, edges: Math.round(c.edges / 2) }));
  }
}
