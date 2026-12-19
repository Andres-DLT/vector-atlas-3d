/**
 * Benchmark real HNSW vs. Fuerza Bruta: mide Recall@K, evaluaciones de distancia,
 * factor de ahorro (speedup) y curva Recall vs efSearch.
 */

import { PRNG } from './hnsw.js';

export function computeRecall(hnswResults, bruteResults) {
  const k = Math.max(1, bruteResults.length);
  const truth = new Set(bruteResults.map((r) => r.id));
  let hits = 0;
  for (const r of hnswResults) {
    if (truth.has(r.id)) hits++;
  }
  return hits / k;
}

/**
 * Ejecuta un barrido de efSearch sobre un conjunto de consultas reales muestreadas
 * del índice (con ligero ruido o vectores exactos) comparando HNSW contra fuerza bruta.
 */
export function runEfSweepBenchmark(index, { k = 8, numQueries = 24, efValues = [6, 12, 20, 32, 48, 72], seed = 99 } = {}) {
  const n = index.nodes.length;
  if (!n) return [];
  const rng = new PRNG(seed);

  // Construir consultas ligeramente perturbadas para medir generalización real
  const queries = [];
  for (let q = 0; q < Math.min(numQueries, n); q++) {
    const base = index.nodes[Math.floor(rng.next() * n)].vector;
    const vec = new Float64Array(base.length);
    for (let j = 0; j < base.length; j++) {
      vec[j] = base[j] + (rng.next() - 0.5) * 0.14;
    }
    const brute = index.bruteForceSearch(vec, k);
    queries.push({ vec, brute });
  }

  return efValues.map((ef) => {
    let totalRecall = 0;
    let totalDist = 0;
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    for (const q of queries) {
      const res = index.search(q.vec, k, ef);
      totalRecall += computeRecall(res.results, q.brute.results);
      totalDist += res.distComputations;
    }
    const elapsedMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
    const avgDist = totalDist / queries.length;
    return {
      ef,
      recall: totalRecall / queries.length,
      avgDist,
      bruteDist: n,
      speedup: n / Math.max(1, avgDist),
      avgMs: elapsedMs / queries.length,
    };
  });
}

export function drawBenchmarkChart(canvas, sweep, activeEf, dark = false) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = Math.round(420 * dpr);
  const H = Math.round(190 * dpr);
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }

  const ctx = canvas.getContext('2d');
  ctx.save();
  ctx.fillStyle = dark ? '#23201c' : '#ffffff';
  ctx.fillRect(0, 0, W, H);

  const padL = 44 * dpr;
  const padR = 16 * dpr;
  const padT = 16 * dpr;
  const padB = 30 * dpr;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const gridCol = dark ? 'rgba(236,231,220,0.12)' : 'rgba(23,21,17,0.1)';
  const inkFaint = dark ? '#8c8476' : '#7a7366';
  const cobalt = dark ? '#5c98dc' : '#1b4d89';
  const verm = dark ? '#e06d49' : '#c2451f';

  ctx.strokeStyle = gridCol;
  ctx.lineWidth = 1 * dpr;
  ctx.font = `500 ${9.5 * dpr}px "IBM Plex Mono", monospace`;
  ctx.fillStyle = inkFaint;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';

  for (let i = 0; i <= 4; i++) {
    const val = i * 25;
    const y = padT + (1 - val / 100) * ph;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + pw, y);
    ctx.stroke();
    ctx.fillText(`${val}%`, padL - 6 * dpr, y);
  }

  if (sweep.length) {
    const maxDist = Math.max(10, ...sweep.map((s) => s.avgDist)) * 1.08;
    const xOf = (d) => padL + (d / maxDist) * pw;
    const yOf = (r) => padT + (1 - Math.min(1, r)) * ph;

    ctx.strokeStyle = cobalt;
    ctx.lineWidth = 2.2 * dpr;
    ctx.beginPath();
    sweep.forEach((pt, i) => {
      if (i === 0) ctx.moveTo(xOf(pt.avgDist), yOf(pt.recall));
      else ctx.lineTo(xOf(pt.avgDist), yOf(pt.recall));
    });
    ctx.stroke();

    let lastLabelX = -1e9;
    sweep.forEach((pt) => {
      const x = xOf(pt.avgDist);
      const y = yOf(pt.recall);
      const isNear = Math.abs(pt.ef - activeEf) <= 4;
      ctx.fillStyle = isNear ? verm : cobalt;
      ctx.beginPath();
      ctx.arc(x, y, (isNear ? 4.8 : 3.4) * dpr, 0, Math.PI * 2);
      ctx.fill();

      if (x - lastLabelX >= 32 * dpr) {
        ctx.fillStyle = inkFaint;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        ctx.fillText(`ef${pt.ef}`, x, padT + ph + 7 * dpr);
        lastLabelX = x;
      }
    });
  }
  ctx.restore();
}
