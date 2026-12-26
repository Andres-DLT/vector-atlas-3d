/**
 * Benchmark real HNSW vs. Fuerza Bruta: mide Recall@K, evaluaciones de distancia,
 * latencia real por consulta (ms) y renderiza un gráfico SVG interactivo comparando
 * la curva HNSW frente a Fuerza Bruta (sin dependencias externas).
 */

import { PRNG } from './hnsw.js';

const SVG_NS = 'http://www.w3.org/2000/svg';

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
 * Mide el tiempo mediano por consulta en 5 rondas tras calentamiento previo,
 * eliminando picos de GC y cuantización del reloj (~0.1 ms) sin bloquear la UI.
 */
function measurePerQueryMs(runBatch, numQueries) {
  const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());
  const qCount = Math.max(1, numQueries);
  // Calentamiento breve + estimar repeticiones por ronda (~1.2 ms)
  const w0 = now();
  runBatch();
  const single = Math.max(0.05, now() - w0);
  const repsPerRound = Math.max(1, Math.min(10, Math.ceil(1.2 / single)));

  const samples = [];
  for (let r = 0; r < 5; r++) {
    const t0 = now();
    for (let i = 0; i < repsPerRound; i++) runBatch();
    samples.push((now() - t0) / (repsPerRound * qCount));
  }
  samples.sort((a, b) => a - b);
  return Math.max(1e-4, samples[2]);
}

/**
 * Ejecuta un barrido de efSearch sobre un conjunto de consultas reales muestreadas
 * del índice (con ligero ruido) comparando HNSW contra fuerza bruta en Recall@K,
 * evaluaciones de distancia y latencia real por consulta.
 */
export function runEfSweepBenchmark(
  index,
  { k = 8, numQueries = 20, efValues = [6, 12, 20, 32, 48, 72], seed = 99 } = {}
) {
  const n = index.nodes.length;
  if (!n) return [];
  const rng = new PRNG(seed);

  const queries = [];
  const qCount = Math.min(numQueries, n);
  for (let q = 0; q < qCount; q++) {
    const base = index.nodes[Math.floor(rng.next() * n)].vector;
    const vec = new Float64Array(base.length);
    for (let j = 0; j < base.length; j++) {
      vec[j] = base[j] + (rng.next() - 0.5) * 0.14;
    }
    const brute = index.bruteForceSearch(vec, k);
    queries.push({ vec, brute });
  }

  const bruteMs = measurePerQueryMs(() => {
    for (const q of queries) index.bruteForceSearch(q.vec, k);
  }, queries.length);

  const efs = [...new Set(efValues)].sort((a, b) => a - b);
  return efs.map((ef) => {
    let totalRecall = 0;
    let totalDist = 0;
    for (const q of queries) {
      const res = index.search(q.vec, k, ef, false);
      totalRecall += computeRecall(res.results, q.brute.results);
      totalDist += res.distComputations;
    }
    const avgMs = measurePerQueryMs(() => {
      for (const q of queries) index.search(q.vec, k, ef, false);
    }, queries.length);
    const avgDist = totalDist / queries.length;
    return {
      ef,
      recall: totalRecall / queries.length,
      avgDist,
      bruteDist: n,
      speedup: n / Math.max(1, avgDist),
      avgMs,
      bruteMs,
      timeSpeedup: bruteMs / Math.max(1e-5, avgMs),
    };
  });
}

function svgEl(tag, attrs = {}, text = null) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) el.setAttribute(k, String(v));
  }
  if (text !== null) el.textContent = String(text);
  return el;
}

export function formatMs(ms) {
  if (!Number.isFinite(ms)) return '—';
  if (ms < 0.01) return ms.toFixed(4);
  if (ms < 0.1) return ms.toFixed(3);
  return ms.toFixed(2);
}

/**
 * Renderiza el gráfico interactivo SVG de Recall@K vs. Latencia / Evaluaciones
 * comparando la frontera HNSW actual (y la anterior en fantasma) frente a Fuerza Bruta.
 */
export function renderBenchmarkSvg(
  svg,
  {
    sweep = [],
    prevSweep = [],
    activeEf = 28,
    xMode = 'ms',
    dark = false,
    labels = {},
    onSelectEf = null,
    onHover = null,
  } = {}
) {
  if (!svg) return;
  while (svg.firstChild) svg.removeChild(svg.firstChild);

  const W = 420;
  const H = 224;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);

  const padL = 46;
  const padR = 20;
  const padT = 22;
  const padB = 42;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const colBg = dark ? '#23201c' : '#ffffff';
  const colGrid = dark ? 'rgba(236,231,220,0.12)' : 'rgba(23,21,17,0.10)';
  const colInk = dark ? '#ece7dc' : '#171511';
  const colFaint = dark ? '#aba396' : '#595246';
  const colCobalt = dark ? '#6aa6ea' : '#1b4d89';
  const colTeal = dark ? '#49b3a9' : '#176962';
  const colVerm = dark ? '#e06d49' : '#c2451f';
  const colGhost = dark ? 'rgba(171,163,150,0.45)' : 'rgba(89,82,70,0.35)';

  svg.appendChild(svgEl('rect', { x: 0, y: 0, width: W, height: H, rx: 6, fill: colBg }));

  // Rejilla horizontal (Recall@K: 0%, 25%, 50%, 75%, 100%)
  for (let i = 0; i <= 4; i++) {
    const pct = i * 25;
    const y = padT + (1 - pct / 100) * ph;
    svg.appendChild(
      svgEl('line', { x1: padL, y1: y, x2: padL + pw, y2: y, stroke: colGrid, 'stroke-width': 1 })
    );
    svg.appendChild(
      svgEl(
        'text',
        {
          x: padL - 7,
          y: y + 3,
          'text-anchor': 'end',
          fill: colFaint,
          'font-family': '"IBM Plex Mono", monospace',
          'font-size': 9.5,
        },
        `${pct}%`
      )
    );
  }

  // Eje vertical y horizontal base
  svg.appendChild(
    svgEl('line', { x1: padL, y1: padT, x2: padL, y2: padT + ph, stroke: colGrid, 'stroke-width': 1.2 })
  );
  svg.appendChild(
    svgEl('line', { x1: padL, y1: padT + ph, x2: padL + pw, y2: padT + ph, stroke: colGrid, 'stroke-width': 1.2 })
  );

  const getX = (pt) => (xMode === 'evals' ? pt.avgDist : pt.avgMs);
  const bruteXVal = sweep.length ? (xMode === 'evals' ? sweep[0].bruteDist : sweep[0].bruteMs) : 1;

  const allX = [
    ...sweep.map(getX),
    ...prevSweep.map(getX),
    bruteXVal,
  ].filter((v) => Number.isFinite(v) && v > 0);
  const maxX = Math.max(1e-4, ...allX) * 1.12;

  const xOf = (val) => padL + Math.max(0, Math.min(1, val / maxX)) * pw;
  const yOf = (rec) => padT + (1 - Math.max(0, Math.min(1, rec))) * ph;

  // Ticks del eje X (4 marcas limpias)
  for (let i = 0; i <= 3; i++) {
    const frac = i / 3;
    const val = maxX * frac;
    const x = padL + frac * pw;
    svg.appendChild(
      svgEl('line', { x1: x, y1: padT + ph, x2: x, y2: padT + ph + 4, stroke: colGrid, 'stroke-width': 1 })
    );
    const tickTxt = xMode === 'evals' ? String(Math.round(val)) : formatMs(val);
    svg.appendChild(
      svgEl(
        'text',
        {
          x,
          y: padT + ph + 15,
          'text-anchor': i === 0 ? 'start' : i === 3 ? 'end' : 'middle',
          fill: colFaint,
          'font-family': '"IBM Plex Mono", monospace',
          'font-size': 9,
        },
        tickTxt
      )
    );
  }

  // Etiquetas de ejes
  svg.appendChild(
    svgEl(
      'text',
      {
        x: padL + pw / 2,
        y: H - 6,
        'text-anchor': 'middle',
        fill: colFaint,
        'font-family': '"IBM Plex Mono", monospace',
        'font-size': 9.5,
      },
      xMode === 'evals' ? labels.xEvals || 'Distance evals / query' : labels.xMs || 'Latency / query (ms)'
    )
  );
  svg.appendChild(
    svgEl(
      'text',
      {
        x: 12,
        y: padT + ph / 2,
        'text-anchor': 'middle',
        fill: colFaint,
        'font-family': '"IBM Plex Mono", monospace',
        'font-size': 9.5,
        transform: `rotate(-90 12 ${padT + ph / 2})`,
      },
      labels.y || 'Recall@K'
    )
  );

  if (!sweep.length) return;

  // 1. Referencia Fuerza Bruta (línea vertical punteada + rombo en Recall 100%)
  const bfX = xOf(bruteXVal);
  const bfY = yOf(1);
  svg.appendChild(
    svgEl('line', {
      x1: bfX,
      y1: padT,
      x2: bfX,
      y2: padT + ph,
      stroke: colVerm,
      'stroke-width': 1.2,
      'stroke-dasharray': '4 3',
      opacity: 0.65,
    })
  );

  // 2. Curva anterior (fantasma) cuando el usuario cambió parámetros del índice
  if (prevSweep.length >= 2) {
    const ghostPath = prevSweep
      .map((pt, i) => `${i === 0 ? 'M' : 'L'}${xOf(getX(pt)).toFixed(1)},${yOf(pt.recall).toFixed(1)}`)
      .join(' ');
    svg.appendChild(
      svgEl('path', {
        d: ghostPath,
        fill: 'none',
        stroke: colGhost,
        'stroke-width': 1.5,
        'stroke-dasharray': '3 3',
      })
    );
  }

  // 3. Curva HNSW actual (línea + área sutil bajo la curva)
  const sorted = [...sweep].sort((a, b) => a.ef - b.ef);
  const linePath = sorted
    .map((pt, i) => `${i === 0 ? 'M' : 'L'}${xOf(getX(pt)).toFixed(1)},${yOf(pt.recall).toFixed(1)}`)
    .join(' ');
  svg.appendChild(
    svgEl('path', {
      d: linePath,
      fill: 'none',
      stroke: colCobalt,
      'stroke-width': 2.2,
      'stroke-linecap': 'round',
      'stroke-linejoin': 'round',
    })
  );

  // Callout flotante SVG (actualizado al pasar/enfocar)
  const calloutGroup = svgEl('g', { class: 'bench-callout', opacity: 0, 'pointer-events': 'none' });
  const calloutRect = svgEl('rect', {
    rx: 4,
    fill: dark ? '#141311' : '#171511',
    opacity: 0.92,
  });
  const calloutText = svgEl('text', {
    fill: '#fcfbf7',
    'font-family': '"IBM Plex Mono", monospace',
    'font-size': 9.2,
  });
  calloutGroup.appendChild(calloutRect);
  calloutGroup.appendChild(calloutText);

  const showCallout = (cx, cy, text) => {
    calloutText.textContent = text;
    const approxW = Math.max(76, text.length * 5.7 + 12);
    const h = 18;
    const rx = Math.max(padL + 2, Math.min(W - padR - approxW, cx - approxW / 2));
    const ry = cy > padT + 26 ? cy - h - 9 : cy + 11;
    calloutRect.setAttribute('x', rx.toFixed(1));
    calloutRect.setAttribute('y', ry.toFixed(1));
    calloutRect.setAttribute('width', approxW.toFixed(1));
    calloutRect.setAttribute('height', String(h));
    calloutText.setAttribute('x', (rx + approxW / 2).toFixed(1));
    calloutText.setAttribute('y', (ry + 12.2).toFixed(1));
    calloutText.setAttribute('text-anchor', 'middle');
    calloutGroup.setAttribute('opacity', '1');
  };
  const hideCallout = () => {
    calloutGroup.setAttribute('opacity', '0');
  };

  // 4. Puntos interactivos HNSW
  let closestIdx = 0;
  let bestDiff = Infinity;
  sorted.forEach((pt, idx) => {
    const diff = Math.abs(pt.ef - activeEf);
    if (diff < bestDiff) {
      bestDiff = diff;
      closestIdx = idx;
    }
  });

  let lastLblX = -999;
  sorted.forEach((pt, idx) => {
    const cx = xOf(getX(pt));
    const cy = yOf(pt.recall);
    const isActive = idx === closestIdx;
    const g = svgEl('g', {
      class: `bench-pt${isActive ? ' is-active' : ''}`,
      tabindex: '0',
      role: 'button',
      'aria-label': `efSearch ${pt.ef}: Recall ${Math.round(pt.recall * 100)}%, ${Math.round(pt.avgDist)} evals, ${formatMs(pt.avgMs)} ms`,
    });

    // Área táctil generosa invisible
    g.appendChild(svgEl('circle', { cx, cy, r: 10, fill: 'transparent' }));
    if (isActive) {
      g.appendChild(
        svgEl('circle', {
          cx,
          cy,
          r: 7.5,
          fill: 'none',
          stroke: colVerm,
          'stroke-width': 1.8,
          opacity: 0.9,
        })
      );
    }
    g.appendChild(
      svgEl('circle', {
        cx,
        cy,
        r: isActive ? 4.4 : 3.4,
        fill: isActive ? colVerm : colCobalt,
        stroke: colBg,
        'stroke-width': 1.2,
      })
    );

    if (isActive || cx - lastLblX >= 36) {
      svg.appendChild(
        svgEl(
          'text',
          {
            x: cx,
            y: Math.min(padT + ph - 5, cy + (cy < padT + 22 ? 15 : -8)),
            'text-anchor': 'middle',
            fill: isActive ? colVerm : colFaint,
            'font-family': '"IBM Plex Mono", monospace',
            'font-size': isActive ? 9.5 : 8.5,
            'font-weight': isActive ? 600 : 400,
            'pointer-events': 'none',
          },
          `ef${pt.ef}`
        )
      );
      lastLblX = cx;
    }

    const enter = () => {
      const tip = `ef${pt.ef} · ${Math.round(pt.recall * 100)}% · ${Math.round(pt.avgDist)} ev · ${formatMs(pt.avgMs)}ms`;
      showCallout(cx, cy, tip);
      onHover?.({ kind: 'hnsw', ...pt });
    };
    const leave = () => {
      hideCallout();
      onHover?.(null);
    };
    const activate = () => onSelectEf?.(pt.ef);

    g.addEventListener('pointerenter', enter);
    g.addEventListener('pointerleave', leave);
    g.addEventListener('focus', enter);
    g.addEventListener('blur', leave);
    g.addEventListener('click', activate);
    g.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter' || ev.key === ' ') {
        ev.preventDefault();
        activate();
      }
    });
    svg.appendChild(g);
  });

  // 5. Marcador interactivo de Fuerza Bruta (rombo bermellón en 100%)
  const bfPt = {
    kind: 'brute',
    recall: 1,
    avgDist: sweep[0].bruteDist,
    bruteDist: sweep[0].bruteDist,
    avgMs: sweep[0].bruteMs,
    bruteMs: sweep[0].bruteMs,
  };
  const bfG = svgEl('g', {
    class: 'bench-bf',
    tabindex: '0',
    role: 'img',
    'aria-label': `${labels.brute || 'Brute Force'}: 100% Recall, ${bfPt.bruteDist} evals, ${formatMs(bfPt.bruteMs)} ms`,
  });
  const dSz = 5.5;
  bfG.appendChild(svgEl('circle', { cx: bfX, cy: bfY, r: 10, fill: 'transparent' }));
  bfG.appendChild(
    svgEl('polygon', {
      points: `${bfX},${bfY - dSz} ${bfX + dSz},${bfY} ${bfX},${bfY + dSz} ${bfX - dSz},${bfY}`,
      fill: colVerm,
      stroke: colBg,
      'stroke-width': 1.2,
    })
  );
  bfG.appendChild(
    svgEl(
      'text',
      {
        x: Math.min(bfX - 8, W - padR - 4),
        y: bfY + 3,
        'text-anchor': 'end',
        fill: colVerm,
        'font-family': '"IBM Plex Mono", monospace',
        'font-size': 8.8,
        'font-weight': 600,
      },
      labels.brute || 'Brute Force'
    )
  );
  const bfEnter = () => {
    showCallout(bfX, bfY, `${labels.brute || 'Brute'}: 100% · ${bfPt.bruteDist} ev · ${formatMs(bfPt.bruteMs)}ms`);
    onHover?.(bfPt);
  };
  const bfLeave = () => {
    hideCallout();
    onHover?.(null);
  };
  bfG.addEventListener('pointerenter', bfEnter);
  bfG.addEventListener('pointerleave', bfLeave);
  bfG.addEventListener('focus', bfEnter);
  bfG.addEventListener('blur', bfLeave);
  svg.appendChild(bfG);

  // Mini leyenda superior (HNSW vs Fuerza Bruta + frontera anterior si existe)
  const legG = svgEl('g', { 'pointer-events': 'none' });
  legG.appendChild(svgEl('line', { x1: padL + 4, y1: 11, x2: padL + 18, y2: 11, stroke: colCobalt, 'stroke-width': 2.2 }));
  legG.appendChild(
    svgEl('text', { x: padL + 22, y: 14, fill: colInk, 'font-family': '"IBM Plex Mono", monospace', 'font-size': 8.8 }, 'HNSW')
  );
  legG.appendChild(
    svgEl('polygon', {
      points: `${padL + 64},7 ${padL + 68},11 ${padL + 64},15 ${padL + 60},11`,
      fill: colVerm,
    })
  );
  legG.appendChild(
    svgEl(
      'text',
      { x: padL + 72, y: 14, fill: colFaint, 'font-family': '"IBM Plex Mono", monospace', 'font-size': 8.8 },
      labels.brute || 'Brute Force'
    )
  );
  if (prevSweep.length >= 2) {
    const gx = padL + 168;
    legG.appendChild(
      svgEl('line', { x1: gx, y1: 11, x2: gx + 14, y2: 11, stroke: colTeal, 'stroke-width': 1.5, 'stroke-dasharray': '3 2' })
    );
    legG.appendChild(
      svgEl(
        'text',
        { x: gx + 18, y: 14, fill: colFaint, 'font-family': '"IBM Plex Mono", monospace', 'font-size': 8.5 },
        labels.prev || 'Prev'
      )
    );
  }
  svg.appendChild(legG);
  svg.appendChild(calloutGroup);
}
