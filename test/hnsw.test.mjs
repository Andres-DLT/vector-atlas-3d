import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { HNSWIndex, cosineDistance, l2Distance } from '../src/hnsw.js';
import { buildDataset, encodeSemanticQuery, getItemLabel, projectVectorsTo3D } from '../src/datasets.js';
import { computeRecall, runEfSweepBenchmark } from '../src/benchmark.js';
import { I18N, createTranslator } from '../src/i18n.js';
import { parseUrlState, serializeUrlState, DEFAULT_URL_STATE } from '../src/urlState.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');

function hexToRgb(hex) {
  const clean = hex.trim().replace('#', '');
  const n = parseInt(clean, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function relLuminance(hex) {
  const [r, g, b] = hexToRgb(hex).map((c) => {
    const s = c / 255;
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrastRatio(hexA, hexB) {
  const l1 = relLuminance(hexA);
  const l2 = relLuminance(hexB);
  const hi = Math.max(l1, l2);
  const lo = Math.min(l1, l2);
  return (hi + 0.05) / (lo + 0.05);
}

function extractThemeVars(css, blockSelector) {
  const esc = blockSelector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const m = css.match(new RegExp(`${esc}\\s*\\{([^}]+)\\}`));
  assert.ok(m, `Bloque CSS faltante: ${blockSelector}`);
  const vars = {};
  for (const [, k, v] of m[1].matchAll(/(--[a-z-]+)\s*:\s*([^;]+);/g)) {
    vars[k] = v.trim();
  }
  return vars;
}

test('métricas coseno y L2 cumplen identidad y simetría', () => {
  const a = [1, 0, 0];
  const b = [0, 1, 0];
  assert.ok(Math.abs(cosineDistance(a, a)) < 1e-12);
  assert.ok(Math.abs(cosineDistance(a, b) - 1) < 1e-12);
  assert.ok(Math.abs(l2Distance(a, b) - Math.SQRT2) < 1e-12);
});

test('HNSW alcanza Recall@8 >= 0.85 con menos cómputo que fuerza bruta, traza multicapa y sweep con latencia real', () => {
  const ds = buildDataset('semantico', 2026);
  const idx = new HNSWIndex({ M: 8, efConstruction: 48, metric: 'cosine', seed: 2026 });
  for (const it of ds.items) idx.insert(it.vector, it);

  assert.equal(idx.nodes.length, 160);
  assert.ok(idx.maxLevel >= 1, 'El grafo debe crear al menos 2 capas');

  const q = encodeSemanticQuery('atención transformer logit lens', ds);
  const res = idx.search(q, 8, 32);
  const brute = idx.bruteForceSearch(q, 8);
  const recall = computeRecall(res.results, brute.results);

  assert.equal(res.results.length, 8);
  assert.ok(recall >= 0.85, `Recall esperado >= 0.85, obtenido ${recall}`);
  assert.ok(res.distComputations < brute.distComputations, 'HNSW debe evaluar menos distancias que fuerza bruta');
  assert.ok(res.trace.some((e) => e.type === 'enter'));
  assert.ok(res.trace.some((e) => e.type === 'drop'));

  const sweep = runEfSweepBenchmark(idx, { k: 8, numQueries: 12, efValues: [8, 24, 48] });
  assert.equal(sweep.length, 3);
  assert.ok(sweep[2].recall >= sweep[0].recall - 0.05);
  for (const row of sweep) {
    assert.ok(Number.isFinite(row.avgMs) && row.avgMs > 0, 'avgMs debe ser finito y > 0');
    assert.ok(Number.isFinite(row.bruteMs) && row.bruteMs > 0, 'bruteMs debe ser finito y > 0');
    assert.equal(row.bruteDist, 160);
  }
});

test('N (60..500) y D (3D..64D) generan vectores D-dimensionales reales con proyección PCA 3D y etiquetas bilingües', () => {
  for (const id of ['semantico', 'clusters', 'espiral']) {
    for (const [n, dim] of [
      [60, 3],
      [160, 16],
      [500, 64],
    ]) {
      const ds = buildDataset(id, 42, { n, dim });
      assert.equal(ds.items.length, n, `${id} debe producir exactamente ${n} vectores`);
      assert.equal(ds.dim, dim, `${id} debe tener dimensión ${dim}`);
      for (const it of ds.items) {
        assert.equal(it.vector.length, dim);
        assert.ok(Number.isFinite(it.px) && Number.isFinite(it.py) && Number.isFinite(it.pz));
        assert.ok(getItemLabel(it, 'es').length > 0);
        assert.ok(getItemLabel(it, 'en').length > 0);
      }
    }
  }

  // Verificar que consultas en inglés y español sobre Atlas Semántico funcionan y proyectan en D real
  const ds32 = buildDataset('semantico', 2026, { n: 160, dim: 32 });
  const qEs = encodeSemanticQuery('atención transformer', ds32);
  const qEn = encodeSemanticQuery('attention transformer', ds32);
  assert.equal(qEs.length, 32);
  assert.equal(qEn.length, 32);
  assert.ok(cosineDistance(qEs, qEn) < 0.2, 'Consultas ES y EN equivalentes deben caer cerca en R^D');

  const dsSpiral = buildDataset('espiral', 2026, { n: 80, dim: 3 });
  assert.ok(getItemLabel(dsSpiral.items[0], 'es').startsWith('Espiral-'));
  assert.ok(getItemLabel(dsSpiral.items[0], 'en').startsWith('Spiral-'));

  const proj = projectVectorsTo3D(ds32.items.map((it) => it.vector));
  assert.equal(proj.length, 160);
});

test('estado compartible en URL serializa, restaura (query y hash) y acota valores fuera de rango', () => {
  const custom = {
    view: 'lab',
    lang: 'en',
    lesson: 3,
    ds: 'espiral',
    n: 360,
    dim: 48,
    m: 12,
    efc: 64,
    efs: 40,
    k: 10,
    metric: 'l2',
    seed: 7777,
    theme: 'dark',
  };
  const qs = serializeUrlState(custom);
  const { state: parsed, hasParams } = parseUrlState(qs, '');
  assert.equal(hasParams, true);
  assert.deepEqual(parsed, custom);

  // Respaldo por hash
  const fromHash = parseUrlState('', `#${qs.slice(1)}`);
  assert.deepEqual(fromHash.state, custom);

  // Valores fuera de rango se acotan con seguridad
  const clamped = parseUrlState('?view=invalid&lang=fr&lesson=99&n=9999&dim=1&m=200&efc=1&efs=999&seed=-5', '');
  assert.equal(clamped.state.view, DEFAULT_URL_STATE.view);
  assert.equal(clamped.state.lang, DEFAULT_URL_STATE.lang);
  assert.equal(clamped.state.lesson, 4);
  assert.equal(clamped.state.n, 500);
  assert.equal(clamped.state.dim, 3);
  assert.equal(clamped.state.m, 16);
  assert.equal(clamped.state.efc, 16);
  assert.equal(clamped.state.efs, 80);
  assert.equal(clamped.state.seed, 1);
});

test('paridad 100% ES/EN: claves, placeholders, alternancia de idioma y cero fugas sin traducir', async () => {
  const esKeys = Object.keys(I18N.es).sort();
  const enKeys = Object.keys(I18N.en).sort();
  assert.deepEqual(esKeys, enKeys, 'Las claves i18n en ES y EN deben coincidir exactamente');

  const tr = createTranslator('es');
  assert.equal(tr.t('lblM'), 'M (enlaces/capa)');
  assert.equal(tr.t('lblMetric'), 'Métrica');

  tr.setLang('en');
  assert.equal(tr.lang, 'en');
  assert.equal(tr.t('lblM'), 'M (links/layer)');
  assert.equal(tr.t('lblMetric'), 'Metric');
  assert.equal(tr.t('metCosine'), 'Cosine (1 − cos)');
  assert.equal(tr.t('metL2'), 'Euclidean (L2)');
  assert.equal(tr.t('btnShare'), 'Copy link');
  assert.equal(tr.t('pfHome'), '← Portfolio Home');
  assert.equal(tr.t('tourTitle1'), '1. What you see');
  assert.equal(tr.t('tourTitle2'), '2. Why it matters');
  assert.equal(tr.t('tourTitle3'), '3. What to try right now');

  tr.setLang('es');
  assert.equal(tr.lang, 'es');
  assert.equal(tr.t('lblM'), 'M (enlaces/capa)');
  assert.equal(tr.t('tourTitle1'), '1. Qué ves');
  assert.equal(tr.t('tourTitle2'), '2. Por qué importa');
  assert.equal(tr.t('tourTitle3'), '3. Qué tocar ahora mismo');

  // Validar que cada clave no esté vacía y tenga exactamente las mismas variables {var} en ES y EN
  const leakedSpanishInEn = /\b(enlaces\/capa|Métrica|Fuerza Bruta|nodos|aristas|Copiar enlace|Autopista|Calles|Semilla|Dimensión|Vectores|Evaluaciones|Ahorro|Precisión|Reconstruir|Saltos)\b/i;
  for (const key of esKeys) {
    const esVal = I18N.es[key];
    const enVal = I18N.en[key];
    assert.ok(typeof esVal === 'string' && esVal.trim().length > 0, `Valor ES vacío: ${key}`);
    assert.ok(typeof enVal === 'string' && enVal.trim().length > 0, `Valor EN vacío: ${key}`);

    const esVars = Array.from(esVal.matchAll(/\{(\w+)\}/g), (m) => m[1]).sort();
    const enVars = Array.from(enVal.matchAll(/\{(\w+)\}/g), (m) => m[1]).sort();
    assert.deepEqual(esVars, enVars, `Variables de interpolación inconsistentes en ${key}`);

    assert.ok(!leakedSpanishInEn.test(enVal), `Posible texto en español sin traducir en I18N.en.${key}: "${enVal}"`);
  }

  // Verificar cobertura total en index.html y ausencia de literales dinámicos sin i18n en app.js
  const html = await fs.readFile(path.join(ROOT, 'index.html'), 'utf8');
  const appJs = await fs.readFile(path.join(ROOT, 'src/app.js'), 'utf8');

  for (const attr of ['data-i18n', 'data-i18n-aria', 'data-i18n-placeholder']) {
    for (const [, key] of html.matchAll(new RegExp(`${attr}="([^"]+)"`, 'g'))) {
      assert.ok(key in I18N.es && key in I18N.en, `Clave ${attr} faltante en I18N: ${key}`);
    }
  }
  assert.match(html, /data-i18n="lblM">M \(enlaces\/capa\)</);
  assert.match(html, /data-i18n="lblMetric">Métrica</);
  assert.match(html, /data-i18n="metCosine">Coseno/);
  assert.match(html, /data-i18n="metL2">Euclidiana/);
  assert.ok(!appJs.includes('nodos ·'), 'app.js no debe tener "nodos ·" hardcodeado fuera de i18n');
  assert.ok(!appJs.includes('× menos'), 'app.js no debe tener "× menos" hardcodeado fuera de i18n');
});

test('auditoría DOM, portafolio, tour, Open Graph (og.png 1200x630), responsividad y accesibilidad CSS', async () => {
  const html = await fs.readFile(path.join(ROOT, 'index.html'), 'utf8');
  const css = await fs.readFile(path.join(ROOT, 'css/styles.css'), 'utf8');
  const appJs = await fs.readFile(path.join(ROOT, 'src/app.js'), 'utf8');

  // 1. Integridad de IDs y drawers de ayuda
  const htmlIds = new Set(Array.from(html.matchAll(/\bid="([^"]+)"/g), (m) => m[1]));
  for (const [, refId] of appJs.matchAll(/\bid\('([^']+)'\)/g)) {
    assert.ok(htmlIds.has(refId), `ID faltante en index.html: ${refId}`);
  }
  for (const [, helpId] of html.matchAll(/data-help="([^"]+)"/g)) {
    assert.ok(htmlIds.has(helpId), `Drawer de ayuda faltante en index.html: ${helpId}`);
  }

  // 2. Enlace al portafolio principal en .portfolio-strip junto a las 6 demos
  const stripMatch = html.match(/<nav class="portfolio-strip"[\s\S]*?<\/nav>/);
  assert.ok(stripMatch, 'Falta nav.portfolio-strip');
  const strip = stripMatch[0];
  assert.ok(strip.includes('href="https://andres-dlt.github.io/"'), 'Falta enlace home al portafolio');
  assert.ok(strip.includes('data-i18n="pfHome"'), 'El enlace al portafolio debe estar traducido ES/EN');
  for (const slug of [
    'micro-gpt-cristal',
    'repo-metropolis',
    'radiance-sand',
    'vector-atlas-3d',
    'raft-chaos-lab',
    'criaturas-evolutivas',
  ]) {
    assert.ok(strip.includes(`https://andres-dlt.github.io/${slug}/`), `Falta enlace de demo: ${slug}`);
  }

  // 3. Tour de bienvenida (localStorage vector_atlas_tour_v1 + Escape + role=dialog)
  assert.ok(appJs.includes('vector_atlas_tour_v1'), 'El tour debe usar localStorage key vector_atlas_tour_v1');
  assert.ok(appJs.includes("'Escape'"), 'El tour debe cerrarse con la tecla Escape');
  assert.match(html, /id="tour-dialog"[^>]*role="dialog"[^>]*aria-modal="true"/);

  // 4. Meta tags Open Graph y Twitter + validación binaria de assets/og.png (1200x630)
  const ogUrl = 'https://andres-dlt.github.io/vector-atlas-3d/assets/og.png';
  assert.ok(html.includes(`property="og:image" content="${ogUrl}"`));
  assert.ok(html.includes(`name="twitter:image" content="${ogUrl}"`));
  assert.ok(html.includes('property="og:title"'));
  assert.ok(html.includes('property="og:description"'));
  assert.ok(html.includes('name="twitter:card" content="summary_large_image"'));

  const png = await fs.readFile(path.join(ROOT, 'assets/og.png'));
  assert.deepEqual(
    Array.from(png.subarray(0, 8)),
    [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a],
    'assets/og.png debe tener cabecera PNG válida'
  );
  const ogWidth = png.readUInt32BE(16);
  const ogHeight = png.readUInt32BE(20);
  assert.equal(ogWidth, 1200, `og.png ancho esperado 1200, obtenido ${ogWidth}`);
  assert.equal(ogHeight, 630, `og.png alto esperado 630, obtenido ${ogHeight}`);

  // 5. Accesibilidad y responsividad CSS (focus-visible, reduced-motion, <=768px, <=480px, contraste WCAG AA)
  assert.ok(css.includes(':focus-visible'), 'CSS debe incluir estilos :focus-visible');
  assert.ok(css.includes('@media (prefers-reduced-motion: reduce)'), 'CSS debe incluir prefers-reduced-motion');
  assert.ok(css.includes('@media (max-width: 768px)'), 'CSS debe incluir breakpoint <= 768px');
  assert.ok(css.includes('@media (max-width: 480px)'), 'CSS debe incluir breakpoint <= 480px');
  assert.ok(css.includes('overflow-x: clip'), 'CSS debe prevenir desbordamiento horizontal');

  const light = extractThemeVars(css, "[data-theme='light']");
  const dark = extractThemeVars(css, "[data-theme='dark']");
  for (const [name, vars] of [
    ['light', light],
    ['dark', dark],
  ]) {
    assert.ok(contrastRatio(vars['--ink'], vars['--bg-canvas']) >= 7.0, `${name}: --ink sobre --bg-canvas`);
    assert.ok(contrastRatio(vars['--ink-soft'], vars['--surface']) >= 4.5, `${name}: --ink-soft sobre --surface`);
    assert.ok(contrastRatio(vars['--ink-faint'], vars['--surface']) >= 4.5, `${name}: --ink-faint sobre --surface`);
    assert.ok(
      contrastRatio(vars['--accent-ink'], vars['--accent-bg']) >= 4.5,
      `${name}: --accent-ink sobre --accent-bg`
    );
  }
});
