import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { HNSWIndex, cosineDistance, l2Distance } from '../src/hnsw.js';
import { buildDataset, encodeSemanticQuery } from '../src/datasets.js';
import { computeRecall, runEfSweepBenchmark } from '../src/benchmark.js';
import { I18N } from '../src/i18n.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');

test('métricas coseno y L2 cumplen identidad y simetría', () => {
  const a = [1, 0, 0];
  const b = [0, 1, 0];
  assert.ok(Math.abs(cosineDistance(a, a)) < 1e-12);
  assert.ok(Math.abs(cosineDistance(a, b) - 1) < 1e-12);
  assert.ok(Math.abs(l2Distance(a, b) - Math.SQRT2) < 1e-12);
});

test('HNSW alcanza Recall@8 >= 0.85 con mucho menos cómputo que fuerza bruta y traza multicapa válida', () => {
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
});

test('todos los datasets y auditoría DOM/i18n son consistentes', async () => {
  for (const id of ['semantico', 'clusters', 'espiral']) {
    const ds = buildDataset(id, 42);
    assert.ok(ds.items.length >= 160);
  }
  // Paridad exacta de claves ES y EN
  const esKeys = Object.keys(I18N.es).sort();
  const enKeys = Object.keys(I18N.en).sort();
  assert.deepEqual(esKeys, enKeys, 'Las claves i18n en ES y EN deben coincidir exactamente');

  const html = await fs.readFile(path.join(ROOT, 'index.html'), 'utf8');
  const appJs = await fs.readFile(path.join(ROOT, 'src/app.js'), 'utf8');
  const htmlIds = new Set(Array.from(html.matchAll(/\bid="([^"]+)"/g), (m) => m[1]));
  for (const [, refId] of appJs.matchAll(/\bid\('([^']+)'\)/g)) {
    assert.ok(htmlIds.has(refId), `ID faltante en index.html: ${refId}`);
  }
  for (const [, helpId] of html.matchAll(/data-help="([^"]+)"/g)) {
    assert.ok(htmlIds.has(helpId), `Drawer de ayuda faltante en index.html: ${helpId}`);
  }
  for (const [, key] of html.matchAll(/data-i18n="([^"]+)"/g)) {
    assert.ok(key in I18N.es && key in I18N.en, `Clave i18n faltante: ${key}`);
  }
});
