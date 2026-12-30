import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { HNSWIndex } from '../src/hnsw.js';
import { buildDataset, encodeSemanticQuery } from '../src/datasets.js';
import { runEfSweepBenchmark, computeRecall } from '../src/benchmark.js';

const read = name => readFileSync(new URL('../' + name, import.meta.url), 'utf8').replaceAll('\r', '');

test('The published 3,000-query table matches the benchmark', () => {
  const program = fileURLToPath(new URL('../experiments/recall.mjs', import.meta.url));
  const table = execFileSync(process.execPath, [program], {encoding: 'utf8'}).replaceAll('\r', '').trim();
  const guide = read('README.en.md');
  for (const ef of [8, 72]) {
    const row = table.split('\n').find(line => line.startsWith('| semantico | ' + ef + ' |'));
    const [, , , recall, mean] = row.split('|').map(cell => cell.trim());
    assert.equal(recall, '100.00%');
    assert.ok(guide.includes(mean), 'Update the English guide after reviewing the benchmark.');
  }
  assert.equal(table.split('\n').length, 20);
  assert.ok(read('experiments/README.md').includes(table), 'Run node experiments/recall.mjs and review the results before publishing.');
});

test('The guided example and the 20-query table use the current index', () => {
  const doc = read('README.md');
  const ds = buildDataset('semantico', 2026);
  const index = new HNSWIndex({M: 8, efConstruction: 48, metric: 'cosine', seed: 2026});
  for (const item of ds.items) index.insert(item.vector, item);
  const q = encodeSemanticQuery(ds.defaultQuery, ds);
  const hit = index.search(q, 8, 28);
  assert.equal(computeRecall(hit.results, index.bruteForceSearch(q, 8).results), 1);
  assert.ok(doc.includes(hit.distComputations + ' evaluaciones de distancia'));
  const rows = runEfSweepBenchmark(index, { k: 8, numQueries: 20 });
  for (const ef of [12, 32, 72]) {
    const row = rows.find(r => r.ef === ef);
    assert.equal(row.recall, 1);
    assert.ok(doc.includes(['', ef, '100 %', row.avgDist.toFixed(2).replace('.', ','), row.bruteDist, ''].join(' | ').trim()));
  }
});
