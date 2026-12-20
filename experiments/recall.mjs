// node experiments/recall.mjs — sin paquetes externos ni acceso a red.
import { HNSWIndex } from '../src/hnsw.js';
import { buildDataset } from '../src/datasets.js';
import { runEfSweepBenchmark } from '../src/benchmark.js';

const efValues = [8, 12, 20, 32, 48, 72];
const runs = 10;
const numQueries = 100;
const k = 8;
console.log('| Dataset | efSearch | Recall@8 | Distances / query | Exact |');
console.log('| --- | ---: | ---: | ---: | ---: |');
for (const name of ['semantico', 'clusters', 'espiral']) {
  const results = Array.from({ length: runs }, (_, i) => {
    const seed = 2026 + i;
    const { items } = buildDataset(name, seed);
    const index = new HNSWIndex({ M: 8, efConstruction: 48, metric: 'cosine', seed });
    for (const item of items) index.insert(item.vector, item);
    // Se reutilizan las mismas consultas para comparar todas las amplitudes.
    return runEfSweepBenchmark(index, { k, efValues, numQueries, seed: 9000 + i });
  });
  efValues.forEach((ef, j) => {
    const mean = field => results.reduce((sum, rows) => sum + rows[j][field], 0) / runs;
    const recall = (100 * mean('recall')).toFixed(2);
    console.log(`| ${name} | ${ef} | ${recall}% | ${mean('avgDist').toFixed(2)} | ${mean('bruteDist')} |`);
  });
}
