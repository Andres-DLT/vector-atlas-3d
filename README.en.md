# Vector Atlas 3D

[Open the live site](https://andres-dlt.github.io/vector-atlas-3d/?view=guided&lang=en) · [Documentación en español](README.md) · [Portfolio](https://andres-dlt.github.io/?lang=en)

How many distance calculations can a nearest-neighbor search skip before it starts missing relevant results?

## Try it

Keep the query and dataset fixed. Raise `efSearch` from 8 to 72 and compare the returned neighbors with the exact list. Watch the work counter even when the lists agree.

## How it works

HNSW uses sparse upper layers to cross the graph and denser lower layers to refine the answer. A larger candidate set can recover a missed neighbor, but each additional comparison costs work. In the synthetic semantic dataset, the mean rose from 49.34 to 129.51 distance evaluations per query with the same reported Recall@8 of 100%. These figures measure algorithmic work. Wall-clock latency also depends on the hardware and implementation.

## Verify locally

Run `node experiments/recall.mjs` with Node 22 or 24. The experiment reuses 1,000 queries per dataset across six search widths. Run `npm test` to compare the output with the published table. Look at the spiral dataset for a case where additional work changes recall.

## Read the source

- [`src/hnsw.js`](src/hnsw.js)
- [`src/datasets.js`](src/datasets.js)
- [`experiments/recall.mjs`](experiments/recall.mjs)
- [`experiments/README.md`](experiments/README.md)
- [`test/published.test.mjs`](test/published.test.mjs)
