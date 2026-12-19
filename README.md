# Vector Atlas 3D

Índice vectorial **HNSW (Hierarchical Navigable Small World)** implementado íntegramente
desde cero en JavaScript puro —sin dependencias— acoplado a un **explorador 3D multicapa
en Three.js** que visualiza en vivo el descenso por capas expreso y compara Recall@K y
evaluaciones de distancia frente a fuerza bruta. Puente directo entre
[`fundamenta-rag`](https://github.com/Andres-DLT/fundamenta-rag) y gráficos 3D.

**▶ Explora en vivo: https://andres-dlt.github.io/vector-atlas-3d/**

## Qué incluye

- **Motor HNSW real** ([`src/hnsw.js`](src/hnsw.js)): asignación probabilística de capas
  $l = \lfloor -\ln(U) / \ln(M) \rfloor$, montículos binarios min/max-heap, selección
  heurística de vecinos, métricas Coseno y L2, y captura completa de la traza de búsqueda.
- **Visualizador multicapa 3D** ([`src/scene3d.js`](src/scene3d.js)): planos translúcidos
  para cada nivel `L0..L3`, ejes verticales entre capas y animación paso a paso de saltos
  codiciosos, descensos y expansión de haz `efSearch`.
- **Benchmark en vivo HNSW vs. Fuerza Bruta** ([`src/benchmark.js`](src/benchmark.js)):
  barrido real de `efSearch` midiendo `Recall@K`, distancias evaluadas y factor de ahorro.
- **3 datasets integrados** (*Atlas Semántico IA*, *Clústeres Gaussianos* y *Variedad
  Espiral*), consultas de texto libre, modo **Claro / Oscuro** y **ES / EN**.

## Uso local y pruebas

```bash
npm test      # pruebas de HNSW, Recall@8 >= 0.85, traza multicapa y auditoría DOM/i18n
npm run serve # abre http://localhost:8768
```

## Licencia

[MIT](LICENSE) — © 2026 Andres De La Torre F.
