# Vector Atlas 3D

**[Seguir una búsqueda en 3D](https://andres-dlt.github.io/vector-atlas-3d/)** · [Ficha en el portafolio](https://andres-dlt.github.io/?lang=es&q=vector-atlas-3d) · [English guide](README.en.md)

Aumenta `efSearch` y repite la misma consulta. El índice HNSW recorre un grafo de vecinos y conserva más candidatos al ampliar la búsqueda. La comparación con el recorrido exhaustivo permite ver cuándo calcular más distancias deja de mejorar el resultado.

[Código](#guía-del-código) · [Inicio local](#ejecutar-y-validar) · [Experimento reproducible](#experimento-reproducible) · [Qué representa la escena](#qué-representa-la-escena)

**¿Cuántas distancias hay que calcular para encontrar los ocho vecinos más cercanos?**
Este explorador deja seguir cada salto de un índice HNSW (*Hierarchical Navigable Small World*) y comprobar qué vecinos recupera frente a una búsqueda exhaustiva. Lo construí para que quienes diseñan sistemas de búsqueda o RAG puedan medir el coste de una aproximación y ver dónde se pierde precisión.

[Motor HNSW](src/hnsw.js) · [Experimento reproducible](#experimento-reproducible)

**[Comparativa de 3.000 consultas](experiments/README.md)** · En la espiral, ampliar la búsqueda recupera vecinos que faltaban. En el atlas semántico, solo aumenta el coste. Incluye el código y las seis configuraciones.

## Guía del código

El índice está en [`src/hnsw.js`](src/hnsw.js) y los datos en [`src/datasets.js`](src/datasets.js). Para comparar la búsqueda aproximada con la exhaustiva ejecuta `node experiments/recall.mjs` desde la raíz. Revisa en [`experiments/recall.mjs`](experiments/recall.mjs) cómo se cuentan las distancias.

### Comprobación práctica

Para comparar dos búsquedas, conserva los mismos vectores, consulta y número de vecinos. Cambia solo `efSearch` y registra la recuperación junto con las evaluaciones de distancia. Para medir tiempo real, usa también el mismo equipo y entorno de ejecución.

## Sigue una consulta

1. Abre **Atlas Semántico IA** con los valores iniciales. Busca `atención transformer logit lens` con **Buscar en HNSW**.
2. Pulsa **Animar saltos**. Observa cómo los enlaces de las capas superiores acercan la búsqueda al objetivo y cómo la capa base amplía el conjunto de candidatos.
3. Con coseno, `M = 8`, `efConstruction = 48` y `efSearch = 28`, el motor recupera **8 de 8 vecinos** con **87 evaluaciones de distancia** frente a 160 por fuerza bruta. Cambia `efSearch` y vuelve a medir sobre la misma consulta.

```mermaid
flowchart TB
    Q["Consulta · vector de 16 dimensiones"] --> H["HNSW · entrada en la capa más alta"]
    H --> G["Descenso codicioso por el grafo"]
    G --> B["Capa 0 · candidatos limitados por efSearch"]
    B --> A["8 vecinos aproximados"]
    Q --> F["Fuerza bruta · comparar con los 160 vectores"]
    F --> E["8 vecinos exactos"]
    A --> R["Recall@8 y distancias calculadas"]
    E --> R
    G -.-> V["Three.js · animación de la traza"]
    B -.-> V
    style R fill:#1b4d89,color:#fff,stroke:#1b4d89
```

## Qué representa la escena

El [motor en JavaScript](src/hnsw.js) asigna niveles aleatorios mediante $l = \lfloor -\ln(U) / \ln(M) \rfloor$, selecciona vecinos con una heurística de diversidad y usa dos montículos binarios para gestionar candidatos y resultados. Admite distancia coseno y euclídea (L2). Al construir el índice, `M` regula la conectividad y `efConstruction` la amplitud de búsqueda de vecinos. Al consultar, `efSearch` permite explorar más candidatos sin reconstruir el grafo.

La [escena en Three.js](src/scene3d.js) usa coordenadas de presentación y una altura por nivel. Las distancias se calculan en **16 dimensiones**. El [controlador](src/app.js) conecta los controles, las consultas por texto o por nodo, la animación, el gráfico y los modos claro y oscuro en español e inglés.

Los [tres conjuntos de datos](src/datasets.js) son sintéticos. El atlas agrupa 160 conceptos en ocho dominios. Los clústeres gaussianos contienen 240 puntos y la espiral, 200. La consulta textual combina etiquetas y palabras clave. Si nada coincide, una función hash elige un vector de forma determinista. El experimento mide el índice y deja fuera la calidad de un modelo de lenguaje.

## Experimento reproducible

Con `K = 8`, coincidir en siete vecinos con la búsqueda exacta equivale a un **Recall@8 de 87,5 %**. El [banco de pruebas](src/benchmark.js) perturba vectores del propio índice y usa las mismas 20 consultas para cada valor de `efSearch`. Esta es una selección de resultados con la configuración inicial y semilla 2026.

| efSearch | Recall@8 medio | Distancias por consulta | Fuerza bruta |
|---:|---:|---:|---:|
| 12 | 100 % | 51,85 | 160 |
| 32 | 100 % | 92,40 | 160 |
| 72 | 100 % | 129,95 | 160 |

**El coste depende de la consulta.** Al pasar de 12 a 72 candidatos, el coste medio de estas 20 consultas crece unas 2,5 veces sin ganar precisión. El [experimento de 3.000 consultas](experiments/README.md) amplía la comparación a diez semillas y tres conjuntos de datos. El cociente entre conteos de distancias mide trabajo ahorrado. Para estimar latencia en un proyecto como [Fundamenta](https://github.com/Andres-DLT/fundamenta-rag), habría que repetir la medición con sus vectores, consultas y hardware.

<details>
<summary>Reproducir la consulta y la tabla desde la raíz del repositorio</summary>

Ejecuta `node --input-type=module` con el siguiente código por entrada estándar, o guárdalo como `experimento.mjs` y usa `node experimento.mjs`.

```js
import { HNSWIndex } from './src/hnsw.js';
import { buildDataset, encodeSemanticQuery } from './src/datasets.js';
import { computeRecall, runEfSweepBenchmark } from './src/benchmark.js';

const ds = buildDataset('semantico', 2026);
const idx = new HNSWIndex({ M: 8, efConstruction: 48, metric: 'cosine', seed: 2026 });
for (const item of ds.items) idx.insert(item.vector, item);
const q = encodeSemanticQuery(ds.defaultQuery, ds);
const top = idx.search(q, 8, 28);
const exact = idx.bruteForceSearch(q, 8);
console.log(computeRecall(top.results, exact.results), top.distComputations, exact.distComputations);
console.table(runEfSweepBenchmark(idx, { k: 8, numQueries: 20 }));
```

</details>

## Ejecutar y validar

Con Node.js 22 o posterior y Python 3 puedes servir los archivos sin instalar paquetes adicionales. El repositorio incluye [Three.js](vendor/three.min.js). La vista 3D requiere WebGL.

```bash
git clone https://github.com/Andres-DLT/vector-atlas-3d.git
cd vector-atlas-3d
npm test
npm run serve
```

Abre [localhost en el puerto 8768](http://localhost:8768). Si tu intérprete se llama `python`, ejecuta `python -m http.server 8768` en lugar del último comando.

La [suite](test/hnsw.test.mjs) comprueba las distancias, la traza multicapa, la consistencia de los datos y las traducciones. Para la consulta de referencia con `efSearch = 32` exige Recall@8 ≥ 0,85 y menos cálculos que la búsqueda exacta.

## Licencia

[MIT](LICENSE) — © 2026 Andres De La Torre F.
