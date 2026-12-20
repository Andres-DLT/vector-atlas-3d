# ¿Cuándo conviene ampliar la búsqueda en HNSW?

En la espiral, pasar de 8 a 32 candidatos recuperó los últimos **0,30 puntos porcentuales de Recall@8** a cambio de **37,80 evaluaciones de distancia adicionales** por consulta, en promedio. En el atlas semántico, el mismo cambio elevó el coste sin recuperar un solo vecino más.

## Reproducir

Desde la raíz del repositorio, con Node.js 22 o 24, ejecuta lo siguiente. El [script](recall.mjs) imprime la tabla completa en Markdown sin instalar dependencias.

```sh
node experiments/recall.mjs
```

## Diseño

- Tres [conjuntos sintéticos](../src/datasets.js) en 16 dimensiones. Se construyen diez índices por conjunto con semillas de 2026 a 2035. Se mantienen fijos la distancia coseno, M = 8 y efConstruction = 48.
- Por cada índice se seleccionan 100 vectores con reemplazo y se añade ruido uniforme de ±0,07 por coordenada. Las semillas de consulta van de 9000 a 9009. El [barrido](../src/benchmark.js) reutiliza las consultas para las seis configuraciones.
- Cada fila resume 1.000 consultas. Recall@8 mide la fracción de los ocho vecinos exactos que devuelve el índice. Se cuentan evaluaciones de distancia, incluidas las repetidas al recorrer capas. La columna *Exact* indica el coste del recorrido exhaustivo.

## Resultados

| Dataset | efSearch | Recall@8 | Distances / query | Exact |
| --- | ---: | ---: | ---: | ---: |
| semantico | 8 | 100.00% | 54.67 | 160 |
| semantico | 12 | 100.00% | 59.75 | 160 |
| semantico | 20 | 100.00% | 70.44 | 160 |
| semantico | 32 | 100.00% | 124.97 | 160 |
| semantico | 48 | 100.00% | 154.02 | 160 |
| semantico | 72 | 100.00% | 172.19 | 160 |
| clusters | 8 | 100.00% | 69.19 | 240 |
| clusters | 12 | 100.00% | 75.16 | 240 |
| clusters | 20 | 100.00% | 84.80 | 240 |
| clusters | 32 | 100.00% | 98.98 | 240 |
| clusters | 48 | 100.00% | 157.91 | 240 |
| clusters | 72 | 100.00% | 213.64 | 240 |
| espiral | 8 | 99.70% | 62.96 | 200 |
| espiral | 12 | 99.80% | 71.80 | 200 |
| espiral | 20 | 99.80% | 84.48 | 200 |
| espiral | 32 | 100.00% | 100.76 | 200 |
| espiral | 48 | 100.00% | 119.45 | 200 |
| espiral | 72 | 100.00% | 144.07 | 200 |

## Qué elegiría

Para estos datos, empezaría con 8 candidatos en el atlas y los clústeres. En la espiral elegiría 32 si necesito recuperar los ocho vecinos en todas las consultas observadas. Probaría también 12 si el presupuesto de cómputo es menor.

Los vectores consultados se parecen a los del índice por construcción. Este ensayo no estima la latencia de servicio ni la calidad de embeddings reales. Antes de trasladar la decisión a producción, repetiría la comparación con consultas independientes, índices mayores, memoria de construcción y latencia p95 bajo carga.

[Explorar el atlas](https://andres-dlt.github.io/vector-atlas-3d/) · [Leer el motor](../src/hnsw.js)
