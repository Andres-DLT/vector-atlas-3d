# ¿Cuándo conviene ampliar la búsqueda en HNSW?

En el atlas semántico, ampliar `efSearch` de 8 a 72 elevó el promedio de **49,34 a 129,51 evaluaciones de distancia** por consulta. En ambos casos se recuperaron los ocho vecinos exactos. En la espiral, subir de 8 a 12 mejoró el Recall@8 medio de 99,99 % a 100,00 % al redondear a dos decimales.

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
| semantico | 8 | 100.00% | 49.34 | 160 |
| semantico | 12 | 100.00% | 52.32 | 160 |
| semantico | 20 | 100.00% | 59.32 | 160 |
| semantico | 32 | 100.00% | 92.55 | 160 |
| semantico | 48 | 100.00% | 109.46 | 160 |
| semantico | 72 | 100.00% | 129.51 | 160 |
| clusters | 8 | 100.00% | 64.21 | 240 |
| clusters | 12 | 100.00% | 68.26 | 240 |
| clusters | 20 | 100.00% | 73.96 | 240 |
| clusters | 32 | 100.00% | 81.04 | 240 |
| clusters | 48 | 100.00% | 124.62 | 240 |
| clusters | 72 | 100.00% | 155.29 | 240 |
| espiral | 8 | 99.99% | 61.97 | 200 |
| espiral | 12 | 100.00% | 70.50 | 200 |
| espiral | 20 | 100.00% | 82.72 | 200 |
| espiral | 32 | 100.00% | 100.29 | 200 |
| espiral | 48 | 100.00% | 120.44 | 200 |
| espiral | 72 | 100.00% | 147.19 | 200 |

## Qué elegiría

Para estos datos, empezaría con 8 candidatos en el atlas y los clústeres. En la espiral probaría 12 antes de ampliar más la búsqueda. La tabla muestra promedios redondeados. Para exigir coincidencia perfecta en cada consulta hay que comprobar cada resultado individual.

Los vectores consultados se parecen a los del índice por construcción. Este ensayo no estima la latencia de servicio ni la calidad de embeddings reales. Antes de trasladar la decisión a producción, repetiría la comparación con consultas independientes, índices mayores, memoria de construcción y latencia p95 bajo carga.

[Explorar el atlas](https://andres-dlt.github.io/vector-atlas-3d/) · [Leer el motor](../src/hnsw.js)
