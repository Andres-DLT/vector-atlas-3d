/**
 * Conjuntos de datos vectoriales 16D para Vector Atlas 3D:
 *  1. semantico: 160 conceptos reales de IA, RAG, sistemas distribuidos y gráficos
 *     con codificador de texto en vivo para consultas semánticas interactivas.
 *  2. clusters: 240 vectores en 6 clústeres gaussianos 16D.
 *  3. espiral: 200 vectores en una variedad helicoidal no lineal.
 */

import { PRNG } from './hnsw.js';

export const DOMAINS = [
  { id: 0, key: 'llm', es: 'Transformers & LLM', en: 'Transformers & LLM', color: '#c2451f', darkColor: '#e06d49', angle: 0.2 },
  { id: 1, key: 'rag', es: 'RAG & Vectores', en: 'RAG & Vectors', color: '#1b4d89', darkColor: '#5c98dc', angle: 1.0 },
  { id: 2, key: 'dist', es: 'Sistemas Distribuidos', en: 'Distributed Systems', color: '#176962', darkColor: '#49b3a9', angle: 1.85 },
  { id: 3, key: 'gfx', es: 'Gráficos & WebGL', en: 'Graphics & WebGL', color: '#a6690d', darkColor: '#d89b3c', angle: 2.65 },
  { id: 4, key: 'algo', es: 'Grafos & Algoritmos', en: 'Graphs & Algorithms', color: '#5c4d7d', darkColor: '#9b8ec4', angle: 3.45 },
  { id: 5, key: 'phys', es: 'Física & Evolución', en: 'Physics & Evolution', color: '#8f4f32', darkColor: '#cf825e', angle: 4.25 },
  { id: 6, key: 'db', es: 'Bases de Datos', en: 'Databases', color: '#396b54', darkColor: '#69ad8e', angle: 5.05 },
  { id: 7, key: 'sec', es: 'Criptografía & Red', en: 'Crypto & Networking', color: '#5e6572', darkColor: '#96a0b0', angle: 5.8 },
];

const CONCEPT_GROUPS = [
  {
    domain: 0,
    keywords: ['transformer', 'gpt', 'atencion', 'attention', 'logit', 'bpe', 'token', 'gelu', 'layernorm', 'beam', 'llm', 'ia', 'peso', 'gradiente'],
    items: [
      'Atención Causal Multicabeza', 'Logit Lens por Capas', 'Tokenización BPE', 'Activación GELU',
      'Pre-LayerNorm Residual', 'Cabeza de Inducción', 'Activation Patching', 'Cirugía de Cabezas ΔKL',
      'Búsqueda Beam 3 Pasos', 'Optimizador AdamW', 'Entropía Cruzada', 'Temperatura Softmax',
      'Embeddings Posicionales', 'Proyección Q·K·V', 'Retropropagación Analítica', 'Cuantización Int16',
      'Muestreo Top-K', 'Perplejidad del Modelo', 'Flujo Residual', 'Micro-Transformer',
    ],
  },
  {
    domain: 1,
    keywords: ['rag', 'vector', 'hnsw', 'embedding', 'coseno', 'indice', 'busqueda', 'retrieval', 'chunk', 'cita', 'semantico', 'recall'],
    items: [
      'Índice Jerárquico HNSW', 'Similitud Coseno', 'Búsqueda ANN Rápida', 'Recall@K vs Fuerza Bruta',
      'Recuperación RAG con Citas', 'Fragmentación de Documentos', 'Embeddings Densos', 'Re-ranking Semántico',
      'Heurística de Vecinos', 'Parámetro efSearch', 'Capas Expreso HNSW', 'Distancia Euclidiana L2',
      'Cuantización de Producto', 'Índice Invertido IVF', 'Búsqueda Híbrida BM25', 'Espacio Latente PCA',
      'Poda de Aristas', 'Grafo Navegable Pequeño', 'Consulta Semántica', 'Base Vectorial Local',
    ],
  },
  {
    domain: 2,
    keywords: ['raft', 'consenso', 'lider', 'split', 'brain', 'replica', 'log', 'quorum', 'rpc', 'particion', 'tolerancia', 'distribuido'],
    items: [
      'Consenso Raft', 'Elección de Líder', 'Split-Brain y Particiones', 'Replicación de Logs',
      'RPC AppendEntries', 'RPC RequestVote', 'Quórum de Mayoría', 'Seguridad de Elección',
      'Latido Heartbeat', 'Temporizador Aleatorio', 'Recuperación de Nodos', 'Máquina de Estados',
      'Tolerancia a Fallos', 'Invariante Log Matching', 'Commit Index Global', 'Término Monotónico',
      'Red Asíncrona con Pérdida', 'Consistencia Linealizable', 'Snapshot de Log', 'Aislamiento de Red',
    ],
  },
  {
    domain: 3,
    keywords: ['webgl', 'shader', 'luz', 'radiance', 'cascade', 'three', '3d', 'camara', 'sombra', 'optica', 'raymarching', 'gpu'],
    items: [
      'Radiance Cascades 2D', 'Iluminación Global GI', 'Shaders WebGL2 GLSL', 'Raymarching Angular',
      'Mapeo Tonal ACES', 'Penumbras Suaves 2D', 'Transmisión en Vidrio', 'Framebuffer Ping-Pong',
      'Cámara Orbital Three.js', 'Squarified Treemap 3D', 'Oclusión Ambiental', 'Texturas Procedimentales',
      'Raycasting Interactivo', 'Búfer HDR Compacto', 'Puentes Parabólicos 3D', 'Escena Día y Noche',
      'Difusión de Luz Color', 'Autómatas en GPU', 'Pipeline de Cascadas', 'Proyección Perspectiva',
    ],
  },
  {
    domain: 4,
    keywords: ['grafo', 'heap', 'arbol', 'dijkstra', 'treemap', 'complejidad', 'busqueda', 'orden', 'dinamica', 'estructura'],
    items: [
      'Montículo Binario Min-Heap', 'Descenso Codicioso', 'Grafo de Mundo Pequeño', 'Camino Más Corto',
      'Partición Espacial KD-Tree', 'Algoritmo Squarified', 'Búsqueda en Anchura BFS', 'Matriz de Adyacencia',
      'Diagonalización de Jacobi', 'Complejidad O(log N)', 'Tabla Hash Determinista', 'Árbol de Decisión',
      'Flujo Máximo', 'Componentes Conexas', 'Orden Topológico', 'Búsqueda A-Estrella',
      'Poda Alfa-Beta', 'Compresión LZ77', 'Filtro de Bloom', 'Cola de Prioridad',
    ],
  },
  {
    domain: 5,
    keywords: ['fisica', 'arena', 'fuego', 'acido', 'genetico', 'musculo', 'criatura', 'verlet', 'evolucion', 'neuroevolucion', 'gravedad'],
    items: [
      'Integración de Verlet', 'Resortes y Músculos', 'Neuroevolución Genética', 'Autómata Celular Arena',
      'Reacción Pólvora y Fuego', 'Corrosión Química Ácido', 'Arco Eléctrico en Agua', 'Selección por Torneo',
      'Elitismo Generacional', 'Mutación de Morfología', 'Fricción y Contacto', 'Gravedad Discreta',
      'Simulación de Humo', 'Solidificación de Lava', 'Oscilador Locomotor', 'Población Evolutiva',
      'Física de Cuerpos Blandos', 'Curva de Fitness', 'Coches Autónomos', 'Carrera Contra Campeona',
    ],
  },
  {
    domain: 6,
    keywords: ['sql', 'postgres', 'redis', 'indice', 'btree', 'transaccion', 'cache', 'stream', 'wal', 'acid'],
    items: [
      'Índice B-Tree', 'Write-Ahead Log WAL', 'Transacciones ACID', 'Caché Redis Streams',
      'Aislamiento Snapshot', 'Planificador de Consultas', 'Join por Hash', 'Particionado Horizontal',
      'Compactación LSM-Tree', 'Replicación Primaria', 'Índices GIN y GiST', 'Pool de Conexiones',
      'Serialización JSONB', 'Bloqueo Optimista', 'Vacuum y MVCC', 'Consulta Analítica',
      'Almacenamiento Columnar', 'Vista Materializada', 'Cursor Paginado', 'Respaldo Incremental',
    ],
  },
  {
    domain: 7,
    keywords: ['http', 'tls', 'hash', 'cripto', 'token', 'oauth', 'firma', 'tcp', 'latencia', 'api'],
    items: [
      'Handshake TLS 1.3', 'Firma Digital Ed25519', 'Control de Congestión TCP', 'Caché HTTP ETag',
      'Autenticación OAuth2', 'Limitador Token Bucket', 'Proxy Inverso Seguro', 'Hash Criptográfico SHA-256',
      'WebSockets Dúplex', 'Compresión Brotli', 'Encabezados CORS', 'Balanceo de Carga',
      'DNS sobre HTTPS', 'Certificados X.509', 'Enrutamiento BGP', 'Observabilidad Métricas',
      'Despliegue Blue-Green', 'CI/CD Automatizado', 'Contenedor Aislado', 'API REST Paginada',
    ],
  },
];

function gaussian(rng) {
  let u = 0;
  while (u <= 1e-10) u = rng.next();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng.next());
}

/** Genera el dataset vectorial seleccionado con coordenadas 2D de visualización (px, pz). */
export function buildDataset(datasetId = 'semantico', seed = 2026) {
  const rng = new PRNG(seed);
  const dim = 16;
  const items = [];

  if (datasetId === 'semantico') {
    // 8 centroides ortogonales suaves en R^16
    const centroids = DOMAINS.map((dom, dIdx) => {
      const c = new Float64Array(dim);
      c[(dIdx * 2) % dim] = 2.4;
      c[(dIdx * 2 + 1) % dim] = 1.6;
      c[(dIdx * 2 + 3) % dim] = 0.55;
      return { dom, vec: c };
    });

    for (const grp of CONCEPT_GROUPS) {
      const { dom, vec: base } = centroids[grp.domain];
      const baseAngle = dom.angle;
      const ringR = 11.5;

      grp.items.forEach((label, idx) => {
        const v = new Float64Array(dim);
        for (let j = 0; j < dim; j++) v[j] = base[j] + gaussian(rng) * 0.42;
        // Normalizar
        let norm = 0;
        for (let j = 0; j < dim; j++) norm += v[j] * v[j];
        norm = Math.sqrt(norm) || 1;
        for (let j = 0; j < dim; j++) v[j] /= norm;

        const a = baseAngle + (idx / grp.items.length - 0.5) * 0.62 + gaussian(rng) * 0.06;
        const r = ringR + gaussian(rng) * 2.5 + ((idx % 4) - 1.5) * 1.1;
        items.push({
          label,
          domain: grp.domain,
          vector: v,
          px: Math.cos(a) * r,
          pz: Math.sin(a) * r,
        });
      });
    }
    return { id: 'semantico', dim, items, domains: DOMAINS, defaultQuery: 'atención transformer logit lens' };
  }

  if (datasetId === 'clusters') {
    const kClusters = 6;
    const centroids = Array.from({ length: kClusters }, (_, cIdx) => {
      const c = new Float64Array(dim);
      c[(cIdx * 2) % dim] = 2.6;
      c[(cIdx * 2 + 1) % dim] = 1.4;
      const angle = (cIdx / kClusters) * Math.PI * 2;
      return { vec: c, cx: Math.cos(angle) * 11, cz: Math.sin(angle) * 11 };
    });

    for (let i = 0; i < 240; i++) {
      const dom = i % kClusters;
      const ctr = centroids[dom];
      const v = new Float64Array(dim);
      for (let j = 0; j < dim; j++) v[j] = ctr.vec[j] + gaussian(rng) * 0.55;
      items.push({
        label: `Vec-${i} (C${dom + 1})`,
        domain: dom,
        vector: v,
        px: ctr.cx + gaussian(rng) * 2.4,
        pz: ctr.cz + gaussian(rng) * 2.4,
      });
    }
    return { id: 'clusters', dim, items, domains: DOMAINS.slice(0, kClusters), defaultQuery: '' };
  }

  // Espiral / Variedad no lineal
  const count = 200;
  for (let i = 0; i < count; i++) {
    const arm = i % 2;
    const t = (i / count) * 3.4 * Math.PI;
    const r = 2.6 + (i / count) * 13.5;
    const ang = t + arm * Math.PI;
    const px = Math.cos(ang) * r + gaussian(rng) * 0.5;
    const pz = Math.sin(ang) * r + gaussian(rng) * 0.5;

    const v = new Float64Array(dim);
    v[0] = Math.cos(ang);
    v[1] = Math.sin(ang);
    v[2] = r / 16;
    v[3] = arm === 0 ? 1 : -1;
    for (let j = 4; j < dim; j++) {
      v[j] = Math.sin(t * (j - 2) * 0.35 + arm) * 0.5 + gaussian(rng) * 0.12;
    }
    items.push({
      label: `Espiral-${arm + 1}#${i}`,
      domain: arm === 0 ? 1 : 0,
      vector: v,
      px,
      pz,
    });
  }
  return { id: 'espiral', dim, items, domains: DOMAINS.slice(0, 2), defaultQuery: '' };
}

/** Codifica una consulta de texto libre sobre el Atlas Semántico combinando palabras clave + coincidencias. */
export function encodeSemanticQuery(text, dataset) {
  const normText = String(text || '')
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '');
  const tokens = normText.split(/[^a-z0-9]+/).filter((w) => w.length >= 2);
  const dim = dataset.dim;
  const out = new Float64Array(dim);
  let hits = 0;

  // Coincidencia directa por etiquetas del dataset
  for (const item of dataset.items) {
    const itemNorm = item.label
      .toLowerCase()
      .normalize('NFD')
      .replace(/[\u0300-\u036f]/g, '');
    let score = 0;
    for (const tk of tokens) {
      if (itemNorm.includes(tk)) score += 2.0;
    }
    if (score > 0) {
      for (let j = 0; j < dim; j++) out[j] += item.vector[j] * score;
      hits += score;
    }
  }

  // Coincidencia por palabras clave de dominio
  if (dataset.id === 'semantico') {
    for (const grp of CONCEPT_GROUPS) {
      let score = 0;
      for (const tk of tokens) {
        if (grp.keywords.some((kw) => kw.includes(tk) || tk.includes(kw))) score += 1.5;
      }
      if (score > 0) {
        const rep = dataset.items.find((it) => it.domain === grp.domain);
        if (rep) {
          for (let j = 0; j < dim; j++) out[j] += rep.vector[j] * score;
          hits += score;
        }
      }
    }
  }

  if (hits === 0 && dataset.items.length) {
    // Hash determinista si no hubo coincidencia léxica
    let h = 2166136261;
    for (let i = 0; i < normText.length; i++) h = Math.imul(h ^ normText.charCodeAt(i), 16777619);
    const pick = dataset.items[Math.abs(h) % dataset.items.length];
    return Float64Array.from(pick.vector);
  }

  let mag = 0;
  for (let j = 0; j < dim; j++) mag += out[j] * out[j];
  mag = Math.sqrt(mag) || 1;
  for (let j = 0; j < dim; j++) out[j] /= mag;
  return out;
}
