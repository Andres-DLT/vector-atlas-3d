/**
 * Conjuntos de datos vectoriales D-dimensionales (3D–64D) para Vector Atlas 3D:
 *  1. semantico: conceptos reales de IA, RAG, sistemas distribuidos y gráficos
 *     con etiquetas bilingües (ES/EN) y codificador de texto en vivo.
 *  2. clusters: vectores en 6 clústeres gaussianos en R^D.
 *  3. espiral: vectores en una variedad helicoidal no lineal en R^D.
 *
 * Todas las distancias HNSW se calculan en el espacio real de D dimensiones;
 * la posición 3D (px, py, pz) se obtiene proyectando los vectores D-dimensionales
 * mediante PCA determinista (iteración de potencias con deflación ortogonal).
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
    keywords: [
      'transformer', 'gpt', 'atencion', 'attention', 'logit', 'bpe', 'token', 'gelu',
      'layernorm', 'beam', 'llm', 'ia', 'ai', 'peso', 'weight', 'gradiente', 'gradient',
      'softmax', 'residual', 'backprop', 'perplexity',
    ],
    items: [
      ['Atención Causal Multicabeza', 'Causal Multi-Head Attention'],
      ['Logit Lens por Capas', 'Layer-by-Layer Logit Lens'],
      ['Tokenización BPE', 'BPE Tokenization'],
      ['Activación GELU', 'GELU Activation'],
      ['Pre-LayerNorm Residual', 'Pre-LayerNorm Residual'],
      ['Cabeza de Inducción', 'Induction Head'],
      ['Activation Patching', 'Activation Patching'],
      ['Cirugía de Cabezas ΔKL', 'Head Surgery ΔKL'],
      ['Búsqueda Beam 3 Pasos', '3-Step Beam Search'],
      ['Optimizador AdamW', 'AdamW Optimizer'],
      ['Entropía Cruzada', 'Cross-Entropy Loss'],
      ['Temperatura Softmax', 'Softmax Temperature'],
      ['Embeddings Posicionales', 'Positional Embeddings'],
      ['Proyección Q·K·V', 'Q·K·V Projection'],
      ['Retropropagación Analítica', 'Analytic Backpropagation'],
      ['Cuantización Int16', 'Int16 Quantization'],
      ['Muestreo Top-K', 'Top-K Sampling'],
      ['Perplejidad del Modelo', 'Model Perplexity'],
      ['Flujo Residual', 'Residual Stream'],
      ['Micro-Transformer', 'Micro-Transformer'],
    ],
  },
  {
    domain: 1,
    keywords: [
      'rag', 'vector', 'hnsw', 'embedding', 'coseno', 'cosine', 'indice', 'index',
      'busqueda', 'search', 'retrieval', 'chunk', 'cita', 'citation', 'semantico',
      'semantic', 'recall', 'euclidean', 'euclidiana', 'ann', 'bm25', 'pca',
    ],
    items: [
      ['Índice Jerárquico HNSW', 'Hierarchical HNSW Index'],
      ['Similitud Coseno', 'Cosine Similarity'],
      ['Búsqueda ANN Rápida', 'Fast ANN Search'],
      ['Recall@K vs Fuerza Bruta', 'Recall@K vs Brute Force'],
      ['Recuperación RAG con Citas', 'Cited RAG Retrieval'],
      ['Fragmentación de Documentos', 'Document Chunking'],
      ['Embeddings Densos', 'Dense Embeddings'],
      ['Re-ranking Semántico', 'Semantic Re-ranking'],
      ['Heurística de Vecinos', 'Neighbor Heuristic'],
      ['Parámetro efSearch', 'efSearch Parameter'],
      ['Capas Expreso HNSW', 'HNSW Express Layers'],
      ['Distancia Euclidiana L2', 'Euclidean L2 Distance'],
      ['Cuantización de Producto', 'Product Quantization'],
      ['Índice Invertido IVF', 'Inverted File Index IVF'],
      ['Búsqueda Híbrida BM25', 'Hybrid BM25 Search'],
      ['Espacio Latente PCA', 'PCA Latent Space'],
      ['Poda de Aristas', 'Edge Pruning'],
      ['Grafo Navegable Pequeño', 'Navigable Small-World Graph'],
      ['Consulta Semántica', 'Semantic Query'],
      ['Base Vectorial Local', 'Local Vector Store'],
    ],
  },
  {
    domain: 2,
    keywords: [
      'raft', 'consenso', 'consensus', 'lider', 'leader', 'split', 'brain', 'replica',
      'replication', 'log', 'quorum', 'rpc', 'particion', 'partition', 'tolerancia',
      'fault', 'distribuido', 'distributed', 'heartbeat', 'election',
    ],
    items: [
      ['Consenso Raft', 'Raft Consensus'],
      ['Elección de Líder', 'Leader Election'],
      ['Split-Brain y Particiones', 'Split-Brain & Partitions'],
      ['Replicación de Logs', 'Log Replication'],
      ['RPC AppendEntries', 'AppendEntries RPC'],
      ['RPC RequestVote', 'RequestVote RPC'],
      ['Quórum de Mayoría', 'Majority Quorum'],
      ['Seguridad de Elección', 'Election Safety'],
      ['Latido Heartbeat', 'Heartbeat Pulse'],
      ['Temporizador Aleatorio', 'Randomized Election Timer'],
      ['Recuperación de Nodos', 'Node Recovery'],
      ['Máquina de Estados', 'Replicated State Machine'],
      ['Tolerancia a Fallos', 'Fault Tolerance'],
      ['Invariante Log Matching', 'Log Matching Invariant'],
      ['Commit Index Global', 'Global Commit Index'],
      ['Término Monotónico', 'Monotonic Term'],
      ['Red Asíncrona con Pérdida', 'Lossy Async Network'],
      ['Consistencia Linealizable', 'Linearizable Consistency'],
      ['Snapshot de Log', 'Log Snapshot'],
      ['Aislamiento de Red', 'Network Isolation'],
    ],
  },
  {
    domain: 3,
    keywords: [
      'webgl', 'shader', 'shaders', 'luz', 'light', 'lighting', 'radiance', 'cascade',
      'three', '3d', 'camara', 'camera', 'sombra', 'shadow', 'optica', 'optics',
      'raymarching', 'gpu', 'glsl', 'render', 'graphics',
    ],
    items: [
      ['Radiance Cascades 2D', '2D Radiance Cascades'],
      ['Iluminación Global GI', 'Global Illumination GI'],
      ['Shaders WebGL2 GLSL', 'WebGL2 GLSL Shaders'],
      ['Raymarching Angular', 'Angular Raymarching'],
      ['Mapeo Tonal ACES', 'ACES Tone Mapping'],
      ['Penumbras Suaves 2D', 'Soft 2D Penumbras'],
      ['Transmisión en Vidrio', 'Glass Light Transmission'],
      ['Framebuffer Ping-Pong', 'Ping-Pong Framebuffer'],
      ['Cámara Orbital Three.js', 'Three.js Orbit Camera'],
      ['Squarified Treemap 3D', '3D Squarified Treemap'],
      ['Oclusión Ambiental', 'Ambient Occlusion'],
      ['Texturas Procedimentales', 'Procedural Textures'],
      ['Raycasting Interactivo', 'Interactive Raycasting'],
      ['Búfer HDR Compacto', 'Compact HDR Buffer'],
      ['Puentes Parabólicos 3D', '3D Parabolic Bridges'],
      ['Escena Día y Noche', 'Day & Night Scene'],
      ['Difusión de Luz Color', 'Colored Light Diffusion'],
      ['Autómatas en GPU', 'GPU Cellular Automata'],
      ['Pipeline de Cascadas', 'Cascade Render Pipeline'],
      ['Proyección Perspectiva', 'Perspective Projection'],
    ],
  },
  {
    domain: 4,
    keywords: [
      'grafo', 'graph', 'heap', 'arbol', 'tree', 'dijkstra', 'treemap', 'complejidad',
      'complexity', 'orden', 'sort', 'dinamica', 'estructura', 'algorithm', 'algoritmo',
      'bfs', 'astar', 'bloom', 'hash',
    ],
    items: [
      ['Montículo Binario Min-Heap', 'Binary Min-Heap'],
      ['Descenso Codicioso', 'Greedy Descent'],
      ['Grafo de Mundo Pequeño', 'Small-World Graph'],
      ['Camino Más Corto', 'Shortest Path'],
      ['Partición Espacial KD-Tree', 'KD-Tree Spatial Partition'],
      ['Algoritmo Squarified', 'Squarified Treemap Algorithm'],
      ['Búsqueda en Anchura BFS', 'Breadth-First Search BFS'],
      ['Matriz de Adyacencia', 'Adjacency Matrix'],
      ['Diagonalización de Jacobi', 'Jacobi Eigen-Decomposition'],
      ['Complejidad O(log N)', 'O(log N) Complexity'],
      ['Tabla Hash Determinista', 'Deterministic Hash Table'],
      ['Árbol de Decisión', 'Decision Tree'],
      ['Flujo Máximo', 'Maximum Flow'],
      ['Componentes Conexas', 'Connected Components'],
      ['Orden Topológico', 'Topological Sort'],
      ['Búsqueda A-Estrella', 'A-Star Search'],
      ['Poda Alfa-Beta', 'Alpha-Beta Pruning'],
      ['Compresión LZ77', 'LZ77 Compression'],
      ['Filtro de Bloom', 'Bloom Filter'],
      ['Cola de Prioridad', 'Priority Queue'],
    ],
  },
  {
    domain: 5,
    keywords: [
      'fisica', 'physics', 'arena', 'sand', 'fuego', 'fire', 'acido', 'acid', 'genetico',
      'genetic', 'musculo', 'muscle', 'criatura', 'creature', 'verlet', 'evolucion',
      'evolution', 'neuroevolucion', 'neuroevolution', 'gravedad', 'gravity', 'fitness',
    ],
    items: [
      ['Integración de Verlet', 'Verlet Integration'],
      ['Resortes y Músculos', 'Springs & Muscles'],
      ['Neuroevolución Genética', 'Genetic Neuroevolution'],
      ['Autómata Celular Arena', 'Falling-Sand Automaton'],
      ['Reacción Pólvora y Fuego', 'Gunpowder & Fire Reaction'],
      ['Corrosión Química Ácido', 'Acid Chemical Corrosion'],
      ['Arco Eléctrico en Agua', 'Electric Arc in Water'],
      ['Selección por Torneo', 'Tournament Selection'],
      ['Elitismo Generacional', 'Generational Elitism'],
      ['Mutación de Morfología', 'Morphology Mutation'],
      ['Fricción y Contacto', 'Friction & Contact'],
      ['Gravedad Discreta', 'Discrete Gravity'],
      ['Simulación de Humo', 'Smoke Simulation'],
      ['Solidificación de Lava', 'Lava Solidification'],
      ['Oscilador Locomotor', 'Locomotor Oscillator'],
      ['Población Evolutiva', 'Evolving Population'],
      ['Física de Cuerpos Blandos', 'Soft-Body Physics'],
      ['Curva de Fitness', 'Fitness Curve'],
      ['Coches Autónomos', 'Autonomous Cars'],
      ['Carrera Contra Campeona', 'Race Against Champion'],
    ],
  },
  {
    domain: 6,
    keywords: [
      'sql', 'postgres', 'redis', 'database', 'btree', 'transaccion', 'transaction',
      'cache', 'stream', 'wal', 'acid', 'mvcc', 'lsm', 'columnar', 'join',
    ],
    items: [
      ['Índice B-Tree', 'B-Tree Index'],
      ['Write-Ahead Log WAL', 'Write-Ahead Log WAL'],
      ['Transacciones ACID', 'ACID Transactions'],
      ['Caché Redis Streams', 'Redis Streams Cache'],
      ['Aislamiento Snapshot', 'Snapshot Isolation'],
      ['Planificador de Consultas', 'Query Planner'],
      ['Join por Hash', 'Hash Join'],
      ['Particionado Horizontal', 'Horizontal Sharding'],
      ['Compactación LSM-Tree', 'LSM-Tree Compaction'],
      ['Replicación Primaria', 'Primary Replication'],
      ['Índices GIN y GiST', 'GIN & GiST Indexes'],
      ['Pool de Conexiones', 'Connection Pooling'],
      ['Serialización JSONB', 'JSONB Serialization'],
      ['Bloqueo Optimista', 'Optimistic Locking'],
      ['Vacuum y MVCC', 'Vacuum & MVCC'],
      ['Consulta Analítica', 'Analytical Query'],
      ['Almacenamiento Columnar', 'Columnar Storage'],
      ['Vista Materializada', 'Materialized View'],
      ['Cursor Paginado', 'Keyset Paginated Cursor'],
      ['Respaldo Incremental', 'Incremental Backup'],
    ],
  },
  {
    domain: 7,
    keywords: [
      'http', 'tls', 'hash', 'cripto', 'crypto', 'oauth', 'firma', 'signature',
      'tcp', 'latencia', 'latency', 'api', 'websocket', 'cors', 'dns', 'network', 'security',
    ],
    items: [
      ['Handshake TLS 1.3', 'TLS 1.3 Handshake'],
      ['Firma Digital Ed25519', 'Ed25519 Digital Signature'],
      ['Control de Congestión TCP', 'TCP Congestion Control'],
      ['Caché HTTP ETag', 'HTTP ETag Caching'],
      ['Autenticación OAuth2', 'OAuth2 Authentication'],
      ['Limitador Token Bucket', 'Token Bucket Rate Limiter'],
      ['Proxy Inverso Seguro', 'Secure Reverse Proxy'],
      ['Hash Criptográfico SHA-256', 'SHA-256 Cryptographic Hash'],
      ['WebSockets Dúplex', 'Full-Duplex WebSockets'],
      ['Compresión Brotli', 'Brotli Compression'],
      ['Encabezados CORS', 'CORS Headers'],
      ['Balanceo de Carga', 'Load Balancing'],
      ['DNS sobre HTTPS', 'DNS over HTTPS'],
      ['Certificados X.509', 'X.509 Certificates'],
      ['Enrutamiento BGP', 'BGP Routing'],
      ['Observabilidad Métricas', 'Metrics Observability'],
      ['Despliegue Blue-Green', 'Blue-Green Deployment'],
      ['CI/CD Automatizado', 'Automated CI/CD'],
      ['Contenedor Aislado', 'Isolated Container'],
      ['API REST Paginada', 'Paginated REST API'],
    ],
  },
];

function gaussian(rng) {
  let u = 0;
  while (u <= 1e-10) u = rng.next();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng.next());
}

/** Devuelve la etiqueta localizada de un nodo según el idioma activo. */
export function getItemLabel(meta, lang = 'es') {
  if (!meta) return '';
  if (lang === 'en' && meta.labelEn) return meta.labelEn;
  return meta.label || '';
}

/**
 * Proyecta vectores reales en R^D hacia coordenadas 3D (px, py, pz) mediante PCA
 * determinista (covarianza centrada + iteración de potencias con deflación).
 * Preserva una orientación estable al cambiar N o D alineando signos con los ejes base.
 */
export function projectVectorsTo3D(vectors, { radius = 14.2, yRange = 1.15 } = {}) {
  const n = vectors.length;
  if (!n) return [];
  const dim = vectors[0].length;

  // 1. Media por dimensión
  const mean = new Float64Array(dim);
  for (let i = 0; i < n; i++) {
    const v = vectors[i];
    for (let j = 0; j < dim; j++) mean[j] += v[j];
  }
  for (let j = 0; j < dim; j++) mean[j] /= n;

  // 2. Matriz de covarianza D×D (simétrica, D <= 64 es instantáneo)
  const cov = new Float64Array(dim * dim);
  for (let i = 0; i < n; i++) {
    const v = vectors[i];
    for (let a = 0; a < dim; a++) {
      const da = v[a] - mean[a];
      const row = a * dim;
      for (let b = a; b < dim; b++) {
        cov[row + b] += da * (v[b] - mean[b]);
      }
    }
  }
  const invN = 1 / Math.max(1, n - 1);
  for (let a = 0; a < dim; a++) {
    for (let b = a; b < dim; b++) {
      const val = cov[a * dim + b] * invN;
      cov[a * dim + b] = val;
      cov[b * dim + a] = val;
    }
  }

  // 3. Top-3 autovectores con iteración de potencias y deflación ortogonal
  const basis = [];
  const mat = Float64Array.from(cov);
  const numComp = Math.min(3, dim);
  for (let c = 0; c < numComp; c++) {
    let w = new Float64Array(dim);
    w[c % dim] = 1;
    for (let j = 0; j < dim; j++) w[j] += 0.013 * ((j + c * 7 + 1) % 5);

    const ortho = (vec) => {
      for (const prev of basis) {
        let dot = 0;
        for (let j = 0; j < dim; j++) dot += vec[j] * prev[j];
        for (let j = 0; j < dim; j++) vec[j] -= dot * prev[j];
      }
      let norm = 0;
      for (let j = 0; j < dim; j++) norm += vec[j] * vec[j];
      norm = Math.sqrt(norm);
      if (norm > 1e-12) {
        for (let j = 0; j < dim; j++) vec[j] /= norm;
      }
      return norm;
    };

    ortho(w);
    const next = new Float64Array(dim);
    let eigval = 0;
    for (let it = 0; it < 28; it++) {
      next.fill(0);
      for (let a = 0; a < dim; a++) {
        const row = a * dim;
        let s = 0;
        for (let b = 0; b < dim; b++) s += mat[row + b] * w[b];
        next[a] = s;
      }
      eigval = ortho(next);
      w = Float64Array.from(next);
      if (eigval < 1e-12) break;
    }

    // Convención de signo determinista para evitar volteos bruscos al ajustar N o D
    if (w[c] < 0) {
      for (let j = 0; j < dim; j++) w[j] = -w[j];
    }
    basis.push(w);

    // Deflación: mat <- mat - eigval * w * w^T
    for (let a = 0; a < dim; a++) {
      const row = a * dim;
      const wa = eigval * w[a];
      for (let b = 0; b < dim; b++) {
        mat[row + b] -= wa * w[b];
      }
    }
  }

  // 4. Proyectar cada vector D-dimensional al espacio 3D y normalizar al plano de capa
  const raw = new Array(n);
  let maxPlanar = 1e-6;
  let maxY = 1e-6;
  for (let i = 0; i < n; i++) {
    const v = vectors[i];
    let p0 = 0;
    let p1 = 0;
    let p2 = 0;
    const b0 = basis[0];
    const b1 = basis[1];
    const b2 = basis[2];
    for (let j = 0; j < dim; j++) {
      const d = v[j] - mean[j];
      if (b0) p0 += d * b0[j];
      if (b1) p1 += d * b1[j];
      if (b2) p2 += d * b2[j];
    }
    raw[i] = [p0, p1, p2];
    const r = Math.hypot(p0, p1);
    if (r > maxPlanar) maxPlanar = r;
    if (Math.abs(p2) > maxY) maxY = Math.abs(p2);
  }

  const scaleXZ = radius / maxPlanar;
  const scaleY = yRange / maxY;
  return raw.map(([p0, p1, p2]) => ({
    px: p0 * scaleXZ,
    pz: p1 * scaleXZ,
    py: 0.35 + (p2 * scaleY + yRange) * 0.5,
  }));
}

export const DATASET_DEFAULTS = { semantico: 160, clusters: 240, espiral: 200 };
export const DIM_DEFAULT = 16;

/**
 * Genera el dataset vectorial seleccionado en R^dim (3 <= dim <= 64) y proyecta
 * los vectores de forma fiel al plano 3D de capas mediante PCA.
 */
export function buildDataset(datasetId = 'semantico', seed = 2026, opts = {}) {
  const rng = new PRNG(seed);
  const dim = Math.max(3, Math.min(64, Math.round(opts.dim ?? DIM_DEFAULT)));
  const total = Math.max(20, Math.min(1000, Math.round(opts.n ?? DATASET_DEFAULTS[datasetId] ?? 160)));
  const items = [];

  if (datasetId === 'semantico') {
    // 8 centroides bien separados en R^dim para cualquier dim ∈ [3, 64]
    const centroids = DOMAINS.map((dom, dIdx) => {
      const c = new Float64Array(dim);
      c[0] = Math.cos(dom.angle) * 2.5;
      c[1] = Math.sin(dom.angle) * 2.5;
      c[2] = (dIdx % 2 === 0 ? 1 : -1) * 0.85 + Math.cos(dom.angle * 2) * 0.35;
      for (let j = 3; j < dim; j++) {
        // Firmas ortogonales de dominio en dimensiones altas
        const slot = (j - 3) % DOMAINS.length;
        c[j] = slot === dIdx ? 1.55 : Math.sin((dIdx + 1) * (j + 1) * 0.73) * 0.28;
      }
      return { dom, vec: c };
    });

    // Orden round-robin por dominio para que cualquier N conserve todos los dominios
    const queue = [];
    const maxLen = Math.max(...CONCEPT_GROUPS.map((g) => g.items.length));
    for (let i = 0; i < maxLen; i++) {
      for (const grp of CONCEPT_GROUPS) if (i < grp.items.length) queue.push({ grp, i });
    }

    const noiseScale = 0.38 / Math.sqrt(Math.max(3, dim) / 16);
    for (let t = 0; t < total; t++) {
      const { grp, i: idx } = queue[t % queue.length];
      const copy = Math.floor(t / queue.length);
      const { vec: base } = centroids[grp.domain];
      const [esBase, enBase] = grp.items[idx];
      const label = copy ? `${esBase} ·${copy + 1}` : esBase;
      const labelEn = copy ? `${enBase} ·${copy + 1}` : enBase;

      const v = new Float64Array(dim);
      for (let j = 0; j < dim; j++) {
        const subDrift = j < 3 ? Math.cos(idx * 0.9 + j * 1.7) * 0.24 : 0;
        v[j] = base[j] + subDrift + gaussian(rng) * noiseScale;
      }
      let norm = 0;
      for (let j = 0; j < dim; j++) norm += v[j] * v[j];
      norm = Math.sqrt(norm) || 1;
      for (let j = 0; j < dim; j++) v[j] /= norm;

      items.push({ label, labelEn, domain: grp.domain, vector: v, px: 0, py: 0, pz: 0 });
    }

    const proj = projectVectorsTo3D(items.map((it) => it.vector));
    for (let i = 0; i < items.length; i++) {
      items[i].px = proj[i].px;
      items[i].py = proj[i].py;
      items[i].pz = proj[i].pz;
    }

    return {
      id: 'semantico',
      dim,
      items,
      domains: DOMAINS,
      defaultQuery: 'atención transformer logit lens',
      defaultQueryEn: 'attention transformer logit lens',
    };
  }

  if (datasetId === 'clusters') {
    const kClusters = 6;
    const centroids = Array.from({ length: kClusters }, (_, cIdx) => {
      const c = new Float64Array(dim);
      const angle = (cIdx / kClusters) * Math.PI * 2;
      c[0] = Math.cos(angle) * 2.8;
      c[1] = Math.sin(angle) * 2.8;
      c[2] = (cIdx % 2 === 0 ? 1 : -1) * 0.95;
      for (let j = 3; j < dim; j++) {
        c[j] = (j - 3) % kClusters === cIdx ? 1.7 : Math.cos((cIdx + 1) * (j + 2) * 0.61) * 0.25;
      }
      return { vec: c };
    });

    const spread = 0.52;
    for (let i = 0; i < total; i++) {
      const dom = i % kClusters;
      const ctr = centroids[dom];
      const v = new Float64Array(dim);
      for (let j = 0; j < dim; j++) v[j] = ctr.vec[j] + gaussian(rng) * spread;
      const lbl = `Vec-${i} (C${dom + 1})`;
      items.push({ label: lbl, labelEn: lbl, domain: dom, vector: v, px: 0, py: 0, pz: 0 });
    }

    const proj = projectVectorsTo3D(items.map((it) => it.vector));
    for (let i = 0; i < items.length; i++) {
      items[i].px = proj[i].px;
      items[i].py = proj[i].py;
      items[i].pz = proj[i].pz;
    }

    return {
      id: 'clusters',
      dim,
      items,
      domains: DOMAINS.slice(0, kClusters),
      defaultQuery: '',
      defaultQueryEn: '',
    };
  }

  // Espiral / Variedad no lineal en R^dim
  const count = total;
  for (let i = 0; i < count; i++) {
    const arm = i % 2;
    const frac = i / Math.max(1, count - 1);
    const t = frac * 3.4 * Math.PI;
    const r = 0.22 + frac * 1.15;
    const ang = t + arm * Math.PI;

    const v = new Float64Array(dim);
    v[0] = Math.cos(ang) * r * 2.4 + gaussian(rng) * 0.08;
    v[1] = Math.sin(ang) * r * 2.4 + gaussian(rng) * 0.08;
    v[2] = (arm === 0 ? 0.72 : -0.72) + (frac - 0.5) * 0.55 + gaussian(rng) * 0.08;
    for (let j = 3; j < dim; j++) {
      v[j] = Math.sin(t * (j - 1) * 0.32 + arm * 1.4) * 0.42 + gaussian(rng) * 0.1;
    }

    items.push({
      label: `Espiral-${arm + 1}#${i}`,
      labelEn: `Spiral-${arm + 1}#${i}`,
      domain: arm === 0 ? 1 : 0,
      vector: v,
      px: 0,
      py: 0,
      pz: 0,
    });
  }

  const proj = projectVectorsTo3D(items.map((it) => it.vector));
  for (let i = 0; i < items.length; i++) {
    items[i].px = proj[i].px;
    items[i].py = proj[i].py;
    items[i].pz = proj[i].pz;
  }

  return {
    id: 'espiral',
    dim,
    items,
    domains: DOMAINS.slice(0, 2),
    defaultQuery: '',
    defaultQueryEn: '',
  };
}

/** Codifica una consulta de texto libre (ES o EN) sobre el Atlas Semántico. */
export function encodeSemanticQuery(text, dataset) {
  const normText = String(text || '')
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '');
  const tokens = normText.split(/[^a-z0-9]+/).filter((w) => w.length >= 2);
  const dim = dataset.dim;
  const out = new Float64Array(dim);
  let hits = 0;

  // Coincidencia directa por etiquetas ES y EN del dataset
  for (const item of dataset.items) {
    const combined = `${item.label || ''} ${item.labelEn || ''}`
      .toLowerCase()
      .normalize('NFD')
      .replace(/[\u0300-\u036f]/g, '');
    let score = 0;
    for (const tk of tokens) {
      if (combined.includes(tk)) score += 2.0;
    }
    if (score > 0) {
      for (let j = 0; j < dim; j++) out[j] += item.vector[j] * score;
      hits += score;
    }
  }

  // Coincidencia por palabras clave de dominio (ES y EN)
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
