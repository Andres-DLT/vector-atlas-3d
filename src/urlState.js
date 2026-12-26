/**
 * Sincronización bidireccional de estado compartible en la URL (?query o #hash)
 * mediante `history.replaceState`, sin dependencias externas.
 */

const VALID_VIEWS = new Set(['guided', 'lab']);
const VALID_LANGS = new Set(['es', 'en']);
const VALID_DS = new Set(['semantico', 'clusters', 'espiral']);
const VALID_METRICS = new Set(['cosine', 'l2']);
const VALID_THEMES = new Set(['light', 'dark']);

export const DEFAULT_URL_STATE = {
  view: 'guided',
  lang: 'es',
  lesson: 0,
  ds: 'semantico',
  n: 160,
  dim: 16,
  m: 8,
  efc: 48,
  efs: 28,
  k: 8,
  metric: 'cosine',
  seed: 2026,
  theme: 'light',
};

function clampInt(raw, min, max, fallback) {
  if (raw === null || raw === undefined || raw === '') return fallback;
  const num = Number(raw);
  if (!Number.isFinite(num)) return fallback;
  return Math.max(min, Math.min(max, Math.round(num)));
}

/**
 * Extrae el estado de URL desde `search` (`?...`) con respaldo en `hash` (`#...`).
 */
export function parseUrlState(search = '', hash = '') {
  const s = String(search || '').replace(/^\?/, '');
  const h = String(hash || '').replace(/^#/, '');
  const params = new URLSearchParams(s || (h.includes('=') ? h : ''));
  const hasParams = Array.from(params.keys()).length > 0;

  const pickEnum = (key, valid, fallback) => {
    const val = params.get(key);
    return val && valid.has(val) ? val : fallback;
  };

  const state = {
    view: pickEnum('view', VALID_VIEWS, DEFAULT_URL_STATE.view),
    lang: pickEnum('lang', VALID_LANGS, DEFAULT_URL_STATE.lang),
    lesson: clampInt(params.get('lesson'), 0, 4, DEFAULT_URL_STATE.lesson),
    ds: pickEnum('ds', VALID_DS, DEFAULT_URL_STATE.ds),
    n: clampInt(params.get('n'), 60, 500, DEFAULT_URL_STATE.n),
    dim: clampInt(params.get('dim'), 3, 64, DEFAULT_URL_STATE.dim),
    m: clampInt(params.get('m'), 4, 16, DEFAULT_URL_STATE.m),
    efc: clampInt(params.get('efc'), 16, 96, DEFAULT_URL_STATE.efc),
    efs: clampInt(params.get('efs'), 6, 80, DEFAULT_URL_STATE.efs),
    k: clampInt(params.get('k'), 3, 15, DEFAULT_URL_STATE.k),
    metric: pickEnum('metric', VALID_METRICS, DEFAULT_URL_STATE.metric),
    seed: clampInt(params.get('seed'), 1, 999999, DEFAULT_URL_STATE.seed),
    theme: pickEnum('theme', VALID_THEMES, DEFAULT_URL_STATE.theme),
  };

  return { state, hasParams };
}

/**
 * Serializa el estado completo a un query string compacto y determinista.
 */
export function serializeUrlState(state) {
  const p = new URLSearchParams();
  p.set('view', VALID_VIEWS.has(state.view) ? state.view : DEFAULT_URL_STATE.view);
  p.set('lang', VALID_LANGS.has(state.lang) ? state.lang : DEFAULT_URL_STATE.lang);
  p.set('lesson', String(clampInt(state.lesson, 0, 4, DEFAULT_URL_STATE.lesson)));
  p.set('ds', VALID_DS.has(state.ds) ? state.ds : DEFAULT_URL_STATE.ds);
  p.set('n', String(clampInt(state.n, 60, 500, DEFAULT_URL_STATE.n)));
  p.set('dim', String(clampInt(state.dim, 3, 64, DEFAULT_URL_STATE.dim)));
  p.set('m', String(clampInt(state.m, 4, 16, DEFAULT_URL_STATE.m)));
  p.set('efc', String(clampInt(state.efc, 16, 96, DEFAULT_URL_STATE.efc)));
  p.set('efs', String(clampInt(state.efs, 6, 80, DEFAULT_URL_STATE.efs)));
  p.set('k', String(clampInt(state.k, 3, 15, DEFAULT_URL_STATE.k)));
  p.set('metric', VALID_METRICS.has(state.metric) ? state.metric : DEFAULT_URL_STATE.metric);
  p.set('seed', String(clampInt(state.seed, 1, 999999, DEFAULT_URL_STATE.seed)));
  if (state.theme === 'dark') p.set('theme', 'dark');
  return `?${p.toString()}`;
}

/**
 * Actualiza la barra de direcciones con `history.replaceState` sin recargar ni ensuciar historial.
 */
export function syncUrlState(state) {
  if (typeof window === 'undefined' || !window.history?.replaceState) return '';
  const query = serializeUrlState(state);
  const nextUrl = `${window.location.pathname}${query}`;
  try {
    window.history.replaceState(null, '', nextUrl);
  } catch {
    // Entornos sandboxed o file:// pueden rechazar replaceState
  }
  return window.location.href;
}
