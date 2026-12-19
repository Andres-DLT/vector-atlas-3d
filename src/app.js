/**
 * Controlador principal de Vector Atlas 3D: construye el índice HNSW en vivo,
 * ejecuta consultas semánticas o por clic de nodo, anima los saltos entre capas
 * y grafica la curva real de Recall@K frente a fuerza bruta.
 */

import { HNSWIndex, PRNG } from './hnsw.js';
import { buildDataset, encodeSemanticQuery, DOMAINS } from './datasets.js';
import { computeRecall, runEfSweepBenchmark, drawBenchmarkChart } from './benchmark.js';
import { HNSWScene3D } from './scene3d.js';
import { createTranslator } from './i18n.js';

function escapeHtml(s) {
  return String(s).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
}

class VectorAtlasApp {
  constructor() {
    this.i18n = createTranslator('es');
    this.theme = 'light';
    this.datasetId = 'semantico';
    this.M = 8;
    this.efConstruction = 48;
    this.efSearch = 28;
    this.k = 8;
    this.metric = 'cosine';

    this.dataset = null;
    this.index = null;
    this.lastSearch = null;
    this.lastBrute = null;
    this.lastSweep = [];
    this.stepIdx = 0;
    this.isAnimating = false;
    this._animTimer = null;
    this._qRng = new PRNG(404);

    this._cacheDom();
    this.scene3d = new HNSWScene3D(this.el.viewportHost, {
      onSelectNode: (nodeId) => this.queryByNode(nodeId),
    });

    this._bindEvents();
    this.rebuildIndex();
  }

  _cacheDom() {
    const id = (x) => document.getElementById(x);
    this.el = {
      datasetSelect: id('dataset-select'),
      btnLang: id('btn-lang'),
      btnTheme: id('btn-theme'),

      mRecall: id('metric-recall'),
      mEvals: id('metric-evals'),
      mSpeedup: id('metric-speedup'),
      mLayers: id('metric-layers'),
      mStep: id('metric-step'),

      queryForm: id('query-form'),
      queryInput: id('query-input'),
      btnRandomQuery: id('btn-random-query'),
      btnAnimate: id('btn-animate'),
      stepSlider: id('step-slider'),
      stepReadout: id('step-readout'),
      chkEdges: id('chk-edges'),
      chkOrbit: id('chk-orbit'),
      viewportHost: id('atlas-viewport'),

      sliderM: id('slider-m'),
      valM: id('val-m'),
      sliderEfC: id('slider-efc'),
      valEfC: id('val-efc'),
      sliderEfS: id('slider-efs'),
      valEfS: id('val-efs'),
      sliderK: id('slider-k'),
      valK: id('val-k'),
      metricSelect: id('metric-select'),
      btnRebuild: id('btn-rebuild'),

      layerStats: id('layer-stats'),
      resultsList: id('results-list'),
      benchCanvas: id('benchmark-canvas'),
      traceLog: id('trace-log'),
    };
  }

  _bindEvents() {
    this.el.datasetSelect.addEventListener('change', () => {
      this.datasetId = this.el.datasetSelect.value;
      this.rebuildIndex();
    });
    this.el.btnLang.addEventListener('click', () => this.setLanguage(this.i18n.lang === 'es' ? 'en' : 'es'));
    this.el.btnTheme.addEventListener('click', () => this.setTheme(this.theme === 'light' ? 'dark' : 'light'));

    this.el.queryForm.addEventListener('submit', (ev) => {
      ev.preventDefault();
      this.runTextQuery(this.el.queryInput.value);
    });
    this.el.btnRandomQuery.addEventListener('click', () => {
      const pick = Math.floor(this._qRng.next() * this.index.nodes.length);
      this.queryByNode(pick);
    });

    this.el.btnAnimate.addEventListener('click', () => {
      if (this.isAnimating) this.stopAnimation();
      else this.startAnimation();
    });
    this.el.stepSlider.addEventListener('input', () => {
      this.stopAnimation();
      this.setSearchStep(Number(this.el.stepSlider.value));
    });
    this.el.chkEdges.addEventListener('change', () => this.scene3d.setShowEdges(this.el.chkEdges.checked));
    this.el.chkOrbit.addEventListener('change', () => {
      this.scene3d.autoOrbit = this.el.chkOrbit.checked;
    });

    this.el.sliderM.addEventListener('input', () => {
      this.M = Number(this.el.sliderM.value);
      this.el.valM.textContent = String(this.M);
    });
    this.el.sliderEfC.addEventListener('input', () => {
      this.efConstruction = Number(this.el.sliderEfC.value);
      this.el.valEfC.textContent = String(this.efConstruction);
    });
    this.el.sliderEfS.addEventListener('input', () => {
      this.efSearch = Number(this.el.sliderEfS.value);
      this.el.valEfS.textContent = String(this.efSearch);
      this.runTextQuery(this.el.queryInput.value, false);
      drawBenchmarkChart(this.el.benchCanvas, this.lastSweep, this.efSearch, this.theme === 'dark');
    });
    this.el.sliderK.addEventListener('input', () => {
      this.k = Number(this.el.sliderK.value);
      this.el.valK.textContent = String(this.k);
      this.runTextQuery(this.el.queryInput.value, false);
    });
    this.el.metricSelect.addEventListener('change', () => {
      this.metric = this.el.metricSelect.value;
      this.rebuildIndex();
    });
    this.el.btnRebuild.addEventListener('click', () => this.rebuildIndex());
  }

  rebuildIndex() {
    this.stopAnimation();
    this.dataset = buildDataset(this.datasetId, 2026);
    this.index = new HNSWIndex({
      M: this.M,
      efConstruction: this.efConstruction,
      metric: this.metric,
      seed: 2026,
      maxLevelCap: 3,
    });
    for (const it of this.dataset.items) {
      this.index.insert(it.vector, { label: it.label, domain: it.domain, px: it.px, pz: it.pz });
    }

    this.scene3d.setIndex(this.index);

    const stats = this.index.getLayerStats();
    this.el.mLayers.textContent = `${stats.length} (L0..L${stats.length - 1})`;
    this.el.layerStats.innerHTML = stats
      .map((s) => `<span class="layer-pill mono">L${s.layer}: ${s.nodes} nodos · ${s.edges} aristas</span>`)
      .join('');

    this.lastSweep = runEfSweepBenchmark(this.index, { k: this.k, numQueries: 20 });
    drawBenchmarkChart(this.el.benchCanvas, this.lastSweep, this.efSearch, this.theme === 'dark');

    if (this.dataset.defaultQuery) {
      this.el.queryInput.value = this.dataset.defaultQuery;
      this.runTextQuery(this.dataset.defaultQuery, false);
    } else {
      this.queryByNode(Math.floor(this.index.nodes.length * 0.42), false);
    }
  }

  queryByNode(nodeId, animate = true) {
    const node = this.index.nodes[nodeId];
    if (!node) return;
    this.el.queryInput.value = node.meta.label;
    this._executeQueryVector(node.vector, animate);
  }

  runTextQuery(text, animate = false) {
    const vec = encodeSemanticQuery(text, this.dataset);
    this._executeQueryVector(vec, animate);
  }

  _executeQueryVector(vec, animate) {
    this.stopAnimation();
    this.lastSearch = this.index.search(vec, this.k, this.efSearch);
    this.lastBrute = this.index.bruteForceSearch(vec, this.k);

    const recall = computeRecall(this.lastSearch.results, this.lastBrute.results);
    const speedup = this.lastBrute.distComputations / Math.max(1, this.lastSearch.distComputations);

    this.el.mRecall.textContent = `${Math.round(recall * 100)} %`;
    this.el.mEvals.textContent = `${this.lastSearch.distComputations} / ${this.lastBrute.distComputations}`;
    this.el.mSpeedup.textContent = `${speedup.toFixed(1)}× menos`;

    const maxStep = Math.max(0, this.lastSearch.trace.length - 1);
    this.el.stepSlider.max = String(maxStep);
    this._renderResults();

    if (animate) {
      this.setSearchStep(0);
      this.startAnimation();
    } else {
      this.setSearchStep(maxStep);
    }
  }

  setSearchStep(idx) {
    if (!this.lastSearch) return;
    const maxS = Math.max(0, this.lastSearch.trace.length - 1);
    this.stepIdx = Math.max(0, Math.min(idx, maxS));
    this.el.stepSlider.value = String(this.stepIdx);
    this.el.mStep.textContent = `${this.stepIdx + 1} / ${maxS + 1}`;

    const ev = this.lastSearch.trace[this.stepIdx];
    if (ev) {
      if (ev.type === 'enter') {
        this.el.stepReadout.textContent = `Entrada L${ev.layer} → #${ev.nodeId} (d=${ev.dist.toFixed(3)})`;
      } else if (ev.type === 'hop') {
        this.el.stepReadout.textContent = `Salto L${ev.layer}: #${ev.from} → #${ev.to} (d=${ev.dist.toFixed(3)})`;
      } else if (ev.type === 'drop') {
        this.el.stepReadout.textContent = `Descenso L${ev.fromLayer} ↓ L${ev.toLayer} en #${ev.nodeId}`;
      } else {
        this.el.stepReadout.textContent = `Capa 0: #${ev.from} → #${ev.to} (${ev.accepted ? 'aceptado' : 'descartado'}, d=${ev.dist.toFixed(3)})`;
      }
    }

    this.scene3d.renderSearchStep(this.lastSearch, this.stepIdx);
    this._renderTraceLog();
  }

  startAnimation() {
    if (!this.lastSearch?.trace?.length) return;
    this.isAnimating = true;
    this.el.btnAnimate.textContent = this.i18n.t('btnPause');
    if (this.stepIdx >= this.lastSearch.trace.length - 1) this.setSearchStep(0);

    const next = () => {
      if (!this.isAnimating) return;
      if (this.stepIdx >= this.lastSearch.trace.length - 1) {
        this.stopAnimation();
        return;
      }
      this.setSearchStep(this.stepIdx + 1);
      this._animTimer = setTimeout(next, 95);
    };
    this._animTimer = setTimeout(next, 95);
  }

  stopAnimation() {
    this.isAnimating = false;
    if (this._animTimer) clearTimeout(this._animTimer);
    this._animTimer = null;
    this.el.btnAnimate.textContent = this.i18n.t('btnAnimate');
  }

  _renderResults() {
    const truthIds = new Set(this.lastBrute.results.map((r) => r.id));
    this.el.resultsList.innerHTML = '';
    this.lastSearch.results.forEach((r, rank) => {
      const dom = DOMAINS[(r.node.meta.domain ?? 0) % DOMAINS.length];
      const exactHit = truthIds.has(r.id);
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'result-row';
      btn.innerHTML = `
        <span class="mono rank-num">#${rank + 1}</span>
        <i class="dom-dot" style="background:${this.theme === 'dark' ? dom.darkColor : dom.color}"></i>
        <span class="res-label">${escapeHtml(r.node.meta.label)}</span>
        <span class="mono res-dist">${r.dist.toFixed(3)} ${exactHit ? '✓' : '≈'}</span>
      `;
      btn.addEventListener('click', () => this.queryByNode(r.id, true));
      this.el.resultsList.appendChild(btn);
    });
  }

  _renderTraceLog() {
    const trace = this.lastSearch.trace;
    const start = Math.max(0, this.stepIdx - 7);
    const slice = trace.slice(start, this.stepIdx + 1).reverse();
    this.el.traceLog.innerHTML = slice
      .map((ev, offset) => {
        const i = this.stepIdx - offset;
        let desc = '';
        if (ev.type === 'enter') desc = `ENTER L${ev.layer} @ #${ev.nodeId}`;
        else if (ev.type === 'hop') desc = `HOP L${ev.layer}: #${ev.from} → #${ev.to} (d=${ev.dist.toFixed(3)})`;
        else if (ev.type === 'drop') desc = `DROP L${ev.fromLayer} → L${ev.toLayer} (#${ev.nodeId})`;
        else desc = `L0 VISIT #${ev.to} (${ev.accepted ? 'ok' : 'skip'}, d=${ev.dist.toFixed(3)})`;
        return `<div class="trace-item mono${offset === 0 ? ' is-now' : ''}"><span>${i + 1}.</span><span>${desc}</span></div>`;
      })
      .join('');
  }

  setLanguage(lang) {
    this.i18n.setLang(lang);
    document.documentElement.lang = lang;
    this.el.btnLang.textContent = lang === 'es' ? 'ES / en' : 'es / EN';
    document.querySelectorAll('[data-i18n]').forEach((n) => {
      const k = n.getAttribute('data-i18n');
      if (k === 'themeDark' || k === 'themeLight') return;
      n.textContent = this.i18n.t(k);
    });
    this.el.btnTheme.textContent = this.theme === 'light' ? this.i18n.t('themeDark') : this.i18n.t('themeLight');
  }

  setTheme(theme) {
    this.theme = theme === 'dark' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', this.theme);
    this.el.btnTheme.textContent = this.theme === 'light' ? this.i18n.t('themeDark') : this.i18n.t('themeLight');
    this.scene3d.applyTheme(this.theme === 'dark');
    drawBenchmarkChart(this.el.benchCanvas, this.lastSweep, this.efSearch, this.theme === 'dark');
    if (this.lastSearch) this._renderResults();
  }
}

window.addEventListener('DOMContentLoaded', () => {
  window.__vectorAtlas = new VectorAtlasApp();
});
