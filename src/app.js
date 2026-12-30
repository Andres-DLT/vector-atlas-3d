/**
 * Controlador principal de Vector Atlas 3D: modo Guiado vs. Laboratorio,
 * 5 micro-experimentos, controles vivos de N y D (3D–64D), gráfico interactivo
 * Recall@K vs. Latencia frente a Fuerza Bruta, estado compartible en URL,
 * tour de bienvenida en 3 pasos y paridad total ES/EN.
 */

import { HNSWIndex, PRNG } from './hnsw.js';
import { buildDataset, encodeSemanticQuery, getItemLabel, DOMAINS } from './datasets.js';
import { computeRecall, runEfSweepBenchmark, renderBenchmarkSvg, formatMs } from './benchmark.js';
import { HNSWScene3D } from './scene3d.js';
import { createTranslator } from './i18n.js';
import { parseUrlState, syncUrlState } from './urlState.js';

const TOUR_STORAGE_KEY = 'vector_atlas_tour_v1';
const TOUR_STEPS = 3;
const BASE_EF_SWEEP = [6, 12, 20, 32, 48, 72];

function escapeHtml(s) {
  return String(s).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
}

function readStorage(key) {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function writeStorage(key, val) {
  try {
    window.localStorage.setItem(key, val);
  } catch {
    // Modo privado o almacenamiento bloqueado
  }
}

function copyTextFallback(text) {
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.setAttribute('readonly', '');
  ta.style.position = 'fixed';
  ta.style.opacity = '0';
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try {
    ok = document.execCommand('copy');
  } catch {
    ok = false;
  }
  document.body.removeChild(ta);
  return ok;
}

class VectorAtlasApp {
  constructor() {
    const { state: urlState, hasParams } = parseUrlState(window.location.search, window.location.hash);

    this.i18n = createTranslator(urlState.lang);
    this.theme = urlState.theme;
    this.viewMode = urlState.view;
    this.activeLesson = urlState.lesson;
    this.lessonsDone = new Set();
    this.lessonsVisible = true;
    this._efToggleLow = true;

    this.datasetId = urlState.ds;
    this.numVectors = urlState.n;
    this.dim = urlState.dim;
    this.M = urlState.m;
    this.efConstruction = urlState.efc;
    this.efSearch = urlState.efs;
    this.k = urlState.k;
    this.metric = urlState.metric;
    this.seed = urlState.seed;

    this.benchXMode = 'evals';
    this.dataset = null;
    this.index = null;
    this.lastSearch = null;
    this.lastBrute = null;
    this.lastSweep = [];
    this.prevSweep = [];
    this._lastGraphKey = '';
    this._hoveredBenchPt = null;
    this._lastSelectedNodeId = null;

    this.stepIdx = 0;
    this.isAnimating = false;
    this._animTimer = null;
    this._rebuildTimer = null;
    this._shareTimer = null;
    this._shareCopied = false;
    this._qRng = new PRNG(404);

    this.tourOpen = false;
    this.tourStep = 0;
    this._tourReturnFocus = null;

    this._cacheDom();
    this._syncControlsFromState();

    this.scene3d = new HNSWScene3D(this.el.viewportHost, {
      onSelectNode: (nodeId) => this.queryByNode(nodeId),
    });

    this._bindEvents();
    this.setTheme(this.theme, { sync: false });
    this.setLanguage(this.i18n.lang, { sync: false });
    this.setView(this.viewMode, { sync: false });
    this._selectLesson(this.activeLesson, { sync: false });
    this.rebuildIndex({ sync: hasParams });

    if (readStorage(TOUR_STORAGE_KEY) !== '1') {
      this.openTour(0, null);
    }
  }

  _cacheDom() {
    const id = (x) => document.getElementById(x);
    this.el = {
      srStatus: id('sr-status'),
      btnViewGuided: id('btn-view-guided'),
      btnViewLab: id('btn-view-lab'),
      btnOpenLab: id('btn-open-lab'),
      datasetSelect: id('dataset-select'),
      btnShare: id('btn-share'),
      btnTour: id('btn-tour'),
      btnLang: id('btn-lang'),
      btnTheme: id('btn-theme'),

      mRecall: id('metric-recall'),
      mEvals: id('metric-evals'),
      mSpeedup: id('metric-speedup'),
      mLayers: id('metric-layers'),
      mStep: id('metric-step'),

      lessonStrip: id('lesson-strip'),
      lessonBody: id('lesson-body'),
      btnToggleLessons: id('btn-toggle-lessons'),
      lessonTitle: id('lesson-title'),
      lessonDesc: id('lesson-desc'),
      btnLessonTry: id('btn-lesson-try'),
      btnLessonNext: id('btn-lesson-next'),

      queryForm: id('query-form'),
      queryInput: id('query-input'),
      queryChips: id('query-chips'),
      btnRandomQuery: id('btn-random-query'),
      btnAnimate: id('btn-animate'),
      stepSlider: id('step-slider'),
      stepReadout: id('step-readout'),
      chkEdges: id('chk-edges'),
      chkOrbit: id('chk-orbit'),
      viewportHost: id('atlas-viewport'),

      raceCard: id('race-card'),
      raceHnswText: id('race-hnsw-text'),
      raceBruteText: id('race-brute-text'),
      raceBarHnsw: id('race-bar-hnsw'),
      raceBarBrute: id('race-bar-brute'),
      raceScaleNote: id('race-scale-note'),

      sliderN: id('slider-n'),
      valN: id('val-n'),
      sliderDim: id('slider-dim'),
      valDim: id('val-dim'),
      sliderM: id('slider-m'),
      valM: id('val-m'),
      sliderEfC: id('slider-efc'),
      valEfC: id('val-efc'),
      sliderEfS: id('slider-efs'),
      valEfS: id('val-efs'),
      sliderK: id('slider-k'),
      valK: id('val-k'),
      metricSelect: id('metric-select'),
      inputSeed: id('input-seed'),
      btnSeedRand: id('btn-seed-rand'),
      btnRebuild: id('btn-rebuild'),

      layerStats: id('layer-stats'),
      resultsList: id('results-list'),
      benchChart: id('benchmark-chart'),
      benchReadout: id('bench-readout'),
      btnBenchEvals: id('btn-bench-evals'),
      btnBenchMs: id('btn-bench-ms'),
      traceLog: id('trace-log'),

      tourBackdrop: id('tour-backdrop'),
      tourDialog: id('tour-dialog'),
      tourStepBadge: id('tour-step-badge'),
      tourTitle: id('tour-title'),
      tourBody: id('tour-body'),
      btnTourClose: id('btn-tour-close'),
      btnTourSkip: id('btn-tour-skip'),
      btnTourBack: id('btn-tour-back'),
      btnTourNext: id('btn-tour-next'),
    };
  }

  _syncControlsFromState() {
    this.el.datasetSelect.value = this.datasetId;
    this.el.sliderN.value = String(this.numVectors);
    this.el.valN.textContent = String(this.numVectors);
    this.el.sliderDim.value = String(this.dim);
    this.el.valDim.textContent = `${this.dim}D`;
    this.el.sliderM.value = String(this.M);
    this.el.valM.textContent = String(this.M);
    this.el.sliderEfC.value = String(this.efConstruction);
    this.el.valEfC.textContent = String(this.efConstruction);
    this.el.sliderEfS.value = String(this.efSearch);
    this.el.valEfS.textContent = String(this.efSearch);
    this.el.sliderK.value = String(this.k);
    this.el.valK.textContent = String(this.k);
    this.el.metricSelect.value = this.metric;
    this.el.inputSeed.value = String(this.seed);
  }

  _getUrlState() {
    return {
      view: this.viewMode,
      lang: this.i18n.lang,
      lesson: this.activeLesson,
      ds: this.datasetId,
      n: this.numVectors,
      dim: this.dim,
      m: this.M,
      efc: this.efConstruction,
      efs: this.efSearch,
      k: this.k,
      metric: this.metric,
      seed: this.seed,
      theme: this.theme,
    };
  }

  _syncUrl() {
    return syncUrlState(this._getUrlState());
  }

  _announce(msg) {
    if (!this.el.srStatus) return;
    this.el.srStatus.textContent = '';
    requestAnimationFrame(() => {
      this.el.srStatus.textContent = msg;
    });
  }

  _scheduleRebuild() {
    if (this._rebuildTimer) clearTimeout(this._rebuildTimer);
    this._rebuildTimer = setTimeout(() => {
      this._rebuildTimer = null;
      this.rebuildIndex({ sync: true });
    }, 95);
  }

  setView(mode, { sync = true } = {}) {
    this.viewMode = mode === 'lab' ? 'lab' : 'guided';
    document.body.setAttribute('data-view', this.viewMode);
    this.el.btnViewGuided.classList.toggle('is-active', this.viewMode === 'guided');
    this.el.btnViewLab.classList.toggle('is-active', this.viewMode === 'lab');
    this.scene3d.resize();
    if (sync) this._syncUrl();
  }

  _selectLesson(idx, { sync = true } = {}) {
    this.activeLesson = Math.max(0, Math.min(4, idx));
    const n = this.activeLesson + 1;
    this.el.lessonTitle.textContent = this.i18n.t(`l${n}Title`);
    this.el.lessonDesc.textContent = this.i18n.t(`l${n}Body`, { n: this.numVectors });
    this.el.btnLessonTry.textContent = this.i18n.t(`l${n}Action`);
    document.querySelectorAll('.lesson-tab').forEach((tab) => {
      const ti = Number(tab.dataset.lesson);
      tab.classList.toggle('is-active', ti === this.activeLesson);
      tab.setAttribute('aria-pressed', String(ti === this.activeLesson));
      tab.classList.toggle('is-done', this.lessonsDone.has(ti));
    });
    if (sync) this._syncUrl();
  }

  _runLesson(idx) {
    this.lessonsDone.add(idx);
    if (idx === 0) {
      if (this.datasetId !== 'semantico') {
        this.datasetId = 'semantico';
        this.el.datasetSelect.value = 'semantico';
        this.rebuildIndex({ sync: false });
      }
      const q = this.i18n.t('chip1');
      this.el.queryInput.value = q;
      this._lastSelectedNodeId = null;
      this.runTextQuery(q, true);
    } else if (idx === 1) {
      this.setSearchStep(0);
      this.startAnimation();
    } else if (idx === 2) {
      this.scene3d.triggerBruteSweep(1600);
      this._renderRaceCard(true);
      this.setSearchStep(0);
      this.startAnimation();
    } else if (idx === 3) {
      this.efSearch = this._efToggleLow ? 8 : 48;
      this._efToggleLow = !this._efToggleLow;
      this._applyEfSearch(this.efSearch);
    } else if (idx === 4) {
      this.datasetId = 'espiral';
      this.el.datasetSelect.value = 'espiral';
      this.scene3d.autoOrbit = true;
      this.el.chkOrbit.checked = true;
      this.rebuildIndex({ sync: false });
      this.setSearchStep(0);
      this.startAnimation();
    }
    this._selectLesson(idx, { sync: true });
  }

  _applyEfSearch(ef) {
    this.efSearch = Math.max(6, Math.min(80, Math.round(ef)));
    this.el.sliderEfS.value = String(this.efSearch);
    this.el.valEfS.textContent = String(this.efSearch);
    this._runCurrentQuery(false);
    this._refreshSweepForActiveEf();
    this._renderBenchChart();
    this._syncUrl();
  }

  _runCurrentQuery(animate = false) {
    if (this._lastSelectedNodeId !== null && this.index?.nodes[this._lastSelectedNodeId]) {
      this._executeQueryVector(this.index.nodes[this._lastSelectedNodeId].vector, animate);
    } else {
      this.runTextQuery(this.el.queryInput.value, animate);
    }
  }

  async _copyShareLink() {
    const url = this._syncUrl() || window.location.href;
    let copied = false;
    if (navigator.clipboard?.writeText) {
      try {
        await navigator.clipboard.writeText(url);
        copied = true;
      } catch {
        copied = copyTextFallback(url);
      }
    } else {
      copied = copyTextFallback(url);
    }

    if (copied || url) {
      this._shareCopied = true;
      this.el.btnShare.classList.add('is-copied');
      this.el.btnShare.textContent = this.i18n.t('shareCopied');
      this._announce(this.i18n.t('shareCopied'));
      if (this._shareTimer) clearTimeout(this._shareTimer);
      this._shareTimer = setTimeout(() => {
        this._shareCopied = false;
        this.el.btnShare.classList.remove('is-copied');
        this.el.btnShare.textContent = this.i18n.t('btnShare');
      }, 2100);
    }
  }

  /* ---------- Tour de bienvenida en 3 pasos ---------- */

  openTour(step = 0, returnFocusEl = this.el.btnTour) {
    this.tourOpen = true;
    this.tourStep = Math.max(0, Math.min(TOUR_STEPS - 1, step));
    this._tourReturnFocus = returnFocusEl;
    this.el.tourBackdrop.hidden = false;
    this._renderTour();
    requestAnimationFrame(() => this.el.btnTourNext.focus());
  }

  closeTour(markSeen = true) {
    if (!this.tourOpen) return;
    this.tourOpen = false;
    this.el.tourBackdrop.hidden = true;
    if (markSeen) writeStorage(TOUR_STORAGE_KEY, '1');
    if (this._tourReturnFocus && typeof this._tourReturnFocus.focus === 'function') {
      this._tourReturnFocus.focus();
    }
  }

  _renderTour() {
    const idx = this.tourStep + 1;
    this.el.tourStepBadge.textContent = this.i18n.t('tourStep', { i: idx, n: TOUR_STEPS });
    this.el.tourTitle.textContent = this.i18n.t(`tourTitle${idx}`);
    this.el.tourBody.textContent = this.i18n.t(`tourBody${idx}`);
    this.el.btnTourBack.hidden = this.tourStep === 0;
    this.el.btnTourNext.textContent =
      this.tourStep === TOUR_STEPS - 1 ? this.i18n.t('tourDone') : this.i18n.t('tourNext');
    this.el.tourDialog.querySelectorAll('.tour-dot').forEach((dot) => {
      dot.classList.toggle('is-active', Number(dot.dataset.dot) === this.tourStep);
    });
  }

  _trapTourFocus(ev) {
    const focusables = Array.from(
      this.el.tourDialog.querySelectorAll('button:not([hidden]):not([disabled]), [tabindex]:not([tabindex="-1"])')
    );
    if (!focusables.length) return;
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    if (ev.shiftKey && document.activeElement === first) {
      ev.preventDefault();
      last.focus();
    } else if (!ev.shiftKey && document.activeElement === last) {
      ev.preventDefault();
      first.focus();
    }
  }

  _bindEvents() {
    this.el.btnViewGuided.addEventListener('click', () => this.setView('guided'));
    this.el.btnViewLab.addEventListener('click', () => this.setView('lab'));
    this.el.btnOpenLab.addEventListener('click', () => this.setView('lab'));
    this.el.btnShare.addEventListener('click', () => this._copyShareLink());
    this.el.btnTour.addEventListener('click', () => this.openTour(0, this.el.btnTour));

    // Tour controls + teclado (Escape, Tab trap, flechas)
    this.el.btnTourClose.addEventListener('click', () => this.closeTour(true));
    this.el.btnTourSkip.addEventListener('click', () => this.closeTour(true));
    this.el.btnTourBack.addEventListener('click', () => {
      this.tourStep = Math.max(0, this.tourStep - 1);
      this._renderTour();
    });
    this.el.btnTourNext.addEventListener('click', () => {
      if (this.tourStep >= TOUR_STEPS - 1) this.closeTour(true);
      else {
        this.tourStep++;
        this._renderTour();
      }
    });
    this.el.tourBackdrop.addEventListener('click', (ev) => {
      if (ev.target === this.el.tourBackdrop) this.closeTour(true);
    });
    document.addEventListener('keydown', (ev) => {
      if (!this.tourOpen) return;
      if (ev.key === 'Escape') {
        ev.preventDefault();
        this.closeTour(true);
      } else if (ev.key === 'Tab') {
        this._trapTourFocus(ev);
      } else if (ev.key === 'ArrowRight' && this.tourStep < TOUR_STEPS - 1) {
        this.tourStep++;
        this._renderTour();
      } else if (ev.key === 'ArrowLeft' && this.tourStep > 0) {
        this.tourStep--;
        this._renderTour();
      }
    });

    this.el.btnToggleLessons.addEventListener('click', () => {
      this.lessonsVisible = !this.lessonsVisible;
      this.el.lessonBody.hidden = !this.lessonsVisible;
      this.el.btnToggleLessons.textContent = this.lessonsVisible
        ? this.i18n.t('btnHideLessons')
        : this.i18n.t('btnShowLessons');
    });

    document.querySelectorAll('.lesson-tab').forEach((tab) => {
      tab.addEventListener('click', () => this._selectLesson(Number(tab.dataset.lesson)));
    });
    this.el.btnLessonTry.addEventListener('click', () => this._runLesson(this.activeLesson));
    this.el.btnLessonNext.addEventListener('click', () => this._selectLesson((this.activeLesson + 1) % 5));

    document.querySelectorAll('.btn-help[data-help]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const target = document.getElementById(btn.dataset.help);
        if (!target) return;
        const open = target.hidden;
        target.hidden = !open;
        btn.setAttribute('aria-expanded', open ? 'true' : 'false');
      });
    });

    this.el.queryChips.querySelectorAll('[data-chip]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const q = this.i18n.t(btn.dataset.chip);
        this.el.queryInput.value = q;
        this._lastSelectedNodeId = null;
        if (this.datasetId !== 'semantico') {
          this.datasetId = 'semantico';
          this.el.datasetSelect.value = 'semantico';
          this.rebuildIndex({ sync: true });
        }
        this.runTextQuery(q, true);
      });
    });

    this.el.datasetSelect.addEventListener('change', () => {
      this.datasetId = this.el.datasetSelect.value;
      this.rebuildIndex({ sync: true });
    });
    this.el.btnLang.addEventListener('click', () => this.setLanguage(this.i18n.lang === 'es' ? 'en' : 'es'));
    this.el.btnTheme.addEventListener('click', () => this.setTheme(this.theme === 'light' ? 'dark' : 'light'));

    this.el.queryForm.addEventListener('submit', (ev) => {
      ev.preventDefault();
      this._lastSelectedNodeId = null;
      this.runTextQuery(this.el.queryInput.value, true);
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

    // Controles de eje X en gráfico Recall vs. Latencia / Evaluaciones
    this.el.btnBenchEvals.addEventListener('click', () => this._setBenchXMode('evals'));
    this.el.btnBenchMs.addEventListener('click', () => this._setBenchXMode('ms'));

    // Controles vivos del índice HNSW (N, D, M, efConstruction, efSearch, Top-K, Métrica, Semilla)
    this.el.sliderN.addEventListener('input', () => {
      this.numVectors = Number(this.el.sliderN.value);
      this.el.valN.textContent = String(this.numVectors);
      this._selectLesson(this.activeLesson, { sync: false });
      this._scheduleRebuild();
    });
    this.el.sliderDim.addEventListener('input', () => {
      this.dim = Number(this.el.sliderDim.value);
      this.el.valDim.textContent = `${this.dim}D`;
      this._scheduleRebuild();
    });
    this.el.sliderM.addEventListener('input', () => {
      this.M = Number(this.el.sliderM.value);
      this.el.valM.textContent = String(this.M);
      this._scheduleRebuild();
    });
    this.el.sliderEfC.addEventListener('input', () => {
      this.efConstruction = Number(this.el.sliderEfC.value);
      this.el.valEfC.textContent = String(this.efConstruction);
      this._scheduleRebuild();
    });
    this.el.sliderEfS.addEventListener('input', () => {
      this._applyEfSearch(Number(this.el.sliderEfS.value));
    });
    this.el.sliderK.addEventListener('input', () => {
      this.k = Number(this.el.sliderK.value);
      this.el.valK.textContent = String(this.k);
      this._runCurrentQuery(false);
      this._runBenchmarkSweep(false);
      this._renderBenchChart();
      this._syncUrl();
    });
    this.el.metricSelect.addEventListener('change', () => {
      this.metric = this.el.metricSelect.value;
      this.rebuildIndex({ sync: true });
    });
    this.el.inputSeed.addEventListener('change', () => {
      const parsed = Math.max(1, Math.min(999999, Math.round(Number(this.el.inputSeed.value) || 2026)));
      this.seed = parsed;
      this.el.inputSeed.value = String(this.seed);
      this.rebuildIndex({ sync: true });
    });
    this.el.btnSeedRand.addEventListener('click', () => {
      this.seed = Math.floor(100 + Math.random() * 89999);
      this.el.inputSeed.value = String(this.seed);
      this.rebuildIndex({ sync: true });
    });
    this.el.btnRebuild.addEventListener('click', () => {
      if (this._rebuildTimer) {
        clearTimeout(this._rebuildTimer);
        this._rebuildTimer = null;
      }
      this.rebuildIndex({ sync: true });
    });
  }

  _setBenchXMode(mode) {
    this.benchXMode = mode === 'ms' ? 'ms' : 'evals';
    this.el.btnBenchEvals.classList.toggle('is-active', this.benchXMode === 'evals');
    this.el.btnBenchMs.classList.toggle('is-active', this.benchXMode === 'ms');
    this._renderBenchChart();
  }

  _getSweepEfValues() {
    return [...new Set([...BASE_EF_SWEEP, this.efSearch])].sort((a, b) => a - b);
  }

  _runBenchmarkSweep(savePrev = false) {
    const graphKey = `${this.datasetId}|${this.numVectors}|${this.dim}|${this.M}|${this.efConstruction}|${this.metric}|${this.seed}`;
    if (savePrev && this.lastSweep.length && this._lastGraphKey && this._lastGraphKey !== graphKey) {
      this.prevSweep = this.lastSweep;
    }
    this._lastGraphKey = graphKey;
    const numQueries = this.numVectors > 360 ? 14 : 20;
    this.lastSweep = runEfSweepBenchmark(this.index, {
      k: this.k,
      numQueries,
      efValues: this._getSweepEfValues(),
      seed: this.seed + 99,
    });
  }

  _refreshSweepForActiveEf() {
    if (!this.index) return;
    if (!this.lastSweep.some((pt) => pt.ef === this.efSearch)) {
      this._runBenchmarkSweep(false);
    }
  }

  _renderBenchChart() {
    if (!this.el.benchChart) return;
    renderBenchmarkSvg(this.el.benchChart, {
      sweep: this.lastSweep,
      prevSweep: this.prevSweep,
      activeEf: this.efSearch,
      xMode: this.benchXMode,
      dark: this.theme === 'dark',
      labels: {
        xEvals: this.i18n.t('chartXEvals'),
        xMs: this.i18n.t('chartXMs'),
        y: this.i18n.t('chartY'),
        brute: this.i18n.t('chartBrute'),
        prev: this.i18n.t('chartPrev'),
      },
      onSelectEf: (ef) => {
        this._applyEfSearch(ef);
        this._announce(`efSearch ${ef}`);
      },
      onHover: (pt) => {
        this._hoveredBenchPt = pt;
        this._renderBenchReadout();
      },
    });
    this._renderBenchReadout();
  }

  _renderBenchReadout() {
    if (!this.el.benchReadout || !this.lastSweep.length) return;
    const pt = this._hoveredBenchPt;
    if (pt && pt.kind === 'brute') {
      this.el.benchReadout.textContent = this.i18n.t('chartHoverBrute', {
        bf: pt.bruteDist,
        ms: formatMs(pt.bruteMs),
      });
      return;
    }
    if (pt && pt.kind === 'hnsw') {
      this.el.benchReadout.textContent = this.i18n.t('chartHoverHnsw', {
        ef: pt.ef,
        r: Math.round(pt.recall * 100),
        ev: Math.round(pt.avgDist),
        bf: pt.bruteDist,
        x: pt.speedup.toFixed(1),
        ms: formatMs(pt.avgMs),
      });
      return;
    }
    const active =
      this.lastSweep.find((s) => s.ef === this.efSearch) ||
      this.lastSweep.reduce((best, s) =>
        Math.abs(s.ef - this.efSearch) < Math.abs(best.ef - this.efSearch) ? s : best
      );
    this.el.benchReadout.textContent = this.i18n.t('chartNow', {
      ef: active.ef,
      r: Math.round(active.recall * 100),
      ev: Math.round(active.avgDist),
      bf: active.bruteDist,
      x: active.speedup.toFixed(1),
      ms: formatMs(active.avgMs),
    });
  }

  _renderLayerStats() {
    if (!this.index) return;
    const stats = this.index.getLayerStats();
    this.el.mLayers.textContent = `${stats.length} (L0..L${stats.length - 1})`;
    this.el.layerStats.innerHTML = stats
      .map(
        (s) =>
          `<span class="layer-pill mono">${escapeHtml(
            this.i18n.t('layerStat', { l: s.layer, n: s.nodes, e: s.edges })
          )}</span>`
      )
      .join('');
  }

  rebuildIndex({ sync = true } = {}) {
    this.stopAnimation();
    this._lastSelectedNodeId = null;
    this.dataset = buildDataset(this.datasetId, this.seed, { n: this.numVectors, dim: this.dim });
    this.index = new HNSWIndex({
      M: this.M,
      efConstruction: this.efConstruction,
      metric: this.metric,
      seed: this.seed,
      maxLevelCap: 3,
    });
    for (const it of this.dataset.items) {
      this.index.insert(it.vector, {
        label: it.label,
        labelEn: it.labelEn,
        domain: it.domain,
        px: it.px,
        py: it.py,
        pz: it.pz,
      });
    }

    this.scene3d.setIndex(this.index);
    this._renderLayerStats();

    this._runBenchmarkSweep(true);
    this._renderBenchChart();

    const defQ = this.i18n.lang === 'en' ? this.dataset.defaultQueryEn : this.dataset.defaultQuery;
    if (defQ) {
      this.el.queryInput.value = defQ;
      this.runTextQuery(defQ, false);
    } else {
      this.queryByNode(Math.floor(this.index.nodes.length * 0.42), false);
    }
    if (sync) this._syncUrl();
  }

  queryByNode(nodeId, animate = true) {
    const node = this.index.nodes[nodeId];
    if (!node) return;
    this._lastSelectedNodeId = nodeId;
    this.el.queryInput.value = getItemLabel(node.meta, this.i18n.lang);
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
    this.el.mSpeedup.textContent = this.i18n.t('speedupFmt', { x: speedup.toFixed(1) });

    const maxStep = Math.max(0, this.lastSearch.trace.length - 1);
    this.el.stepSlider.max = String(maxStep);
    this._renderResults();
    this._renderRaceCard(false);

    if (animate) {
      this.setSearchStep(0);
      this.startAnimation();
    } else {
      this.setSearchStep(maxStep);
    }
  }

  _renderRaceCard(replayAnim = false) {
    if (!this.lastSearch || !this.lastBrute) return;
    const hnsw = this.lastSearch.distComputations;
    const brute = Math.max(1, this.lastBrute.distComputations);
    const pct = Math.min(100, Math.round((hnsw / brute) * 100));
    const ratio = (brute / Math.max(1, hnsw)).toFixed(1);

    this.el.raceHnswText.textContent = `${hnsw} / ${brute} (${pct}%)`;
    this.el.raceBruteText.textContent = `${brute} / ${brute} (100%)`;

    if (replayAnim) {
      this.el.raceBarHnsw.style.width = '0%';
      this.el.raceBarBrute.style.width = '0%';
      requestAnimationFrame(() => {
        this.el.raceBarHnsw.style.width = `${pct}%`;
        this.el.raceBarBrute.style.width = '100%';
      });
    } else {
      this.el.raceBarHnsw.style.width = `${pct}%`;
      this.el.raceBarBrute.style.width = '100%';
    }

    this.el.raceScaleNote.textContent = this.i18n.t('raceScale', {
      x: ratio,
      n: this.numVectors,
      d: this.dim,
    });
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
        this.el.stepReadout.textContent = this.i18n.t('stepEnter', {
          l: ev.layer,
          n: ev.nodeId,
          d: ev.dist.toFixed(3),
        });
      } else if (ev.type === 'hop') {
        this.el.stepReadout.textContent = this.i18n.t('stepHop', {
          l: ev.layer,
          a: ev.from,
          b: ev.to,
          d: ev.dist.toFixed(3),
        });
      } else if (ev.type === 'drop') {
        this.el.stepReadout.textContent = this.i18n.t('stepDrop', {
          a: ev.fromLayer,
          b: ev.toLayer,
          n: ev.nodeId,
        });
      } else {
        this.el.stepReadout.textContent = this.i18n.t('stepL0', {
          a: ev.from,
          b: ev.to,
          s: this.i18n.t(ev.accepted ? 'accepted' : 'skipped'),
          d: ev.dist.toFixed(3),
        });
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
    const lang = this.i18n.lang;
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
        <span class="res-label">${escapeHtml(getItemLabel(r.node.meta, lang))}</span>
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
        if (ev.type === 'enter') {
          desc = this.i18n.t('trEnter', { l: ev.layer, n: ev.nodeId });
        } else if (ev.type === 'hop') {
          desc = this.i18n.t('trHop', { l: ev.layer, a: ev.from, b: ev.to, d: ev.dist.toFixed(3) });
        } else if (ev.type === 'drop') {
          desc = this.i18n.t('trDrop', { a: ev.fromLayer, b: ev.toLayer, n: ev.nodeId });
        } else {
          desc = this.i18n.t('trL0', {
            b: ev.to,
            s: this.i18n.t(ev.accepted ? 'trOk' : 'trSkip'),
            d: ev.dist.toFixed(3),
          });
        }
        return `<div class="trace-item mono${offset === 0 ? ' is-now' : ''}"><span>${i + 1}.</span><span>${escapeHtml(desc)}</span></div>`;
      })
      .join('');
  }

  setLanguage(lang, { sync = true } = {}) {
    const prevLang = this.i18n.lang;
    const prevChips = ['chip1', 'chip2', 'chip3'].map((k) => this.i18n.t(k));
    const prevDefaultQ = this.dataset
      ? prevLang === 'en'
        ? this.dataset.defaultQueryEn
        : this.dataset.defaultQuery
      : '';

    this.i18n.setLang(lang);
    const nextLang = this.i18n.lang;
    document.documentElement.lang = nextLang;
    document.title = this.i18n.t('pageTitle');
    const metaDesc = document.querySelector('meta[name="description"]');
    if (metaDesc) metaDesc.setAttribute('content', this.i18n.t('pageDesc'));

    this.el.btnLang.textContent = nextLang === 'es' ? 'ES / en' : 'es / EN';

    document.querySelectorAll('[data-i18n]').forEach((n) => {
      const k = n.getAttribute('data-i18n');
      if (k === 'themeDark' || k === 'themeLight') return;
      if (k === 'btnShare' && this._shareCopied) return;
      n.textContent = this.i18n.t(k);
    });
    document.querySelectorAll('[data-i18n-placeholder]').forEach((n) => {
      n.setAttribute('placeholder', this.i18n.t(n.getAttribute('data-i18n-placeholder')));
    });
    document.querySelectorAll('[data-i18n-aria]').forEach((n) => {
      n.setAttribute('aria-label', this.i18n.t(n.getAttribute('data-i18n-aria')));
    });

    this.el.btnTheme.textContent = this.theme === 'light' ? this.i18n.t('themeDark') : this.i18n.t('themeLight');
    this.el.btnAnimate.textContent = this.isAnimating ? this.i18n.t('btnPause') : this.i18n.t('btnAnimate');
    this.el.btnToggleLessons.textContent = this.lessonsVisible
      ? this.i18n.t('btnHideLessons')
      : this.i18n.t('btnShowLessons');
    if (this._shareCopied) this.el.btnShare.textContent = this.i18n.t('shareCopied');

    // Traducir el cuadro de consulta si coincide con consulta por defecto, chip o nodo activo
    if (this._lastSelectedNodeId !== null && this.index?.nodes[this._lastSelectedNodeId]) {
      this.el.queryInput.value = getItemLabel(this.index.nodes[this._lastSelectedNodeId].meta, nextLang);
    } else if (this.dataset) {
      const curQ = this.el.queryInput.value.trim();
      const chipIdx = prevChips.indexOf(curQ);
      if (chipIdx >= 0) {
        this.el.queryInput.value = this.i18n.t(`chip${chipIdx + 1}`);
      } else if (prevDefaultQ && curQ === prevDefaultQ) {
        this.el.queryInput.value = nextLang === 'en' ? this.dataset.defaultQueryEn : this.dataset.defaultQuery;
      }
    }

    this.scene3d.setLanguage(nextLang);
    this._selectLesson(this.activeLesson, { sync: false });
    this._renderLayerStats();
    this._renderRaceCard(false);
    this._renderBenchChart();
    this._renderTour();

    if (this.lastSearch && this.lastBrute) {
      const speedup = this.lastBrute.distComputations / Math.max(1, this.lastSearch.distComputations);
      this.el.mSpeedup.textContent = this.i18n.t('speedupFmt', { x: speedup.toFixed(1) });
      this._renderResults();
      this.setSearchStep(this.stepIdx);
    }
    if (sync) this._syncUrl();
  }

  setTheme(theme, { sync = true } = {}) {
    this.theme = theme === 'dark' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', this.theme);
    this.el.btnTheme.textContent = this.theme === 'light' ? this.i18n.t('themeDark') : this.i18n.t('themeLight');
    this.scene3d.applyTheme(this.theme === 'dark');
    this._renderBenchChart();
    if (this.lastSearch) this._renderResults();
    if (sync) this._syncUrl();
  }
}

window.addEventListener('DOMContentLoaded', () => {
  window.__vectorAtlas = new VectorAtlasApp();
});
