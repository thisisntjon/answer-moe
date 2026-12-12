/**
 * Answer-Airlock Kinetic Explorer (/sim/answer-airlock/)
 * Strict-CSP, zero-dependency vanilla ES module (< 6 KB gzip).
 */
import { SANDBOX_PRESETS, buildSandboxPanel } from './airlock-sandbox.js';
import { animateCapsuleAlongRoute, buildAirlockSchematic } from './airlock-svg-stage.js';
import { buildCasSealSvg, buildNadSlopegraphSvg, buildTimelineSvg, buildTokenWallSvg } from './airlock-charts.js';

function h(tag, attrs, ...children) {
  const n = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined || v === false) continue;
      if (k === 'class') n.className = v;
      else if (k === 'on') for (const [ev, fn] of Object.entries(v)) n.addEventListener(ev, fn);
      else if (k === 'value' && (tag === 'input' || tag === 'select' || tag === 'progress')) n[k] = v;
      else n.setAttribute(k, v === true ? '' : String(v));
    }
  }
  for (const ch of children.flat()) {
    if (ch !== null && ch !== undefined && ch !== false) {
      n.appendChild(typeof ch === 'string' || typeof ch === 'number' ? document.createTextNode(String(ch)) : ch);
    }
  }
  return n;
}

const dc = (d) => (d === 'ADMIT' ? 'admit' : (d === 'ABSTAIN' || d === 'PENDING_GPU') ? 'abstain' : 'quarantine');
const sc = (v) => (/^(PASS|ENTAILED|VERIFIED|ADMITTED)/.test(v) ? 'aa-stage-ok' : /^(ABSTAINED|AWAITING)/.test(v) ? 'aa-stage-warn' : /^(BLOCKED|REJECTED|QUARANTINED)/.test(v) ? 'aa-stage-fail' : '');
const CATS = {
  authentic_grounded: 'Authentic grounded',
  decorative_citation: 'Decorative citation',
  contradicted_citation: 'Contradicted citation',
  seo_aggregator_blocked: 'SEO blocked',
  ambiguous_or_speculative: 'Ambiguous or speculative',
  bitemporal_supersession: 'Bi-temporal update',
};
const STAGES = { uri_gate: '1. URI gate', claimify_gate: '2. Claimify', entailment_gate: '3. Entailment', cas_archive: '4. CAS SHA-256', bitemporal_write: '5. Bi-temporal DB' };
const btn = (label, active, click, cls = 'aa-btn') => h('button', { type: 'button', class: cls, 'aria-pressed': active === null ? null : String(Boolean(active)), on: { click } }, label);
const card = (id, badge, badgeCls, body, cls = 'aa-card aa-card-active', old = false) =>
  h('div', { class: cls }, h('div', { class: 'aa-row-top' }, h('span', { class: old ? 'aa-mono aa-superseded' : 'aa-mono' }, id), h('span', { class: `aa-badge ${badgeCls}` }, badge)), h('div', { class: old ? 'aa-superseded' : null }, body));

export async function mountAnswerAirlock(rootEl, opts = {}) {
  const url = opts.replayUrl || rootEl.getAttribute('data-replay-url') || '../data/public_replay/answer_airlock_replay.json';
  rootEl.classList.add('aa-root');
  rootEl.replaceChildren(h('p', { class: 'aa-note' }, 'Loading verified replay bundle...'));

  let data;
  try {
    if (opts.data) data = opts.data;
    else {
      const r = await fetch(url, { credentials: 'same-origin' });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      data = await r.json();
    }
  } catch (err) {
    rootEl.replaceChildren(h('p', { class: 'aa-note' }, `Failed to load replay bundle (${err.message}).`));
    return null;
  }

  const allCases = data.adversarial_airlock_cases;
  const caseById = Object.fromEntries(allCases.map((c) => [c.case_id, c]));
  let cancelAnim = () => {};

  const st = {
    tab: 'airlock', vFilter: 'ALL', cFilter: 'ALL', selId: allCases[0]?.case_id || '',
    snapIdx: 0, ftsIdx: 0, nadMode: 'gepa', timer: null, sweepIdx: -1,
    cinema: false, tampered: false, brokenAppend: false,
    sbOpen: false, sbUri: SANDBOX_PRESETS[0].uri, sbStmt: SANDBOX_PRESETS[0].statement, sbQuote: SANDBOX_PRESETS[0].quote, sbRes: null,
  };

  const stopSweep = () => { if (st.timer !== null) { clearInterval(st.timer); st.timer = null; } };
  const startBarrage = () => {
    stopSweep();
    Object.assign(st, { vFilter: 'ALL', cFilter: 'ALL', sbRes: null, tampered: false, sweepIdx: 0, selId: allCases[0].case_id });
    render();
    st.timer = setInterval(() => {
      st.sweepIdx += 1;
      if (st.sweepIdx >= allCases.length) { stopSweep(); st.sweepIdx = -1; render(); return; }
      st.selId = allCases[st.sweepIdx].case_id;
      render();
    }, 820);
  };

  const tally = () => {
    if (st.sweepIdx < 0) {
      const s = data.airlock_summary;
      return { admitted: s.admitted_count, abstained: s.abstained_count, quarantined: s.quarantined_count };
    }
    const sl = allCases.slice(0, st.sweepIdx + 1);
    return {
      admitted: sl.filter((c) => c.decision === 'ADMIT').length,
      abstained: sl.filter((c) => c.decision === 'ABSTAIN').length,
      quarantined: sl.filter((c) => c.decision === 'QUARANTINE').length,
    };
  };

  function renderAirlock() {
    const list = allCases.filter((c) => (st.vFilter === 'ALL' || c.decision === st.vFilter) && (st.cFilter === 'ALL' || c.category === st.cFilter));
    const sel = list.find((c) => c.case_id === st.selId) || list[0] || allCases[0];
    st.selId = sel.case_id;
    const sum = data.airlock_summary;
    const counts = { ALL: allCases.length, ADMIT: sum.admitted_count, ABSTAIN: sum.abstained_count, QUARANTINE: sum.quarantined_count };
    const cats = ['ALL', ...new Set(allCases.map((c) => c.category))];

    const built = buildAirlockSchematic(st.sbRes || sel, tally());
    cancelAnim();
    cancelAnim = animateCapsuleAlongRoute(built.routePathEl, built.capsuleGroup, st.timer ? 680 : 880);

    const stagePanel = h(
      'div',
      { class: st.cinema ? 'aa-panel aa-cinema' : 'aa-panel' },
      h(
        'div',
        { class: 'aa-toolbar' },
        btn(st.timer ? `Pause barrage (${st.sweepIdx + 1}/${allCases.length})` : 'Fire 20-claim barrage', null, () => (st.timer ? (stopSweep(), render()) : startBarrage()), 'aa-btn aa-btn-primary'),
        btn('Step next claim', null, () => {
          stopSweep(); st.sbRes = null; st.tampered = false;
          st.selId = allCases[(allCases.findIndex((c) => c.case_id === st.selId) + 1) % allCases.length].case_id;
          render();
        }),
        btn(st.cinema ? 'Standard view' : 'Cinema stage', st.cinema, () => { st.cinema = !st.cinema; render(); }),
        h('span', { class: 'aa-note' }, st.sbRes ? 'Tracing live browser sandbox packet.' : `Tracing ${sel.case_id} (${sel.decision}) along conduit rail.`)
      ),
      h('div', { class: 'aa-svg-wrap' }, built.svg)
    );

    const bar = h(
      'div',
      { class: 'aa-toolbar' },
      ...['ALL', 'ADMIT', 'ABSTAIN', 'QUARANTINE'].map((v) =>
        btn(`${v === 'ALL' ? 'All' : v[0] + v.slice(1).toLowerCase()} (${counts[v]})`, st.vFilter === v, () => { stopSweep(); st.sbRes = null; st.tampered = false; st.vFilter = v; render(); })
      ),
      h(
        'select',
        { class: 'aa-select', 'aria-label': 'Filter by adversarial category', value: st.cFilter, on: { change: (e) => { stopSweep(); st.sbRes = null; st.cFilter = e.target.value; render(); } } },
        ...cats.map((c) => h('option', { value: c, selected: st.cFilter === c }, c === 'ALL' ? 'All categories' : (CATS[c] || c)))
      )
    );

    const rows = h(
      'div',
      { class: 'aa-list', role: 'group', 'aria-label': 'Adversarial airlock cases' },
      ...list.map((c) => {
        const k = dc(c.decision);
        return h(
          'button',
          { type: 'button', class: `aa-row aa-row-${k}`, 'aria-pressed': String(c.case_id === sel.case_id && !st.sbRes), on: { click: () => { stopSweep(); st.sbRes = null; st.tampered = false; st.selId = c.case_id; render(); } } },
          h('div', { class: 'aa-row-top' }, h('span', { class: 'aa-mono' }, c.case_id), h('span', { class: `aa-badge aa-b-${k}` }, c.decision)),
          h('div', null, c.statement)
        );
      })
    );

    const sealBox = sel.cas_sha256
      ? h(
          'div',
          { class: 'aa-seal-row' },
          buildCasSealSvg(sel.cas_sha256, st.tampered),
          h(
            'div',
            { class: 'aa-seal-info' },
            h('div', { class: 'aa-row-top' }, h('strong', null, 'Deterministic SHA-256 CAS Seal'), h('span', { class: `aa-badge ${st.tampered ? 'aa-b-quarantine' : 'aa-b-admit'}` }, st.tampered ? 'CORRUPTION DETECTED' : 'REOPEN VERIFIED')),
            h('div', { class: 'aa-mono aa-hash' }, sel.cas_sha256),
            h('div', { class: 'aa-toolbar' }, btn(st.tampered ? 'Restore original byte' : 'Tamper 1 byte (test CAS)', st.tampered, () => { st.tampered = !st.tampered; render(); }))
          )
        )
      : null;

    const metaPairs = [
      ['Verdict reason', sel.reason],
      ['Primary URI', h('a', { class: 'aa-link aa-mono', href: sel.source_uri, target: '_blank', rel: 'noopener noreferrer' }, sel.source_uri)],
      ['Claim truth', `${sel.claim_truth} (verifier: ${sel.verifier})`],
      ['Valid at', sel.submitted_valid_at],
    ];
    if (sel.supersession_mechanism) metaPairs.push(['Supersession rule', sel.supersession_mechanism]);

    const supBtns = (sel.superseded_record_ids || []).map((sid) =>
      btn(`Inspect superseded ${sid}`, null, () => { stopSweep(); Object.assign(st, { sbRes: null, tampered: false, vFilter: 'ALL', cFilter: 'ALL', selId: sid }); render(); }, 'aa-btn aa-mono')
    );

    const detail = h(
      'div',
      { class: 'aa-panel' },
      h('div', { class: 'aa-row-top' }, h('h2', { class: 'aa-h3 aa-mono' }, `${sel.case_id} (${CATS[sel.category] || sel.category})`), h('span', { class: `aa-badge aa-b-${dc(sel.decision)}` }, sel.decision)),
      h('div', { class: 'aa-stages' }, ...Object.entries(sel.stage_trace || {}).map(([k, v]) => h('div', { class: `aa-stage ${sc(v)}` }, h('div', { class: 'aa-stage-k' }, STAGES[k] || k), h('div', { class: 'aa-stage-v' }, v)))),
      sealBox,
      h('strong', null, 'Submitted claim'), h('p', null, sel.statement),
      h('strong', null, 'Primary verbatim quote'), h('blockquote', { class: 'aa-quote' }, sel.verbatim_quote),
      h('dl', { class: 'aa-meta' }, ...metaPairs.flatMap(([k, v]) => [h('dt', null, k), h('dd', { class: k === 'Verdict reason' ? null : 'aa-mono' }, v)])),
      supBtns.length ? h('div', { class: 'aa-toolbar' }, ...supBtns) : null
    );

    return h('section', { role: 'tabpanel' }, stagePanel, buildSandboxPanel(h, btn, dc, st, stopSweep, render), bar, h('div', { class: 'aa-grid' }, rows, detail));
  }

  function renderTimeline() {
    const bt = data.bitemporal_time_travel;
    const snaps = bt.snapshots;
    const snap = snaps[st.snapIdx] || snaps[0];
    const supBy = Object.fromEntries((bt.supersedes_edges || []).map((e) => [e.target_id, e.source_id]));
    const fts = bt.fts_search_diffs[st.ftsIdx] || bt.fts_search_diffs[0];
    const afterFlip = snap.as_of >= '2026-11-15';
    const hits = st.brokenAppend && afterFlip ? [...fts.as_of_2026_12, ...fts.as_of_2026_06] : (afterFlip ? fts.as_of_2026_12 : fts.as_of_2026_06);
    const fix = data.airlock_summary.oversupersession_bug_fix;

    return h(
      'section',
      { role: 'tabpanel' },
      h(
        'div',
        { class: 'aa-panel' },
        h(
          'div',
          { class: 'aa-row-top' },
          h('h2', { class: 'aa-h3' }, `Point-in-time query_as_of("${snap.as_of}")`),
          h('div', { class: 'aa-toolbar' }, btn(st.brokenAppend ? 'Showing: Broken Append-Only (7%)' : 'Compare: Broken Append-Only', st.brokenAppend, () => { st.brokenAppend = !st.brokenAppend; render(); }), h('span', { class: `aa-badge ${st.brokenAppend && afterFlip ? 'aa-b-quarantine' : 'aa-b-admit'}` }, st.brokenAppend && afterFlip ? '10 colliding / 0 closed' : `${snap.active_record_ids.length} active / ${snap.superseded_record_ids.length} superseded`))
        ),
        h('div', { class: 'aa-svg-wrap' }, buildTimelineSvg(snaps, bt.supersedes_edges, st.snapIdx, st.brokenAppend)),
        h('input', { type: 'range', class: 'aa-range', min: 0, max: snaps.length - 1, step: 1, value: st.snapIdx, 'aria-label': 'Select bi-temporal snapshot date', on: { input: (e) => { st.snapIdx = Number(e.target.value); render(); } } }),
        h('div', { class: 'aa-toolbar' }, ...snaps.map((s, i) => btn(s.as_of, i === st.snapIdx, () => { st.snapIdx = i; render(); }, 'aa-btn aa-mono')))
      ),
      h(
        'div',
        { class: 'aa-grid-2' },
        h(
          'div',
          { class: 'aa-panel' },
          h('h3', { class: 'aa-h3' }, `Active records on ${snap.as_of}`),
          ...snap.active_records.map((r) => card(r.record_id, `valid_at ${r.valid_at}`, 'aa-b-admit', r.statement)),
          snap.superseded_record_ids.length
            ? [h('h3', { class: 'aa-h3' }, st.brokenAppend ? 'Unclosed stale rows colliding in append-only DB' : 'Superseded tombstones (excluded from active FTS5)'), ...snap.superseded_record_ids.map((sid) => card(sid, st.brokenAppend ? 'CONFLICT LEAK' : `superseded by ${supBy[sid] || 'newer'}`, st.brokenAppend ? 'aa-b-quarantine' : 'aa-b-muted', caseById[sid]?.statement || sid, st.brokenAppend ? 'aa-card aa-row-quarantine' : 'aa-card aa-card-old', !st.brokenAppend))]
            : h('p', { class: 'aa-note' }, 'No records superseded yet; slide to 2026-11-15 or 2026-12-01 to inspect supersession.')
        ),
        h(
          'div',
          { class: 'aa-panel' },
          h('h3', { class: 'aa-h3' }, 'Active-only FTS5 search diff'),
          h('div', { class: 'aa-toolbar' }, ...bt.fts_search_diffs.map((d, i) => btn(d.query, i === st.ftsIdx, () => { st.ftsIdx = i; render(); }))),
          h('p', { class: 'aa-note' }, `FTS5 query "${fts.query}" as of ${snap.as_of} (stale pollution: ${st.brokenAppend && afterFlip ? '1 STALE CONFLICT RETURNED!' : '0 stale rows'}).`),
          ...hits.map((x) => card(x.record_id, st.brokenAppend && x.record_id.startsWith('AUTH-') ? 'STALE LEAK' : x.epistemic_state, st.brokenAppend && x.record_id.startsWith('AUTH-') ? 'aa-b-quarantine' : 'aa-b-admit', x.summary, st.brokenAppend && x.record_id.startsWith('AUTH-') ? 'aa-card aa-row-quarantine' : 'aa-card aa-card-active')),
          h('div', { class: 'aa-card' }, h('strong', null, 'Over-supersession regression fix receipt'), h('p', { class: 'aa-note' }, `Before: ${fix.before_fix_false_supersessions}. After: ${fix.after_fix_false_supersessions}. ${fix.fix_rule}`))
        )
      )
    );
  }

  function renderNad() {
    const nad = data.paired_nad_benchmark;
    const agg = nad.aggregate;
    const charts = h(
      'div',
      { class: 'aa-grid-2' },
      h('div', { class: 'aa-panel' }, h('h2', { class: 'aa-h3' }, 'Paired NAD Lift Slopegraph (5 Tasks)'), h('div', { class: 'aa-svg-wrap' }, buildNadSlopegraphSvg(nad))),
      h('div', { class: 'aa-panel' }, h('h2', { class: 'aa-h3' }, '160-Token GBNF Budget Wall (qwen3:4b 0/6)'), h('div', { class: 'aa-svg-wrap' }, buildTokenWallSvg(nad)))
    );
    const bar = h(
      'div',
      { class: 'aa-toolbar' },
      btn(`Bare LLM (${agg.bare_mean_score.toFixed(3)}) vs GEPA Answer-MoE (${agg.gepa_ratchet_moe_mean_score.toFixed(3)})`, st.nadMode === 'gepa', () => { st.nadMode = 'gepa'; render(); }),
      btn('Local GBNF benchmark & qwen3:4b 0/6 failure', st.nadMode === 'models', () => { st.nadMode = 'models'; render(); })
    );

    if (st.nadMode === 'models') {
      const bm = nad.local_gbnf_extraction_benchmark;
      const neg = bm.models.find((m) => m.negative_finding);
      return h(
        'section',
        { role: 'tabpanel' },
        charts,
        bar,
        h(
          'div',
          { class: 'aa-panel' },
          h('h3', { class: 'aa-h3' }, `${bm.task} (${bm.measured_date})`),
          h(
            'div',
            { class: 'aa-table-wrap' },
            h(
              'table',
              { class: 'aa-table' },
              h('thead', null, h('tr', null, ...['Model', 'License', 'Schema', 'Accuracy', 'Load', 'Peak VRAM'].map((x) => h('th', null, x)))),
              h('tbody', null, ...bm.models.map((m) => h('tr', null, h('td', { class: 'aa-mono' }, m.model), h('td', null, m.license), h('td', { class: 'aa-mono' }, m.schema_valid), h('td', null, h('span', { class: `aa-badge ${m.accuracy_pct === 100 ? 'aa-b-admit' : 'aa-b-quarantine'}` }, `${m.accuracy} (${m.accuracy_pct}%)`)), h('td', { class: 'aa-mono' }, `${m.load_seconds}s`), h('td', { class: 'aa-mono' }, `${m.peak_vram_mb} MB`))))
            )
          ),
          neg ? h('blockquote', { class: 'aa-quote' }, `Negative finding (${neg.model}): ${neg.negative_finding}`) : null
        )
      );
    }

    return h(
      'section',
      { role: 'tabpanel' },
      charts,
      bar,
      h(
        'div',
        { class: 'aa-panel' },
        h('h3', { class: 'aa-h3' }, `Paired Next-Attempt Decision Delta (${nad.measured_date}, ${agg.positive_lift_tasks} positive)`),
        h('p', { class: 'aa-note' }, `Baseline: ${nad.baseline_model}. Initial MoE: ${agg.initial_moe_mean_score.toFixed(3)} (+${agg.initial_nad_delta.toFixed(3)}). GEPA ratchet: ${agg.gepa_ratchet_moe_mean_score.toFixed(3)} (+${agg.gepa_ratchet_nad_delta.toFixed(3)}).`),
        ...nad.tasks.map((t) =>
          h(
            'div',
            { class: 'aa-card aa-card-active' },
            h('div', { class: 'aa-row-top' }, h('span', { class: 'aa-mono' }, t.task_id), h('span', { class: 'aa-badge aa-b-admit' }, `+${t.nad_delta.toFixed(2)} lift (${t.moe_elapsed_ms} ms, ${t.moe_tokens} tok)`)),
            h('div', null, t.question),
            h('div', { class: 'aa-bar-row' }, h('span', null, 'Bare qwen2.5:3b'), h('progress', { class: 'aa-prog aa-prog-bare', value: t.bare_score, max: 1, 'aria-label': `${t.task_id} bare score` }), h('span', { class: 'aa-mono' }, t.bare_score.toFixed(2))),
            h('div', { class: 'aa-bar-row' }, h('span', null, 'Answer-MoE'), h('progress', { class: 'aa-prog', value: t.moe_score, max: 1, 'aria-label': `${t.task_id} Answer-MoE score` }), h('span', { class: 'aa-mono' }, t.moe_score.toFixed(2))),
            h('p', { class: 'aa-note' }, t.gepa_reflection_note)
          )
        )
      )
    );
  }

  function render() {
    const sum = data.airlock_summary;
    const agg = data.paired_nad_benchmark.aggregate;
    const stats = h(
      'div',
      { class: 'aa-stats' },
      ...[
        ['Adversarial airlock exam', `${sum.total_cases}/20 verified`],
        ['Decorative / SEO admitted', `${Math.round(sum.decorative_or_seo_admission_rate * 100)}% (0/5)`],
        ['Paired NAD lift', `${agg.bare_mean_score.toFixed(3)} to ${agg.gepa_ratchet_moe_mean_score.toFixed(3)}`],
        ['Epistemic charter', 'not_assessed'],
      ].map(([k, v]) => h('div', { class: 'aa-stat' }, h('div', { class: 'aa-stat-k' }, k), h('div', { class: 'aa-stat-v' }, v)))
    );
    const tabs = h(
      'div',
      { class: 'aa-tabs', role: 'tablist', 'aria-label': 'Answer Airlock Explorer views' },
      ...[['airlock', '1. Adversarial Airlock (20)'], ['timeline', '2. Bi-Temporal Time Travel'], ['nad', '3. Paired NAD & Negative Findings']].map(([id, lbl]) =>
        h('button', { type: 'button', role: 'tab', class: 'aa-btn', 'aria-selected': String(st.tab === id), on: { click: () => { stopSweep(); cancelAnim(); st.tab = id; render(); } } }, lbl)
      )
    );
    rootEl.replaceChildren(stats, tabs, st.tab === 'airlock' ? renderAirlock() : st.tab === 'timeline' ? renderTimeline() : renderNad());
  }

  render();
  return { render, state: st, data, stopSweep: () => { stopSweep(); cancelAnim(); } };
}

if (typeof document !== 'undefined') {
  const autoEl = document.querySelector('[data-answer-airlock-root]:not([data-lazy="true"])');
  if (autoEl) mountAnswerAirlock(autoEl);
  const tb = document.querySelector('[data-aa-theme-toggle]');
  if (tb) {
    tb.addEventListener('click', () => {
      const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', next);
      tb.setAttribute('aria-pressed', String(next === 'dark'));
    });
  }
}
