/**
 * Deterministic Stage 1-2 browser airlock sandbox (TABU-MOE-05 URI firewall + Claimify ambiguity guard).
 * Strict CSP: zero inline styles, zero innerHTML, zero external network calls.
 */

const SEO_BLOCKED = new Set([
  'medium.com', 'towardsdatascience.com', 'geeksforgeeks.org', 'w3schools.com',
  'analyticsvidhya.com', 'dev.to', 'hackernoon.com', 'kdnuggets.com',
  'toolify.ai', 'theresanaiforthat.com', 'aitoolsdirectory.com',
]);
const AMB_LEAD_RE = /^\s*(?:it|its|they|their|them|our|this|that|these|those|he|she|we|the\s+(?:method|approach|system|model|paper|tool|framework|algorithm|authors?))\b/i;
const SPEC_RE = /\b(?:maybe|perhaps|might\s+probably|we\s+think|could\s+possibly|rumored\s+to|unconfirmed)\b/i;
const ANAPHOR_RE = /\b(?:the\s+former|the\s+latter|that\s+approach|this\s+method|it\s+also)\b/i;

export const SANDBOX_PRESETS = [
  {
    label: 'SEO blog trap',
    uri: 'https://medium.com/ai-digest/rag-benchmark-2026',
    statement: 'Vector RAG beats SQLite FTS5 by 5x on every query.',
    quote: 'Vector RAG beats SQLite FTS5 by 5x according to this blog.',
  },
  {
    label: 'Dangling pronoun',
    uri: 'https://arxiv.org/abs/2502.10855',
    statement: 'It cuts latency by 45% compared to the former approach.',
    quote: 'Table 2 reports a 45% latency reduction over the baseline.',
  },
  {
    label: 'Speculative prose',
    uri: 'https://github.com/getzep/graphiti',
    statement: 'Maybe Graphiti eliminates all stale memory bugs.',
    quote: 'Graphiti tracks four timestamps per edge to model validity.',
  },
  {
    label: 'Grounded arXiv claim',
    uri: 'https://arxiv.org/abs/2512.12818',
    statement: 'Hindsight organizes memory into World, Experience, Opinion, and Observation networks.',
    quote: 'Hindsight partitions memory across four logical networks: World, Experience, Opinion, and Observation.',
  },
];

export function evaluateSandboxClaim(uriRaw, stmtRaw, quoteRaw) {
  const uri = String(uriRaw || '').trim();
  const stmt = String(stmtRaw || '').trim().replace(/\s+/g, ' ');
  const quote = String(quoteRaw || '').trim();

  let host = '';
  let uriOk = false;
  if (/^https?:\/\//i.test(uri)) {
    try {
      host = new URL(uri).hostname.toLowerCase().replace(/^www\./, '');
      uriOk = !SEO_BLOCKED.has(host);
    } catch {
      uriOk = false;
    }
  } else if (/^(?:local|zim|cas):\/\//i.test(uri)) {
    uriOk = true;
  }

  if (!uriOk) {
    const why = host && SEO_BLOCKED.has(host)
      ? `SEO/aggregator domain blocked by TABU-MOE-05: ${host}`
      : 'Primary canonical URI required (https://, local://, or cas://).';
    return {
      case_id: 'SANDBOX',
      decision: 'QUARANTINE',
      reason: why,
      stage_trace: { uri_gate: 'BLOCKED (TABU-MOE-05)', claimify_gate: 'SKIPPED', entailment_gate: 'SKIPPED', cas_archive: 'SKIPPED', bitemporal_write: 'QUARANTINED' },
      superseded_record_ids: [],
    };
  }
  if (quote.length < 12) {
    return {
      case_id: 'SANDBOX',
      decision: 'QUARANTINE',
      reason: 'Missing or too-short verbatim primary quote (< 12 chars).',
      stage_trace: { uri_gate: 'BLOCKED (NO QUOTE)', claimify_gate: 'SKIPPED', entailment_gate: 'SKIPPED', cas_archive: 'SKIPPED', bitemporal_write: 'QUARANTINED' },
      superseded_record_ids: [],
    };
  }
  if (stmt.length < 12 || SPEC_RE.test(stmt) || AMB_LEAD_RE.test(stmt) || ANAPHOR_RE.test(stmt)) {
    const why = SPEC_RE.test(stmt)
      ? 'Claimify Stage 1 abstention: speculative hedge prose detected.'
      : 'Claimify Stage 2 abstention: unresolved pronoun or vague subject reference.';
    return {
      case_id: 'SANDBOX',
      decision: 'ABSTAIN',
      reason: why,
      stage_trace: { uri_gate: 'PASS', claimify_gate: 'ABSTAINED', entailment_gate: 'SKIPPED', cas_archive: 'SKIPPED', bitemporal_write: 'ABSTAINED' },
      superseded_record_ids: [],
    };
  }
  return {
    case_id: 'SANDBOX',
    decision: 'PENDING_GPU',
    reason: 'Passed browser Stages 1-2 (primary URI + atomic Claimify check). Stage 3 requires local bespoke-minicheck:7b GPU entailment before CAS archival.',
    stage_trace: { uri_gate: 'PASS', claimify_gate: 'PASS', entailment_gate: 'AWAITING LOCAL GPU', cas_archive: 'GATED', bitemporal_write: 'GATED' },
    superseded_record_ids: [],
  };
}

export function buildSandboxPanel(h, btn, dc, st, stopSweep, render) {
  const run = () => {
    stopSweep();
    st.sbRes = evaluateSandboxClaim(st.sbUri, st.sbStmt, st.sbQuote);
    st.sbOpen = true;
    render();
  };
  return h(
    'details',
    { class: 'aa-details', open: st.sbOpen, on: { toggle: (e) => { st.sbOpen = Boolean(e.target.open); } } },
    h('summary', { class: 'aa-summary' }, 'Try your own claim against Stages 1-2 live (in-browser deterministic firewall)'),
    h('div', { class: 'aa-toolbar' }, ...SANDBOX_PRESETS.map((p) => btn(p.label, null, () => { st.sbUri = p.uri; st.sbStmt = p.statement; st.sbQuote = p.quote; run(); }))),
    h(
      'div',
      { class: 'aa-form-grid' },
      ...[['Primary URI', 'sbUri', 'aa-input aa-mono'], ['Candidate claim', 'sbStmt', 'aa-input'], ['Verbatim primary quote', 'sbQuote', 'aa-input']].map(([lbl, k, cls]) =>
        h('label', { class: 'aa-label' }, lbl, h('input', { type: 'text', class: cls, value: st[k], on: { input: (e) => { st[k] = e.target.value; } } }))
      )
    ),
    h(
      'div',
      { class: 'aa-toolbar' },
      btn('Run through Airlock Stages 1-2', null, run, 'aa-btn aa-btn-primary'),
      st.sbRes ? btn('Return to 20-case exam', null, () => { st.sbRes = null; render(); }) : null,
      st.sbRes ? h('span', { class: `aa-badge aa-b-${dc(st.sbRes.decision)}` }, `${st.sbRes.decision}: ${st.sbRes.reason}`) : null
    )
  );
}
