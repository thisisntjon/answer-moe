/**
 * Secondary kinetic architectural SVGs for /sim/answer-airlock/:
 *   1. Deterministic 64-hex SHA-256 Vector Fingerprint Seal (+ interactive 1-byte Tamper alarm)
 *   2. Bi-Temporal Time-Fracture Scrubber (+ Broken Append-Only Memory comparison mode)
 *   3. Paired NAD Animated Slopegraph (3 axes: Bare -> Initial -> GEPA Ratchet)
 *   4. 160-Token GBNF Budget Tape visualizing the qwen3:4b 0/6 thinking-wall failure
 */

const NS = 'http://www.w3.org/2000/svg';

function el(tag, attrs, ...kids) {
  const n = document.createElementNS(NS, tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== null && v !== undefined && v !== false) n.setAttribute(k, String(v));
    }
  }
  for (const c of kids.flat()) {
    if (c !== null && c !== undefined && c !== false) {
      n.appendChild(typeof c === 'string' || typeof c === 'number' ? document.createTextNode(String(c)) : c);
    }
  }
  return n;
}

/**
 * Unique concentric geometric SHA-256 vector seal derived directly from the 64 hex nibbles.
 * Flipping `tampered = true` cracks segment 7 crimson and fires byte-corruption geometry!
 */
export function buildCasSealSvg(shaHex, tampered = false) {
  const hex = String(shaHex || '').padEnd(64, '0').slice(0, 64);
  const cx = 64;
  const cy = 64;
  const spokes = [];

  for (let i = 0; i < 32; i++) {
    const val = parseInt(hex[i * 2], 16) || 0;
    const angle = (i / 32) * Math.PI * 2 - Math.PI / 2;
    const rInner = 20 + (val % 4) * 3;
    const rOuter = 36 + (val % 5) * 4;
    const x1 = cx + Math.cos(angle) * rInner;
    const y1 = cy + Math.sin(angle) * rInner;
    const x2 = cx + Math.cos(angle) * rOuter;
    const y2 = cy + Math.sin(angle) * rOuter;
    const isFlipped = tampered && (i === 7 || i === 8);
    spokes.push(
      el('line', {
        x1: x1.toFixed(1),
        y1: y1.toFixed(1),
        x2: x2.toFixed(1),
        y2: y2.toFixed(1),
        class: isFlipped ? 'aa-seal-crack' : (val >= 8 ? 'aa-seal-spoke-hi' : 'aa-seal-spoke'),
      })
    );
  }

  const fracture = tampered
    ? el('path', { d: 'M 42 22 L 62 60 L 54 68 L 86 104', class: 'aa-seal-crack' })
    : null;

  return el(
    'svg',
    {
      viewBox: '0 0 128 128',
      class: 'aa-svg-seal',
      role: 'img',
      'aria-label': tampered ? 'Tampered SHA-256 seal showing byte corruption' : `Deterministic SHA-256 geometric seal for ${hex.slice(0, 12)}`,
    },
    el('circle', { cx, cy, r: 58, class: tampered ? 'aa-seal-outer aa-seal-bad' : 'aa-seal-outer aa-seal-spin' }),
    el('circle', { cx, cy, r: 50, class: 'aa-axis-grid' }),
    ...spokes,
    el('circle', { cx, cy, r: 17, class: tampered ? 'aa-box aa-box-fail' : 'aa-box aa-box-ok' }),
    el('text', { x: cx, y: cy + 3, 'text-anchor': 'middle', class: tampered ? 'aa-svg-micro aa-svg-fail' : 'aa-svg-micro aa-svg-ok' }, tampered ? 'FAIL' : 'SHA'),
    fracture
  );
}

/**
 * Bi-Temporal Time-Fracture Lifespan Diagram SVG (viewBox 0 0 960 284).
 * Supports comparing Bi-Temporal Supersession vs Broken Append-Only Memory (7% benchmark).
 */
export function buildTimelineSvg(snapshots, edges, snapIndex, brokenAppendOnly = false) {
  const dates = ['2026-03-01', '2026-06-01', '2026-09-01', '2026-11-15', '2026-12-01'];
  const xFor = { '2026-03-01': 174, '2026-06-01': 338, '2026-09-01': 518, '2026-11-15': 698, '2026-12-01': 866 };
  const activeDate = snapshots[snapIndex]?.as_of || '2026-06-01';
  const scrubX = xFor[activeDate] || 338;
  const afterFlip = activeDate >= '2026-11-15';

  const lanes = [
    { label: 'Kani backend', oldId: 'AUTH-01', newId: 'UPD-01' },
    { label: 'Spyrrow engine', oldId: 'AUTH-02', newId: 'UPD-02' },
    { label: 'Hindsight nets', oldId: 'AUTH-03', newId: 'UPD-03' },
    { label: 'Graphiti edges', oldId: 'AUTH-04', newId: 'UPD-04' },
    { label: 'MiniCheck size', oldId: 'AUTH-05', newId: 'UPD-05' },
  ];

  const axis = dates.map((d) =>
    el(
      'g',
      null,
      el('line', { x1: xFor[d], y1: 36, x2: xFor[d], y2: 242, class: 'aa-axis-grid' }),
      el('text', { x: xFor[d], y: 24, 'text-anchor': 'middle', class: d === activeDate ? 'aa-svg-mono aa-svg-accent' : 'aa-svg-k' }, d)
    )
  );

  const rows = lanes.map((ln, idx) => {
    const y = 60 + idx * 38;
    const oldEnd = brokenAppendOnly && afterFlip ? 912 : 694;
    const oldCls = brokenAppendOnly && afterFlip ? 'aa-bar-conflict' : (afterFlip ? 'aa-bar-sup' : 'aa-bar-act');
    const oldTxt = brokenAppendOnly && afterFlip
      ? `${ln.oldId} (STALE COLLISION!)`
      : `${ln.oldId} (${afterFlip ? 'SUPERSEDED' : 'ACTIVE'})`;

    return el(
      'g',
      null,
      el('text', { x: 14, y: y + 4, class: 'aa-svg-title' }, ln.label),
      el('rect', { x: 174, y: y - 11, width: oldEnd - 174, height: 22, rx: 2, class: oldCls }),
      !brokenAppendOnly && afterFlip ? el('line', { x1: 178, y1: y, x2: 688, y2: y, class: 'aa-strike aa-draw-strike' }) : null,
      el('text', { x: 184, y: y + 4, class: brokenAppendOnly && afterFlip ? 'aa-svg-mono aa-svg-fail' : (afterFlip ? 'aa-svg-k' : 'aa-svg-mono') }, oldTxt),
      // Curved supersedes handoff arc on clean bi-temporal mode
      !brokenAppendOnly && afterFlip
        ? el('path', { d: `M 714 ${y - 11} C 714 ${y - 23}, 678 ${y - 23}, 678 ${y - 11}`, class: 'aa-sup-arc aa-draw-arc' })
        : null,
      el('circle', { cx: 698, cy: y, r: 4.5, class: brokenAppendOnly && afterFlip ? 'aa-pkt aa-pkt-fail' : (afterFlip ? 'aa-pkt aa-pkt-ok' : 'aa-svg-dot') }),
      // New UPD bar
      el('rect', { x: 702, y: brokenAppendOnly && afterFlip ? y + 1 : y - 11, width: 210, height: brokenAppendOnly && afterFlip ? 12 : 22, rx: 2, class: afterFlip ? 'aa-bar-act' : 'aa-bar-fut' }),
      el('text', { x: 710, y: brokenAppendOnly && afterFlip ? y + 10 : y + 4, class: afterFlip ? 'aa-svg-mono' : 'aa-svg-k' }, `${ln.newId} (${afterFlip ? 'ACTIVE' : 'future'})`),
      // Live intersection glow ring on vertical laser line
      el('circle', { cx: scrubX, cy: y, r: 5, class: brokenAppendOnly && afterFlip ? 'aa-scan-ring-fail' : 'aa-scan-ring' })
    );
  });

  const scrubber = el(
    'g',
    null,
    el('line', { x1: scrubX, y1: 32, x2: scrubX, y2: 252, class: brokenAppendOnly && afterFlip ? 'aa-scrub-fail' : 'aa-scrub' }),
    el('rect', { x: scrubX - 64, y: 252, width: 128, height: 22, rx: 2, class: 'aa-pill-svg' }),
    el('text', { x: scrubX, y: 267, 'text-anchor': 'middle', class: brokenAppendOnly && afterFlip ? 'aa-svg-mono aa-svg-fail' : 'aa-svg-mono aa-svg-accent' }, `as_of ${activeDate}`)
  );

  return el(
    'svg',
    {
      viewBox: '0 0 960 284',
      class: 'aa-svg-stage',
      role: 'img',
      'aria-label': `Bi-temporal lifespan diagram at ${activeDate} (${brokenAppendOnly ? 'broken append-only mode' : 'bi-temporal supersession mode'})`,
    },
    ...axis,
    ...rows,
    scrubber
  );
}

/**
 * Animated Paired NAD Slopegraph (Bare 0.375 -> GEPA Ratchet 0.913 across 5 tasks).
 */
export function buildNadSlopegraphSvg(nad) {
  const x0 = 92;
  const x1 = 338;
  const yOf = (sc) => Math.round(202 - sc * 158);

  const guides = [0, 0.25, 0.5, 0.75, 1.0].map((v) =>
    el(
      'g',
      null,
      el('line', { x1: x0, y1: yOf(v), x2: x1, y2: yOf(v), class: 'aa-axis-grid' }),
      el('text', { x: x0 - 10, y: yOf(v) + 4, 'text-anchor': 'end', class: 'aa-svg-k' }, v.toFixed(2))
    )
  );

  const lines = (nad.tasks || []).map((t) => {
    const y0 = yOf(t.bare_score);
    const y1 = yOf(t.moe_score);
    return el(
      'g',
      null,
      el('line', { x1: x0, y1: y0, x2: x1, y2: y1, class: 'aa-slope-line aa-draw-slope' }),
      el('circle', { cx: x0, cy: y0, r: 4, class: 'aa-dot-bare' }),
      el('circle', { cx: x1, cy: y1, r: 4.5, class: 'aa-pkt aa-pkt-ok' })
    );
  });

  const byY = new Map();
  for (const t of nad.tasks || []) {
    const y1 = yOf(t.moe_score);
    if (!byY.has(y1)) byY.set(y1, { ids: [], sc: t.moe_score });
    byY.get(y1).ids.push(t.task_id.slice(0, 6));
  }
  const labels = [...byY.entries()].map(([y1, g]) => {
    const tag = g.ids.length > 2 ? `${g.ids[0]}..${g.ids[g.ids.length - 1].slice(-2)}` : g.ids.join(', ');
    return el('text', { x: x1 + 10, y: y1 + 4, class: 'aa-svg-k' }, `${tag} (${g.sc.toFixed(2)})`);
  });

  const agg = nad.aggregate;
  return el(
    'svg',
    { viewBox: '0 0 460 228', class: 'aa-svg-chart', role: 'img', 'aria-label': 'Paired NAD slopegraph showing lift from 0.375 to 0.913 across 5 tasks' },
    ...guides,
    ...lines,
    ...labels,
    el('line', { x1: x0, y1: yOf(agg.bare_mean_score), x2: x1, y2: yOf(agg.gepa_ratchet_moe_mean_score), class: 'aa-slope-mean aa-draw-slope' }),
    el('text', { x: x0, y: 24, 'text-anchor': 'middle', class: 'aa-svg-title' }, `Bare (${agg.bare_mean_score.toFixed(3)})`),
    el('text', { x: x1, y: 24, 'text-anchor': 'middle', class: 'aa-svg-title aa-svg-accent' }, `Answer-MoE (${agg.gepa_ratchet_moe_mean_score.toFixed(3)})`),
    el('text', { x: 215, y: 222, 'text-anchor': 'middle', class: 'aa-svg-micro aa-svg-accent' }, `Mean lift: +${agg.gepa_ratchet_nad_delta.toFixed(3)} (+143.5% relative, 5/5 positive)`)
  );
}

/**
 * Animated 160-Token Budget Tape visualizing why qwen3:4b failed 0/6 on strict GBNF JSON.
 */
export function buildTokenWallSvg(nad) {
  const models = nad.local_gbnf_extraction_benchmark?.models || [];
  const startX = 148;
  const wallX = 392;
  const trackW = wallX - startX; // 244px = 160 tokens

  const tracks = [
    { name: 'qwen2.5:3b', meta: '6/6 | 1.55s | 3.1 GB', tokUsed: 48, mode: 'ok', y: 64 },
    { name: 'qwen2.5-coder:7b', meta: '6/6 | 10.8s | 5.5 GB', tokUsed: 54, mode: 'ok', y: 114 },
    { name: 'qwen3:4b', meta: '0/6 | 5.93s | 3.9 GB', tokUsed: 160, mode: 'fail', y: 164 },
  ];

  const rows = tracks.map((t) => {
    const w = Math.round((t.tokUsed / 160) * trackW);
    const cells = [];
    const nCells = t.mode === 'fail' ? 20 : Math.round((t.tokUsed / 160) * 20);
    for (let i = 0; i < nCells; i++) {
      cells.push(
        el('rect', {
          x: startX + 3 + i * 12,
          y: t.y - 9,
          width: 9,
          height: 18,
          rx: 1,
          class: t.mode === 'fail' ? 'aa-tok-think' : 'aa-tok-json',
        })
      );
    }
    return el(
      'g',
      null,
      el('text', { x: 10, y: t.y - 2, class: t.mode === 'fail' ? 'aa-svg-mono aa-svg-fail' : 'aa-svg-mono' }, t.name),
      el('text', { x: 10, y: t.y + 12, class: 'aa-svg-micro' }, t.meta),
      el('rect', { x: startX, y: t.y - 12, width: trackW, height: 24, rx: 2, class: 'aa-viewport' }),
      ...cells,
      t.mode === 'ok'
        ? el('text', { x: startX + w + 8, y: t.y + 3, class: 'aa-svg-micro aa-svg-ok' }, 'Valid JSON')
        : el('text', { x: startX, y: t.y + 24, class: 'aa-svg-micro aa-svg-fail' }, '160/160 <think> reasoning tokens -> 0 JSON emitted')
    );
  });

  // Crimson hatched max_tokens=160 wall
  const wall = el(
    'g',
    null,
    el('rect', { x: wallX, y: 42, width: 10, height: 146, rx: 1, class: 'aa-tok-wall' }),
    el('text', { x: wallX + 5, y: 35, 'text-anchor': 'middle', class: 'aa-svg-micro aa-svg-fail' }, '160 cap'),
    el('text', { x: wallX + 16, y: 168, class: 'aa-svg-mono aa-svg-fail' }, '0/6')
  );

  return el(
    'svg',
    { viewBox: '0 0 460 228', class: 'aa-svg-chart', role: 'img', 'aria-label': '160-token GBNF budget tape showing qwen2.5:3b and qwen2.5-coder:7b passing 6 of 6 while qwen3:4b hits the 160 token wall inside thinking tokens' },
    el('text', { x: 10, y: 21, class: 'aa-svg-title' }, '160-Token GBNF Budget Tape (Why qwen3:4b Scored 0/6)'),
    ...rows,
    wall,
    el('text', { x: 10, y: 218, class: 'aa-svg-micro' }, `12 GB GPU (${models[0]?.load_seconds ? '2026-12-11' : ''}): Qwen3-4B-Thinking-2507 exhausted budget in <think>.`)
  );
}
