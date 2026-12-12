/**
 * Kinetic 5-Chamber Architectural Airlock Cutaway & Continuous Packet Animator.
 * Pure SVG DOM + CSS keyframes + rAF getPointAtLength() motion (strict CSP, zero inline styles).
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

function chamberState(val) {
  const v = String(val || '');
  if (/^(PASS|ENTAILED|VERIFIED|ADMITTED)/.test(v)) return 'ok';
  if (/^(ABSTAINED|AWAITING)/.test(v)) return 'warn';
  if (/^(BLOCKED|REJECTED|QUARANTINED)/.test(v)) return 'fail';
  return 'idle';
}

function routePathForCase(c) {
  const tr = c?.stage_trace || {};
  const s0 = chamberState(tr.uri_gate);
  const s1 = chamberState(tr.claimify_gate);
  const s2 = chamberState(tr.entailment_gate);
  if (s0 === 'fail') {
    return {
      stopIdx: 0, exit: 'quarantine', vramGb: 0.85, vramLabel: '0.85 GB idle (0 GPU calls)',
      d: 'M 152 174 L 256 174 L 256 266 Q 256 286 276 286 L 348 286 Q 364 286 364 300',
    };
  }
  if (s1 === 'warn') {
    return {
      stopIdx: 1, exit: 'abstain', vramGb: 0.85, vramLabel: '0.85 GB idle (Claimify CPU guard)',
      d: 'M 152 174 L 410 174 L 410 256 Q 410 272 426 272 L 568 272 Q 584 272 584 300',
    };
  }
  if (s2 === 'fail') {
    return {
      stopIdx: 2, exit: 'quarantine', vramGb: 5.96, vramLabel: '5.96 GB MiniCheck-7B -> 0.85 GB (0 leak)',
      d: 'M 152 174 L 568 174 L 568 266 Q 568 286 548 286 L 408 286 Q 392 286 392 300',
    };
  }
  if (c?.decision === 'PENDING_GPU') {
    return {
      stopIdx: 2, exit: 'pending', vramGb: 3.13, vramLabel: 'Awaiting local MiniCheck-7B GPU lease',
      d: 'M 152 174 L 568 174',
    };
  }
  return {
    stopIdx: 4, exit: 'admit', vramGb: 5.96, vramLabel: '5.96 GB MiniCheck-7B -> 0.85 GB (0 leak)',
    d: 'M 152 174 L 906 174 L 906 278 L 876 300',
  };
}

function buildIntakeManifold() {
  const localY = [108, 124, 140, 156];
  const scoutY = [192, 208, 224, 240, 256];
  const localNames = ['TheLibrary', 'rsi_db', 'Fort Knox', 'Living DB'];
  const scoutNames = ['Ai2 Asta', 'GitHub', 'People', 'Combinator', 'Skeptic'];
  const pipes = [];

  localY.forEach((y, i) => {
    pipes.push(
      el('text', { x: 16, y: y + 3, class: 'aa-svg-micro' }, localNames[i]),
      el('path', { d: `M 74 ${y} C 102 ${y}, 110 174, 134 174`, class: 'aa-pipe aa-pipe-local' })
    );
  });
  scoutY.forEach((y, i) => {
    pipes.push(
      el('text', { x: 16, y: y + 3, class: 'aa-svg-micro' }, scoutNames[i]),
      el('path', { d: `M 74 ${y} C 102 ${y}, 110 174, 134 174`, class: 'aa-pipe aa-pipe-scout' })
    );
  });

  // Single-writer mechanical airlock funnel valve (TABU-MOE-01)
  const valve = el(
    'g',
    null,
    el('rect', { x: 132, y: 146, width: 32, height: 56, rx: 3, class: 'aa-valve-body' }),
    el('rect', { x: 142, y: 150, width: 12, height: 14, rx: 1, class: 'aa-valve-piston aa-piston-top' }),
    el('rect', { x: 142, y: 184, width: 12, height: 14, rx: 1, class: 'aa-valve-piston aa-piston-bot' }),
    el('text', { x: 148, y: 138, 'text-anchor': 'middle', class: 'aa-svg-micro aa-svg-accent' }, '1-Writer'),
    el('text', { x: 148, y: 215, 'text-anchor': 'middle', class: 'aa-svg-micro' }, 'LOCK')
  );

  return el(
    'g',
    null,
    el('text', { x: 16, y: 92, class: 'aa-svg-k aa-svg-accent' }, '4 Local (<50ms)'),
    el('text', { x: 16, y: 180, class: 'aa-svg-k' }, '5 Parallel Scouts'),
    ...pipes,
    valve
  );
}

function buildVramGauge(vramGb, vramLabel) {
  const maxW = 190;
  const fillW = Math.max(10, Math.round((vramGb / 12.28) * maxW));
  const ceilX = 486 + Math.round((11.6 / 12.28) * maxW);
  return el(
    'g',
    null,
    el('rect', { x: 476, y: 26, width: 220, height: 52, rx: 3, class: 'aa-box aa-box-idle' }),
    el('text', { x: 486, y: 40, class: 'aa-svg-micro' }, '12 GB GPU VRAM Lease (M3 Single-Owner)'),
    el('rect', { x: 486, y: 46, width: maxW, height: 12, rx: 2, class: 'aa-vram-track' }),
    el('rect', { x: 486, y: 46, width: fillW, height: 12, rx: 2, class: vramGb > 4 ? 'aa-vram-fill aa-vram-hot' : 'aa-vram-fill' }),
    el('line', { x1: ceilX, y1: 43, x2: ceilX, y2: 61, class: 'aa-vram-ceil' }),
    el('text', { x: 486, y: 71, class: 'aa-svg-micro aa-svg-mono' }, vramLabel)
  );
}

function buildChambers(st, activeCase) {
  const dec = activeCase?.decision || 'ADMIT';
  const hasSup = (activeCase?.superseded_record_ids || []).length > 0;
  const x = [194, 348, 502, 662, 816];

  // Chamber 1: URI Firewall with 5 vertical laser-sieve bars
  const c1Bars = [0, 1, 2, 3, 4].map((i) =>
    el('line', {
      x1: x[0] + 24 + i * 19,
      y1: 146,
      x2: x[0] + 24 + i * 19,
      y2: st[0] === 'fail' ? 204 : 164,
      class: st[0] === 'fail' ? 'aa-laser-shut' : 'aa-laser-open',
    })
  );
  const c1 = el(
    'g',
    null,
    el('rect', { x: x[0], y: 108, width: 124, height: 128, rx: 3, class: `aa-box aa-box-${st[0]}` }),
    el('rect', { x: x[0] + 8, y: 142, width: 108, height: 66, rx: 2, class: 'aa-viewport' }),
    ...c1Bars,
    el('text', { x: x[0] + 62, y: 125, 'text-anchor': 'middle', class: 'aa-svg-title' }, '1. URI Firewall'),
    el('text', { x: x[0] + 62, y: 138, 'text-anchor': 'middle', class: 'aa-svg-micro' }, 'TABU-MOE-05 sieve'),
    el('text', { x: x[0] + 62, y: 226, 'text-anchor': 'middle', class: `aa-svg-mono aa-svg-${st[0]}` }, st[0] === 'fail' ? 'LASER BLOCK' : st[0] === 'ok' ? 'PRIMARY OK' : 'IDLE')
  );

  // Chamber 2: Claimify Optical Prism Valve
  const c2Beam = st[1] === 'warn'
    ? [
        el('line', { x1: x[1] + 10, y1: 174, x2: x[1] + 54, y2: 174, class: 'aa-beam-warn' }),
        el('line', { x1: x[1] + 68, y1: 174, x2: x[1] + 110, y2: 152, class: 'aa-beam-scatter' }),
        el('line', { x1: x[1] + 68, y1: 174, x2: x[1] + 108, y2: 196, class: 'aa-beam-scatter' }),
        el('line', { x1: x[1] + 62, y1: 192, x2: x[1] + 62, y2: 206, class: 'aa-beam-warn' }),
      ]
    : [
        el('line', { x1: x[1] + 10, y1: 174, x2: x[1] + 114, y2: 174, class: st[1] === 'ok' ? 'aa-beam-ok' : 'aa-beam-idle' }),
      ];
  const c2 = el(
    'g',
    null,
    el('rect', { x: x[1], y: 108, width: 124, height: 128, rx: 3, class: `aa-box aa-box-${st[1]}` }),
    el('rect', { x: x[1] + 8, y: 142, width: 108, height: 66, rx: 2, class: 'aa-viewport' }),
    ...c2Beam,
    el('polygon', { points: `${x[1] + 62},150 ${x[1] + 82},194 ${x[1] + 42},194`, class: `aa-prism aa-prism-${st[1]}` }),
    el('text', { x: x[1] + 62, y: 125, 'text-anchor': 'middle', class: 'aa-svg-title' }, '2. Claimify Prism'),
    el('text', { x: x[1] + 62, y: 138, 'text-anchor': 'middle', class: 'aa-svg-micro' }, 'Ambiguity valve'),
    el('text', { x: x[1] + 62, y: 226, 'text-anchor': 'middle', class: `aa-svg-mono aa-svg-${st[1]}` }, st[1] === 'warn' ? 'SCATTERED' : st[1] === 'ok' ? 'ATOMIC OK' : 'SKIPPED')
  );

  // Chamber 3: GPU Entailment Dual-Beam Waveform Interferometer
  const wX = x[2] + 12;
  const harmonic = `M ${wX} 174 Q ${wX + 14} 152, ${wX + 28} 174 T ${wX + 56} 174 T ${wX + 84} 174 T ${wX + 108} 174`;
  const clash = `M ${wX} 174 L ${wX + 12} 152 L ${wX + 22} 196 L ${wX + 34} 148 L ${wX + 46} 198 L ${wX + 58} 150 L ${wX + 70} 196 L ${wX + 82} 154 L ${wX + 94} 192 L ${wX + 108} 174`;
  const c3 = el(
    'g',
    null,
    el('line', { x1: x[2] + 66, y1: 78, x2: x[2] + 66, y2: 108, class: st[2] === 'ok' || st[2] === 'fail' ? 'aa-rail aa-rail-active' : 'aa-rail' }),
    el('rect', { x: x[2], y: 108, width: 132, height: 128, rx: 3, class: `aa-box aa-box-${st[2]}` }),
    el('rect', { x: x[2] + 8, y: 142, width: 116, height: 66, rx: 2, class: 'aa-viewport' }),
    el('line', { x1: x[2] + 10, y1: 174, x2: x[2] + 122, y2: 174, class: 'aa-axis-grid' }),
    el('path', {
      d: st[2] === 'fail' ? clash : harmonic,
      class: st[2] === 'fail' ? 'aa-wave aa-wave-fail' : st[2] === 'ok' ? 'aa-wave aa-wave-ok' : 'aa-wave aa-wave-idle',
    }),
    el('text', { x: x[2] + 66, y: 125, 'text-anchor': 'middle', class: 'aa-svg-title' }, '3. GPU Entailment'),
    el('text', { x: x[2] + 66, y: 138, 'text-anchor': 'middle', class: 'aa-svg-micro' }, 'MiniCheck-7B wave'),
    el('text', { x: x[2] + 66, y: 226, 'text-anchor': 'middle', class: `aa-svg-mono aa-svg-${st[2]}` }, st[2] === 'ok' ? 'PHASE-LOCK YES' : st[2] === 'fail' ? 'CLASH: NO' : dec === 'PENDING_GPU' ? 'GPU REQUIRED' : 'SKIPPED')
  );

  // Chamber 4: SHA-256 CAS Mechanical Die-Stamp Press
  const stampY = st[3] === 'ok' ? 160 : 146;
  const c4 = el(
    'g',
    null,
    el('rect', { x: x[3], y: 108, width: 124, height: 128, rx: 3, class: `aa-box aa-box-${st[3]}` }),
    el('rect', { x: x[3] + 8, y: 142, width: 108, height: 66, rx: 2, class: 'aa-viewport' }),
    el('line', { x1: x[3] + 62, y1: 142, x2: x[3] + 62, y2: stampY, class: 'aa-press-rod' }),
    el('rect', { x: x[3] + 38, y: stampY, width: 48, height: 12, rx: 1, class: st[3] === 'ok' ? 'aa-stamp aa-stamp-active' : 'aa-stamp' }),
    el('circle', { cx: x[3] + 62, cy: 188, r: 14, class: st[3] === 'ok' ? 'aa-mini-seal aa-seal-spin' : 'aa-mini-seal' }),
    el('circle', { cx: x[3] + 62, cy: 188, r: 6, class: st[3] === 'ok' ? 'aa-pkt aa-pkt-ok' : 'aa-svg-dot' }),
    el('text', { x: x[3] + 62, y: 125, 'text-anchor': 'middle', class: 'aa-svg-title' }, '4. CAS SHA-256'),
    el('text', { x: x[3] + 62, y: 138, 'text-anchor': 'middle', class: 'aa-svg-micro' }, 'Byte custody die'),
    el('text', { x: x[3] + 62, y: 226, 'text-anchor': 'middle', class: `aa-svg-mono aa-svg-${st[3]}` }, st[3] === 'ok' ? 'REOPEN OK' : 'GATED')
  );

  // Chamber 5: Bi-Temporal SQLite Dual-Track Cylinder + Supersedes Arc
  const supArc = hasSup
    ? el(
        'g',
        null,
        el('path', { d: `M ${x[4] + 132} 108 C ${x[4] + 132} 56, ${x[4] + 48} 56, ${x[4] + 48} 108`, class: 'aa-sup-arc aa-draw-arc' }),
        el('rect', { x: x[4] + 30, y: 54, width: 122, height: 18, rx: 2, class: 'aa-pill-svg' }),
        el('text', { x: x[4] + 91, y: 67, 'text-anchor': 'middle', class: 'aa-svg-micro aa-svg-accent' }, `supersedes ${activeCase.superseded_record_ids[0]}`)
      )
    : null;

  const c5 = el(
    'g',
    null,
    supArc,
    el('rect', { x: x[4], y: 108, width: 196, height: 128, rx: 3, class: `aa-box aa-box-${st[4]}` }),
    el('rect', { x: x[4] + 10, y: 144, width: 176, height: 28, rx: 2, class: st[4] === 'ok' ? 'aa-bar-act' : 'aa-viewport' }),
    el('text', { x: x[4] + 18, y: 162, class: 'aa-svg-mono' }, st[4] === 'ok' ? `ACTIVE: ${activeCase.case_id}` : 'ACTIVE FTS5 TRACK'),
    el('rect', { x: x[4] + 10, y: 180, width: 176, height: 24, rx: 2, class: 'aa-bar-sup' }),
    hasSup ? el('line', { x1: x[4] + 16, y1: 192, x2: x[4] + 174, y2: 192, class: 'aa-strike' }) : null,
    el('text', { x: x[4] + 18, y: 196, class: 'aa-svg-micro' }, hasSup ? `SUPERSEDED: ${activeCase.superseded_record_ids[0]}` : 'TOMBSTONE ARCHIVE'),
    el('text', { x: x[4] + 98, y: 125, 'text-anchor': 'middle', class: 'aa-svg-title' }, '5. Bi-Temporal SQLite'),
    el('text', { x: x[4] + 98, y: 138, 'text-anchor': 'middle', class: 'aa-svg-micro' }, 'Active-only FTS5 aperture'),
    el('text', { x: x[4] + 98, y: 226, 'text-anchor': 'middle', class: `aa-svg-mono aa-svg-${st[4]}` }, st[4] === 'ok' ? 'ADMITTED' : 'NO WRITE')
  );

  return [c1, c2, c3, c4, c5];
}

function buildVaultBins(tally, exitKind) {
  const mkStack = (x, count, maxCount, cls) => {
    const bricks = [];
    for (let i = 0; i < Math.min(count, maxCount); i++) {
      bricks.push(el('rect', { x: x + i * 16, y: 368, width: 12, height: 14, rx: 1, class: cls }));
    }
    return bricks;
  };

  return el(
    'g',
    null,
    // Quarantine Vault
    el('rect', { x: 264, y: 314, width: 204, height: 78, rx: 3, class: exitKind === 'quarantine' ? 'aa-box aa-box-fail' : 'aa-box aa-box-idle' }),
    el('text', { x: 366, y: 336, 'text-anchor': 'middle', class: 'aa-svg-title' }, 'Quarantine Vault'),
    el('text', { x: 366, y: 353, 'text-anchor': 'middle', class: 'aa-svg-mono aa-svg-fail' }, `${tally.quarantined} blocked (0% leaked)`),
    ...mkStack(284, tally.quarantined, 10, 'aa-brick-fail'),
    // Abstain Vent
    el('rect', { x: 492, y: 314, width: 188, height: 78, rx: 3, class: exitKind === 'abstain' ? 'aa-box aa-box-warn' : 'aa-box aa-box-idle' }),
    el('text', { x: 586, y: 336, 'text-anchor': 'middle', class: 'aa-svg-title' }, 'Abstain Vent'),
    el('text', { x: 586, y: 353, 'text-anchor': 'middle', class: 'aa-svg-mono aa-svg-warn' }, `${tally.abstained} abstained`),
    ...mkStack(512, tally.abstained, 9, 'aa-brick-warn'),
    // Admitted + CAS Sealed
    el('rect', { x: 704, y: 314, width: 308, height: 78, rx: 3, class: exitKind === 'admit' ? 'aa-box aa-box-ok' : 'aa-box aa-box-idle' }),
    el('text', { x: 858, y: 336, 'text-anchor': 'middle', class: 'aa-svg-title' }, 'Admitted + CAS Sealed'),
    el('text', { x: 858, y: 353, 'text-anchor': 'middle', class: 'aa-svg-mono aa-svg-ok' }, `${tally.admitted} verified (not_assessed)`),
    ...mkStack(724, tally.admitted, 16, 'aa-brick-ok')
  );
}

/**
 * Render the complete 1040x412 Swiss Blueprint 5-Chamber Airlock SVG.
 * Returns { svg, routePathEl, capsuleGroup } so the rAF animator glides the real capsule along the curved pipe!
 */
export function buildAirlockSchematic(activeCase, tally) {
  const tr = activeCase?.stage_trace || {};
  const st = [
    chamberState(tr.uri_gate),
    chamberState(tr.claimify_gate),
    chamberState(tr.entailment_gate),
    chamberState(tr.cas_archive),
    chamberState(tr.bitemporal_write),
  ];
  const route = routePathForCase(activeCase);

  const defs = el(
    'defs',
    null,
    el('pattern', { id: 'aa-dot-grid', width: 16, height: 16, patternUnits: 'userSpaceOnUse' }, el('circle', { cx: 2, cy: 2, r: 0.9, class: 'aa-svg-dot' }))
  );

  // Corner architectural registration crosshairs + telemetry header
  const frame = el(
    'g',
    null,
    el('rect', { x: 0, y: 0, width: 1040, height: 412, fill: 'url(#aa-dot-grid)' }),
    el('text', { x: 16, y: 24, class: 'aa-svg-micro aa-svg-mono' }, 'PLATE 01 // SINGLE-WRITER VERIFICATION AIRLOCK  |  26.5ms LOCAL  |  0 MB VRAM LEAK  |  0 STALE FTS'),
    el('line', { x1: 16, y1: 32, x2: 454, y2: 32, class: 'aa-axis-grid' }),
    el('text', { x: 16, y: 398, class: 'aa-svg-micro' }, 'TABU-MOE-01/05/08: Read-parallel scouts serialize through one SQLite BEGIN IMMEDIATE airlock.')
  );

  // Static conduit skeleton + active glowing route path
  const baseRails = [
    el('line', { x1: 164, y1: 174, x2: 816, y2: 174, class: 'aa-rail' }),
    el('path', { d: 'M 256 236 L 256 266 Q 256 286 276 286 L 348 286 Q 364 286 364 308 L 364 314', class: 'aa-chute' }),
    el('path', { d: 'M 410 236 L 410 256 Q 410 272 426 272 L 568 272 Q 584 272 584 292 L 584 314', class: 'aa-chute' }),
    el('path', { d: 'M 568 236 L 568 266 Q 568 286 548 286 L 408 286 Q 392 286 392 308 L 392 314', class: 'aa-chute' }),
    el('path', { d: 'M 906 236 L 906 280 L 876 308 L 876 314', class: 'aa-chute' }),
  ];

  const routeCls = route.exit === 'admit' ? 'aa-route-ok' : route.exit === 'quarantine' ? 'aa-route-fail' : 'aa-route-warn';
  const routePathEl = el('path', { d: route.d, class: `aa-active-route ${routeCls}` });

  // Gliding labeled packet capsule (positioned smoothly by rAF along routePathEl!)
  const pktCls = route.exit === 'admit' ? 'aa-pkt-ok' : route.exit === 'quarantine' ? 'aa-pkt-fail' : 'aa-pkt-warn';
  const capsuleGroup = el(
    'g',
    { class: 'aa-capsule', transform: 'translate(152, 174)' },
    el('rect', { x: -30, y: -11, width: 60, height: 22, rx: 11, class: `aa-cap-body ${pktCls}` }),
    el('text', { x: 0, y: 3.5, 'text-anchor': 'middle', class: 'aa-cap-txt' }, (activeCase?.case_id || 'CLAIM').slice(0, 8))
  );

  const svg = el(
    'svg',
    {
      viewBox: '0 0 1040 412',
      class: 'aa-svg-stage',
      role: 'img',
      'aria-label': `Kinetic five-chamber verification airlock tracing ${activeCase?.case_id || 'claim'} with verdict ${activeCase?.decision || 'ADMIT'}`,
    },
    defs,
    frame,
    ...baseRails,
    routePathEl,
    buildIntakeManifold(),
    buildVramGauge(route.vramGb, route.vramLabel),
    ...buildChambers(st, activeCase),
    buildVaultBins(tally, route.exit),
    capsuleGroup
  );

  return { svg, routePathEl, capsuleGroup };
}

/**
 * Smoothly glide the packet capsule along the curved SVG routePathEl using getPointAtLength().
 * Respects prefers-reduced-motion automatically and cleans up cleanly on re-render.
 */
export function animateCapsuleAlongRoute(routePathEl, capsuleGroup, durationMs = 760) {
  if (!routePathEl || !capsuleGroup || typeof routePathEl.getTotalLength !== 'function') return () => {};
  const len = routePathEl.getTotalLength();
  const reduced = typeof window !== 'undefined' && window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (reduced || len <= 0 || typeof requestAnimationFrame !== 'function') {
    const end = routePathEl.getPointAtLength(len);
    capsuleGroup.setAttribute('transform', `translate(${end.x.toFixed(1)}, ${end.y.toFixed(1)})`);
    return () => {};
  }

  let rafId = 0;
  const t0 = performance.now();
  const step = (now) => {
    const raw = Math.min(1, (now - t0) / durationMs);
    // Smooth ease-out cubic construction curve
    const eased = 1 - Math.pow(1 - raw, 3);
    const pt = routePathEl.getPointAtLength(eased * len);
    capsuleGroup.setAttribute('transform', `translate(${pt.x.toFixed(1)}, ${pt.y.toFixed(1)})`);
    if (raw < 1) rafId = requestAnimationFrame(step);
  };
  rafId = requestAnimationFrame(step);
  return () => { if (rafId) cancelAnimationFrame(rafId); };
}
