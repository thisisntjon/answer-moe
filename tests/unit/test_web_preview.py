"""Strict CSP, byte-budget, copy-policy, SHA256SUMS, and live Node ESM functional tests for web_preview/."""

from __future__ import annotations

import gzip
import hashlib
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from answer_moe.config import REPO_ROOT
from answer_moe.contracts import SEO_BLOCKED_HOSTS

_SECRET_RE = re.compile(
    r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{16,}|"
    r"AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|Bearer\s+[A-Za-z0-9._-]{16,}"
)

WEB_DIR = REPO_ROOT / "web_preview"
HTML_PATH = WEB_DIR / "index.html"
CSS_PATH = WEB_DIR / "answer-airlock.css"
JS_PATH = WEB_DIR / "answer-airlock.js"
STAGE_PATH = WEB_DIR / "airlock-svg-stage.js"
CHARTS_PATH = WEB_DIR / "airlock-charts.js"
SB_PATH = WEB_DIR / "airlock-sandbox.js"
LOADER_PATH = WEB_DIR / "answer-airlock-loader.js"
OG_PATH = WEB_DIR / "og-answer-airlock.svg"
SUMS_PATH = WEB_DIR / "SHA256SUMS.txt"
ASTRO_PATH = WEB_DIR / "answer-airlock.astro.template"
HANDOFF_PATH = WEB_DIR / "ASTRO_HANDOFF.md"
REPLAY_PATH = REPO_ROOT / "data" / "public_replay" / "answer_airlock_replay.json"


def test_web_preview_byte_budgets_routes_gates_and_sha256_manifest() -> None:
    all_paths = (HTML_PATH, CSS_PATH, JS_PATH, STAGE_PATH, CHARTS_PATH, SB_PATH, LOADER_PATH, OG_PATH, SUMS_PATH, ASTRO_PATH, HANDOFF_PATH, REPLAY_PATH)
    for p in all_paths:
        assert p.exists(), f"Missing web_preview asset: {p.name}"

    html = HTML_PATH.read_text(encoding="utf-8")
    css = CSS_PATH.read_text(encoding="utf-8")
    js = JS_PATH.read_text(encoding="utf-8")
    stage = STAGE_PATH.read_text(encoding="utf-8")
    charts = CHARTS_PATH.read_text(encoding="utf-8")
    sb = SB_PATH.read_text(encoding="utf-8")
    loader = LOADER_PATH.read_text(encoding="utf-8")
    og = OG_PATH.read_text(encoding="utf-8")

    # 1. Hard ROUTES.md byte ceilings
    html_css_bytes = len(html.encode("utf-8")) + len(css.encode("utf-8"))
    loader_gz = len(gzip.compress(loader.encode("utf-8"), compresslevel=9))
    js_gz = len(gzip.compress(js.encode("utf-8"), compresslevel=9))
    stage_gz = len(gzip.compress(stage.encode("utf-8"), compresslevel=9))
    charts_gz = len(gzip.compress(charts.encode("utf-8"), compresslevel=9))
    sb_gz = len(gzip.compress(sb.encode("utf-8"), compresslevel=9))
    assert html_css_bytes <= 72_000, f"HTML+CSS {html_css_bytes} B exceeded 72 KB headroom"
    assert loader_gz < 1_000, f"Initial lazy loader {loader_gz} B exceeded 1 KB target (8.6 KB site cap)"
    assert js_gz < 7_000, f"answer-airlock.js gz {js_gz} B exceeded 7 KB lazy cap"
    assert stage_gz < 6_000, f"airlock-svg-stage.js gz {stage_gz} B exceeded 6 KB lazy cap"
    assert charts_gz < 6_000, f"airlock-charts.js gz {charts_gz} B exceeded 6 KB lazy cap"
    assert sb_gz < 3_000, f"airlock-sandbox.js gz {sb_gz} B exceeded 3 KB lazy cap"

    # 2. Strict CSP: zero inline <script> bodies, zero inline style=, zero on*= handlers, zero external CDNs
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", html, flags=re.IGNORECASE)
    assert not re.search(r"<script[^>]*>[^<]+</script>", html, flags=re.IGNORECASE)
    assert "style=" not in html.lower()
    assert not re.search(r"\bon[a-z]+\s*=", html, flags=re.IGNORECASE)
    assert not re.search(r"https?://", html, flags=re.IGNORECASE)
    assert "script-src 'self'" in html and "style-src 'self'" in html and "connect-src 'self'" in html
    for code_name, code in (("answer-airlock.js", js), ("airlock-svg-stage.js", stage), ("airlock-charts.js", charts), ("airlock-sandbox.js", sb), ("loader.js", loader)):
        assert ".innerHTML" not in code, f".innerHTML forbidden in {code_name}"
        assert ".outerHTML" not in code, f".outerHTML forbidden in {code_name}"
        assert "insertAdjacentHTML" not in code, f"insertAdjacentHTML forbidden in {code_name}"
        assert "eval(" not in code and "new Function(" not in code, f"dynamic eval forbidden in {code_name}"
        assert ".style." not in code, f"inline .style mutation forbidden in {code_name}"
        assert "setAttribute('style'" not in code and 'setAttribute("style"' not in code, f"inline style attr forbidden in {code_name}"

    # Verify og-answer-airlock.svg is valid XML, <= 16 KB, and free of scripts/event handlers
    assert len(og.encode("utf-8")) <= 16_384, "og-answer-airlock.svg exceeds 16 KB ceiling"
    ET.fromstring(og)
    assert "<script" not in og.lower() and not re.search(r"\bon[a-z]+\s*=", og, flags=re.IGNORECASE)

    # Verify Astro template also satisfies zero inline script/event/style rules
    astro_txt = ASTRO_PATH.read_text(encoding="utf-8")
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", astro_txt, flags=re.IGNORECASE)
    assert not re.search(r"\bon[a-z]+\s*=", astro_txt, flags=re.IGNORECASE)

    # Python-vs-JS SEO blocklist parity: Python must remain a strict superset of browser sandbox SEO_BLOCKED
    m_seo = re.search(r"SEO_BLOCKED\s*=\s*new\s+Set\(\[(.*?)\]\)", sb, flags=re.DOTALL)
    assert m_seo, "Could not parse SEO_BLOCKED from web_preview/airlock-sandbox.js"
    js_seo_hosts = set(re.findall(r"'([^']+)'", m_seo.group(1)))
    assert js_seo_hosts and js_seo_hosts <= set(SEO_BLOCKED_HOSTS), (
        f"JS SEO_BLOCKED hosts missing from Python SEO_BLOCKED_HOSTS: {sorted(js_seo_hosts - set(SEO_BLOCKED_HOSTS))}"
    )

    # 3. ROUTES.md style & copy rules: no text-transform: uppercase, no em dashes, no local host paths, date-only
    assert "text-transform" not in css.lower()
    for fname, txt in (
        ("index.html", html),
        ("answer-airlock.css", css),
        ("answer-airlock.js", js),
        ("airlock-svg-stage.js", stage),
        ("airlock-charts.js", charts),
        ("airlock-sandbox.js", sb),
        ("loader.js", loader),
        ("og-answer-airlock.svg", og),
        ("answer-airlock.astro.template", astro_txt),
        ("ASTRO_HANDOFF.md", HANDOFF_PATH.read_text(encoding="utf-8")),
    ):
        assert "\u2014" not in txt, f"Em dash found in {fname}"
        assert not re.search(r"(?:^|[^A-Za-z])[A-Za-z]:[/\\]|\\\\[A-Za-z0-9_-]+\\|/Users/|/home/", txt), f"Host path in {fname}"
        assert not _SECRET_RE.search(txt), f"Secret pattern found in {fname}"
        assert not re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", txt), f"Clock time found in {fname}"

    # 4. Verify SHA256SUMS.txt matches every bundled file byte-for-byte
    file_lookup = {
        "answer-airlock-loader.js": LOADER_PATH,
        "answer-airlock.js": JS_PATH,
        "airlock-svg-stage.js": STAGE_PATH,
        "airlock-charts.js": CHARTS_PATH,
        "airlock-sandbox.js": SB_PATH,
        "answer-airlock.css": CSS_PATH,
        "og-answer-airlock.svg": OG_PATH,
        "answer_airlock_replay.json": REPLAY_PATH,
    }
    sum_lines = [ln.strip() for ln in SUMS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(sum_lines) == len(file_lookup)
    for ln in sum_lines:
        expected_sha, fname = ln.split()
        actual_sha = hashlib.sha256(file_lookup[fname].read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"SHA256 mismatch for {fname}"


def test_web_preview_node_functional_dom_and_kinetic_svgs() -> None:
    """Execute all 4 ES modules in Node ESM across all 3 tabs, CAS Tamper, Append-Only toggle, Token Wall & Sandbox."""
    node = shutil.which("node")
    assert node, "Node.js required to verify ES modules"

    for mod_path in (JS_PATH, STAGE_PATH, CHARTS_PATH, SB_PATH, LOADER_PATH):
        subprocess.run([node, "--check", str(mod_path)], check=True)

    harness = f"""
import fs from 'node:fs';
import {{ pathToFileURL }} from 'node:url';

class FakeEl {{
  constructor(tag) {{
    this.tagName = tag.toUpperCase();
    this.attrs = {{}};
    this.children = [];
    this.listeners = {{}};
    this.className = '';
    this.classList = {{ add: (c) => {{ this.className = (this.className + ' ' + c).trim(); }} }};
    this.value = '';
  }}
  setAttribute(k, v) {{ this.attrs[k] = String(v); }}
  getAttribute(k) {{ return this.attrs[k] ?? null; }}
  appendChild(c) {{ this.children.push(c); return c; }}
  replaceChildren(...cs) {{ this.children = cs; }}
  addEventListener(ev, fn) {{ (this.listeners[ev] ||= []).push(fn); }}
  click() {{ for (const fn of (this.listeners.click || [])) fn({{ target: this }}); }}
  input(val) {{ this.value = val; for (const fn of (this.listeners.input || [])) fn({{ target: this }}); }}
  text() {{ return this.children.map((c) => typeof c === 'string' ? c : c.text()).join(' '); }}
  findAll(pred, out = []) {{
    if (pred(this)) out.push(this);
    for (const c of this.children) if (c && typeof c !== 'string') c.findAll(pred, out);
    return out;
  }}
}}

globalThis.document = {{
  createElement: (t) => new FakeEl(t),
  createElementNS: (_ns, t) => new FakeEl(t),
  createTextNode: (s) => String(s),
  querySelector: () => null,
}};

const mod = await import(pathToFileURL({str(JS_PATH)!r}).href);
const sb = await import(pathToFileURL({str(SB_PATH)!r}).href);
const replay = JSON.parse(fs.readFileSync({str(REPLAY_PATH)!r}, 'utf8'));
const root = new FakeEl('div');
const app = await mod.mountAnswerAirlock(root, {{ data: replay }});

// 1. Tab 1 renders kinetic 5-chamber cutaway SVG + SHA-256 vector seal + Tamper 1 byte alarm!
const svgs1 = root.findAll((e) => e.tagName === 'SVG');
if (svgs1.length < 2) throw new Error('Expected kinetic stage SVG + CAS seal SVG on Tab 1, got ' + svgs1.length);
if (!svgs1[0].text().includes('12 GB GPU VRAM Lease') || !svgs1[0].text().includes('2. Claimify Prism')) {{
  throw new Error('Missing kinetic stage SVG apparatus labels');
}}
const tamperBtn = root.findAll((e) => e.tagName === 'BUTTON' && e.text().includes('Tamper 1 byte'))[0];
tamperBtn.click();
if (!root.text().includes('CORRUPTION DETECTED')) throw new Error('Tamper 1 byte did not fire corruption badge');

// Verify deterministic browser sandbox across all 4 presets
const rSeo = sb.evaluateSandboxClaim(sb.SANDBOX_PRESETS[0].uri, sb.SANDBOX_PRESETS[0].statement, sb.SANDBOX_PRESETS[0].quote);
const rAmb = sb.evaluateSandboxClaim(sb.SANDBOX_PRESETS[1].uri, sb.SANDBOX_PRESETS[1].statement, sb.SANDBOX_PRESETS[1].quote);
const rSpec = sb.evaluateSandboxClaim(sb.SANDBOX_PRESETS[2].uri, sb.SANDBOX_PRESETS[2].statement, sb.SANDBOX_PRESETS[2].quote);
const rOk = sb.evaluateSandboxClaim(sb.SANDBOX_PRESETS[3].uri, sb.SANDBOX_PRESETS[3].statement, sb.SANDBOX_PRESETS[3].quote);
if (rSeo.decision !== 'QUARANTINE' || rAmb.decision !== 'ABSTAIN' || rSpec.decision !== 'ABSTAIN' || rOk.decision !== 'PENDING_GPU') {{
  throw new Error('Unexpected sandbox verdicts');
}}

// 2. Tab 2 renders Time-Fracture SVG + Broken Append-Only toggle
root.findAll((e) => e.attrs.role === 'tab')[1].click();
root.findAll((e) => e.tagName === 'INPUT' && e.attrs.type === 'range')[0].input('3');
if (!root.text().includes('UPD-02') || !root.text().includes('superseded by UPD-02')) throw new Error('Missing UPD-02 supersession');
root.findAll((e) => e.tagName === 'BUTTON' && e.text().includes('Broken Append-Only'))[0].click();
if (!root.text().includes('STALE COLLISION!') || !root.text().includes('STALE LEAK')) throw new Error('Broken Append-Only mode did not display conflict');

// 3. Tab 3 renders Paired NAD Slopegraph + 160-Token GBNF Budget Wall SVG
root.findAll((e) => e.attrs.role === 'tab')[2].click();
const svgs3 = root.findAll((e) => e.tagName === 'SVG');
if (svgs3.length < 2 || !svgs3[1].text().includes('160-Token GBNF Budget Tape')) throw new Error('Missing 160-Token Budget Wall SVG');
app.stopSweep();
console.log('KINETIC_DOM_OK');
"""
    res = subprocess.run([node, "--input-type=module", "-e", harness], capture_output=True, text=True, check=True)
    assert "KINETIC_DOM_OK" in res.stdout
