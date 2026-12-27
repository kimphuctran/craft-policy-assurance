/* Verify the offline viewer; add --browser-preview for local Chromium layouts. */
'use strict';
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
const path = require('path');
const crypto = require('crypto');
const { pathToFileURL } = require('url');
const base = path.resolve(__dirname, '..');
const artifact = path.join(base, 'explorer/CRAFT_Policy_Explorer.html');
const html = fs.readFileSync(artifact, 'utf8');
const externalAssets = (html.match(/(?:src|href)=["']https?:\/\//g) || []).length;
assert.equal(externalAssets, 0, 'External assets are not permitted');
const embedded = html.match(/<script id="study-data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

class Element {
  constructor(id) { this.id = id; this._value = ''; this._html = ''; this.textContent = ''; this.className = ''; this.events = {}; }
  set innerHTML(s) { this._html = s; const option = s.match(/<option value="([^\"]*)">/); if (option) this.value = option[1]; }
  get innerHTML() { return this._html; }
  set value(v) { this._value = String(v); }
  get value() { return this._value; }
  addEventListener(event, fn) { this.events[event] = fn; }
  click() { this.clicked = true; }
}
const elements = {};
for (const match of html.matchAll(/\bid="([^"]+)"/g)) elements[match[1]] = new Element(match[1]);
elements['study-data'].textContent = embedded;
elements['analytic-t'].value = .24;
const anchors = [];
let exportBlob = null;
const document = {
  getElementById(id) { assert(id in elements, 'Unknown DOM id ' + id); return elements[id]; },
  createElement(tag) { const element = new Element(tag); anchors.push(element); return element; }
};
const context = {
  document, window: {}, console, setTimeout: fn => fn(), Blob,
  URL: { createObjectURL: blob => (exportBlob = blob, 'blob:offline'), revokeObjectURL: () => {} }
};
vm.createContext(context);
vm.runInContext(script, context, { filename: 'CRAFT_Policy_Explorer.html' });
const api = context.window.CRAFT_EXPLORER;
const originalData = JSON.stringify(api.data);
const expectedGrid = [-.002, -.001, -.0005, -.0001, 0, .0001, .0005, .001, .002, .005];
assert.deepEqual(Array.from(api.data.tolerance_grid), expectedGrid);
assert.equal(api.state.tau, 0, 'The viewer must open at the saved zero threshold');
assert.equal(elements.tolerance.value, '0');
assert.equal(api.data.decision_margin, 1e-8);
const records = [];
for (const dataset of api.data.datasets) for (const partition of dataset.partitions)
  for (const source of partition.sources) for (const audit of source.audits)
    records.push({ dataset, partition, source, audit });
function select(record) {
  const { dataset, partition, source, audit } = record;
  api.select(dataset.id, partition.seed, source.source, audit.fraction, audit.repetition);
  assert.equal(api.state.dataset.id, dataset.id);
  assert.equal(api.state.partition.seed, partition.seed);
  assert.equal(api.state.source.source, source.source);
  assert.equal(api.state.audit.mask_seed, audit.mask_seed);
}
function validFields() {
  for (const id of ['census-metrics', 'census-chart', 'breadth-table', 'audit-metrics', 'audit-chart', 'weight-table', 'audit-diagnostics'])
    assert(!/undefined|NaN|Infinity/.test(elements[id].innerHTML), id + ' rendered invalid values');
}
function expectedKind(audit, tau) {
  if (audit.invalid_evidence) return 'invalid';
  if (audit.necessity_lower > tau + 1e-8) return 'necessity';
  if (audit.replacement_upper < tau - 1e-8) return 'replacement';
  return 'unresolved';
}

async function browserPreview() {
  if (!process.argv.includes('--browser-preview')) return { performed: false, reason: 'Use --browser-preview for local Chromium layout inspection.' };
  let chromium;
  try { ({ chromium } = require('playwright')); }
  catch { return { performed: false, reason: 'Local Playwright is unavailable.' }; }
  const bundled = chromium.executablePath();
  const executablePath = process.env.CRAFT_CHROMIUM_PATH || (fs.existsSync(bundled) ? bundled : '/usr/bin/chromium');
  if (!fs.existsSync(executablePath)) return { performed: false, reason: 'Local Chromium executable is unavailable.' };
  let browser;
  try { browser = await chromium.launch({ executablePath, headless: true, args: ['--no-sandbox'] }); }
  catch (error) { return { performed: false, reason: 'Local Chromium could not launch; DOM verification completed independently.', launch_error: String(error.message).split('Browser logs:')[0].trim(), attempted_executable: executablePath, bundled_binary_present: fs.existsSync(bundled), system_binary_present: fs.existsSync('/usr/lib/chromium/chromium') }; }
  const captures = [];
  const problems = [];
  try {
    for (const viewport of [{ width: 1440, height: 1000, name: 'desktop' }, { width: 390, height: 844, name: 'mobile' }]) {
      const page = await browser.newPage({ viewport: { width: viewport.width, height: viewport.height } });
      page.on('pageerror', error => problems.push(String(error)));
      const externalRequests = [];
      page.on('request', request => { if (!request.url().startsWith('file:')) externalRequests.push(request.url()); });
      await page.goto(pathToFileURL(artifact).href, { waitUntil: 'load' });
      assert.equal(await page.locator('#tolerance').inputValue(), '0');
      const overflow = await page.evaluate(() => ({ full: document.documentElement.scrollWidth, viewport: document.documentElement.clientWidth }));
      assert(overflow.full <= overflow.viewport + 1, 'Horizontal document overflow at ' + viewport.name);
      let destination = path.join(base, `results/policy_explorer_${viewport.name}_zero.png`);
      await page.screenshot({ path: destination, fullPage: false });
      captures.push(path.relative(base, destination));
      await page.selectOption('#tolerance', '0.005');
      // A positive-upper candidate may meet positive tolerance without proving improvement.
      const chosen = await page.evaluate(() => {
        const api = window.CRAFT_EXPLORER;
        for (const d of api.data.datasets) for (const p of d.partitions)
          for (const s of p.sources) for (const a of s.audits) {
            if (a.replacement_upper > 1e-8 && a.replacement_upper < .005 - 1e-8) {
              api.select(d.id, p.seed, s.source, a.fraction, a.repetition);
              return { tau: api.state.tau, upper: a.replacement_upper };
            }
          }
        return null;
      });
      assert(chosen && chosen.tau === .005 && chosen.upper > 0);
      assert.equal(await page.locator('#audit-status').innerText(), 'Certified replacement within tolerance');
      await page.locator('#audit-title').scrollIntoViewIfNeeded();
      destination = path.join(base, `results/policy_explorer_${viewport.name}_tolerance.png`);
      await page.screenshot({ path: destination, fullPage: false });
      captures.push(path.relative(base, destination));
      const laterOverflow = await page.evaluate(() => ({ full: document.documentElement.scrollWidth, viewport: document.documentElement.clientWidth }));
      assert(laterOverflow.full <= laterOverflow.viewport + 1, 'Threshold layout overflow at ' + viewport.name);
      assert.deepEqual(externalRequests, [], 'The viewer attempted a network request');
      await page.close();
    }
  } finally { await browser.close(); }
  assert.deepEqual(problems, [], 'Browser JavaScript errors');
  return { performed: true, engine: 'Local headless Chromium through Playwright', viewports: ['1440×1000', '390×844'], horizontal_overflow: false, page_errors: problems, network_requests: 0, captures, visual_inspection: 'Screenshots saved for human or image-tool inspection; automated geometry checks alone do not prove all visual properties.' };
}

async function main() {
  const kinds = { necessity: 0, replacement: 0, unresolved: 0 };
  let zeroAmbiguity = 0;
  for (const record of records) {
    select(record);
    const audit = record.audit;
    const kind = audit.necessity ? 'necessity' : audit.replacement ? 'replacement' : 'unresolved';
    kinds[kind]++;
    assert.equal(api.state.verdict.kind, kind, 'Zero-threshold classification changed');
    const title = elements['audit-status'].textContent;
    assert(title.includes(kind === 'necessity' ? 'Certified all-policy necessity' : kind === 'replacement' ? 'Certified non-increasing-risk replacement' : 'Unresolved'));
    assert.equal((elements['weight-table'].innerHTML.match(/<tr/g) || []).length, record.dataset.views.length + 1);
    zeroAmbiguity += Number(api.state.verdict.reference_model_ambiguity);
    validFields();
  }
  assert.equal(records.length, api.data.counts.source_audits);
  assert.deepEqual(kinds, api.data.counts.decisions);
  const optionalCount = records.filter(record => record.audit.robust_minimum_diagnostic !== null).length;
  assert.equal(optionalCount, api.data.counts.optional_robust_minimum_diagnostics);
  assert.equal(zeroAmbiguity, optionalCount, 'Optional diagnostics should certify the recorded zero-threshold ambiguity cases');

  let thresholdChecks = 0;
  let positiveUpperReplacements = 0;
  const thresholdCounts = [];
  for (const tau of expectedGrid) {
    api.setTolerance(tau);
    const counts = { tau, necessity: 0, replacement: 0, unresolved: 0, reference_model_ambiguity: 0 };
    for (const record of records) {
      select(record);
      assert.equal(api.state.tau, tau, 'Case selection must preserve declared tolerance');
      const a = record.audit, verdict = api.state.verdict, kind = expectedKind(a, tau);
      assert.equal(verdict.kind, kind);
      assert(!(verdict.necessity && verdict.replacement));
      counts[kind]++;
      const d = a.robust_minimum_diagnostic;
      const ambiguity = !!d && d.reference_valid && a.necessity_upper_bracket < tau - 1e-8 && d.lower > tau + 1e-8;
      assert.equal(verdict.reference_model_ambiguity, ambiguity);
      if (ambiguity) assert(verdict.unresolved, 'Model ambiguity cannot coexist with a certified threshold decision');
      if (d) assert(d.lower <= a.replacement_upper + 1e-8, 'V lower exceeds the feasible candidate upper');
      assert.equal(elements['ambiguity-status'].textContent.length > 0, ambiguity);
      counts.reference_model_ambiguity += Number(ambiguity);
      if (tau < 0 && kind === 'necessity') assert.equal(elements['audit-status'].textContent, 'No admissible removal meets the required improvement');
      if (tau > 0 && kind === 'necessity') assert.equal(elements['audit-status'].textContent, 'Certified necessity to meet tolerance');
      if (tau !== 0 && kind === 'replacement') {
        assert.equal(elements['audit-status'].textContent, 'Certified replacement within tolerance');
        assert(!/non-increasing risk/.test(elements['policy-caption'].textContent));
        if (tau > 0 && a.replacement_upper > 0) positiveUpperReplacements++;
      }
      if (tau < 0) {
        assert(elements['audit-explanation'].textContent.includes('required risk reduction'));
        assert(elements['audit-explanation'].textContent.includes('retention does not achieve that improvement either'));
        assert(elements['census-tolerance-note'].textContent.includes('Retention has contrast zero'));
      }
      validFields();
      thresholdChecks++;
    }
    thresholdCounts.push(counts);
  }
  assert(positiveUpperReplacements > 0, 'Need an actual positive-contrast/tolerance UI check');
  // Monotonicity is required for a fixed set of evidence and a fixed candidate.
  for (const record of records) {
    let wasNecessity = true, wasReplacement = false;
    for (const tau of expectedGrid) {
      const v = api.classifyAudit(record.audit, tau);
      if (!wasNecessity) assert(!v.necessity, 'Necessity is not monotone in tolerance');
      if (wasReplacement) assert(v.replacement, 'Replacement is not monotone in tolerance');
      wasNecessity = v.necessity; wasReplacement = v.replacement;
    }
  }

  const specimen = { invalid_evidence: false, necessity_lower: -1, necessity_upper_bracket: -.1, replacement_upper: 1, robust_minimum_diagnostic: { reference_valid: true, lower: .1 } };
  const classify = override => api.classifyAudit({ ...specimen, ...override }, 0);
  assert(!classify({ necessity_lower: 1e-8 }).necessity);
  assert(classify({ necessity_lower: 1e-8 + 1e-12 }).necessity);
  assert(!classify({ replacement_upper: -1e-8 }).replacement);
  assert(classify({ replacement_upper: -1e-8 - 1e-12 }).replacement);
  assert(!classify({ necessity_upper_bracket: -1e-8 }).reference_model_ambiguity);
  assert(classify({ necessity_upper_bracket: -1e-8 - 1e-12 }).reference_model_ambiguity);
  assert(!classify({ robust_minimum_diagnostic: { reference_valid: true, lower: 1e-8 } }).reference_model_ambiguity);
  assert(!classify({ robust_minimum_diagnostic: null }).reference_model_ambiguity);
  assert(!classify({ robust_minimum_diagnostic: { reference_valid: false, lower: .1 } }).reference_model_ambiguity);
  assert.equal(classify({ invalid_evidence: true }).kind, 'invalid');
  assert.equal(classify({ necessity_lower: NaN }).kind, 'invalid');
  const allowed = new Set(Object.keys(specimen));
  const guarded = new Proxy(specimen, { get(target, key) { assert(allowed.has(key), 'Classifier accessed non-certificate field ' + String(key)); return target[key]; } });
  assert.equal(api.classifyAudit(guarded, 0).kind, 'unresolved');
  assert.throws(() => api.setTolerance(.003), /declared grid/);
  assert.equal(api.state.tau, .005, 'Rejected threshold changed declared value');

  for (const t of [0, .08, .24, .4, .5, .8, 1]) {
    elements['analytic-t'].value = t; elements['analytic-t'].events.input();
    assert(elements['analytic-readout'].textContent.includes(t.toFixed(2)));
    assert(!/NaN|undefined/.test(elements['analytic-chart'].innerHTML));
  }
  const changedRecord = records.find(record => record.audit.unresolved && record.audit.replacement_upper > 0 && record.audit.replacement_upper < .005 - 1e-8);
  assert(changedRecord, 'No record available for separate saved/displayed export verification');
  const negativeRecord = records.find(record => record.audit.unresolved && record.audit.necessity_lower > -.002 + 1e-8);
  assert(negativeRecord, 'No record available for negative-threshold display export verification');
  let exports = 0;
  for (const tau of [0, -.002, .005]) {
    const exportRecord = tau < 0 ? negativeRecord : changedRecord;
    select(exportRecord);
    api.setTolerance(tau); elements.export.events.click();
    assert(exportBlob instanceof Blob); assert(anchors.at(-1).clicked); assert(anchors.at(-1).download.endsWith('.json'));
    const exported = JSON.parse(await exportBlob.text());
    assert.equal(exported.declared_absolute_risk_tolerance, tau);
    const internalKind = expectedKind(exportRecord.audit, tau);
    const publicKind = tau < 0 && internalKind === 'necessity' ? 'all_removals_exceed_required_improvement' : internalKind;
    assert.equal(exported.displayed_verdict.kind, publicKind);
    assert.equal(exported.displayed_verdict.declared_absolute_risk_tolerance, tau);
    assert.equal(exported.displayed_verdict.all_removals_exceed_threshold, internalKind === 'necessity');
    assert.equal(exported.displayed_verdict.retention_necessity, tau >= 0 && internalKind === 'necessity');
    assert.equal(exported.displayed_verdict.retention_itself_meets_threshold, tau >= 0);
    assert(!('necessity' in exported.displayed_verdict), 'Public export must not inherit the internal necessity flag');
    assert.equal(exported.displayed_verdict.display_label, elements['audit-status'].textContent);
    assert.equal(exported.displayed_verdict.explanation, elements['audit-explanation'].textContent);
    if (tau < 0) {
      assert.equal(exported.displayed_verdict.display_label, 'No admissible removal meets the required improvement');
      assert(exported.displayed_verdict.explanation.includes('retention does not achieve that improvement either'));
      assert.equal(exported.displayed_verdict.kind, 'all_removals_exceed_required_improvement');
      assert.equal(exported.displayed_verdict.retention_itself_meets_threshold, false);
    }
    assert.equal(exported.saved_zero_threshold_classification.unresolved, true);
    assert.equal(exported.partial_audit.unresolved, true);
    assert.equal(exported.numerical_decision_margin, 1e-8);
    assert.equal(exported.partial_audit.replacement_upper, exportRecord.audit.replacement_upper);
    exports++;
  }
  assert.equal(JSON.stringify(api.data), originalData, 'Selector actions mutated stored study results');
  api.setTolerance(0);
  const preview = await browserPreview();
  const result = {
    javascript_syntax: 'passed', navigation_cases: records.length, rendered_decisions: kinds,
    default_tolerance: 0, threshold_grid: expectedGrid, threshold_render_checks: thresholdChecks,
    threshold_counts: thresholdCounts, strict_margin_boundary_checks: 11,
    threshold_monotonicity: 'passed for every source audit',
    optional_robust_minimum_diagnostics: optionalCount, zero_threshold_reference_model_ambiguity: zeroAmbiguity,
    positive_upper_within_positive_tolerance_renderings: positiveUpperReplacements,
    classifier_accesses_certificate_fields_only: 'passed with guarded properties',
    tolerance_grid_rejection: 'passed', saved_results_unchanged: 'passed',
    analytic_slider_cases: 7, selected_json_exports: exports,
    separate_saved_zero_and_displayed_verdict_export: 'passed', external_assets: externalAssets,
    negative_tolerance_excludes_removal_without_certifying_retention: 'passed in rendering and JSON display text',
    artifact_sha256: crypto.createHash('sha256').update(html).digest('hex'),
    browser_render_preview: preview,
    method: 'Node vm execution with a minimal DOM surface tests every original selector and every declared threshold; strict margin boundaries, monotonicity, certificate-only classification and exports are checked separately. Optional Chromium preview checks geometry and saves screenshots.'
  };
  fs.writeFileSync(path.join(base, 'results/policy_explorer_ui_verification.json'), JSON.stringify(result, null, 2) + '\n');
  console.log(JSON.stringify(result, null, 2));
}
main().catch(error => { console.error(error); process.exitCode = 1; });
