// What the pages show and copy has to match the catalog and the commands of the CLI.
import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { loadSite, readSite, attrValues, decodeHtml, plain, PAGES } from "./load.mjs";

const { app, catalog, element } = loadSite();

const render = (fn, id) => { fn(); return element(id).innerHTML; };
const modal = (id) => render(() => app.openPackModal(id), "pack-modal-body");

test("single-quoted commands reach the program unchanged in a POSIX shell", (t) => {
  const quoted = ['text:/TOTAL\\s+\\$?\\d+/', 'text:"Error 500" wearing_helmet', "text:\"it's $HOME `x`\"", ...catalog.useCases.map((u) => u.query)];
  assert.equal(app.shellQuote("it's", "posix"), "'it'\\''s'");
  let run;
  try {
    run = (arg) => execFileSync("sh", ["-c", `printf %s ${app.shellQuote(arg, "posix")}`], { encoding: "utf8" });
    run("x");
  } catch {
    t.diagnostic("no POSIX shell found");
    return;
  }
  for (const query of quoted) assert.equal(run(query), query);
});

test("PowerShell commands escape embedded quotes for Windows PowerShell 5.1", () => {
  assert.equal(app.shellQuote("-blur cat", "powershell"), "'-blur cat'");
  assert.equal(app.shellQuote('text:"Error 500"', "powershell"), "'text:\\\"Error 500\\\"'");
  assert.equal(app.shellQuote("it's", "powershell"), "'it''s'");
  assert.equal(app.shellQuote("it\u2019s \u2018a\u201A \u201B", "powershell"), "'it\u2019\u2019s \u2018\u2018a\u201A\u201A \u201B\u201B'");
  assert.equal(app.shellQuote('text:"a\\"b"', "powershell"), "'text:\\\"a\\\\\\\"b\\\"'");
  assert.equal(app.shellChain("picgrep install a/b && picgrep install c/d", "powershell"), "picgrep install a/b; picgrep install c/d");
});

test("Windows PowerShell 5.1 hands the query over unchanged", { skip: process.platform !== "win32" && "Windows only" }, () => {
  for (const query of ['text:"Error 500" wearing_helmet', "text:/TOTAL\\s+\\$?\\d+/", 'text:"a\\"b"', "text:\"it's\"", 'text:"it\u2019s" clip:"\u2018a\u2019 \u201Ab\u201B"', "cat{2} on sofa"]) {
    const command = `& '${process.execPath.replace(/'/g, "''")}' -e 'process.stdout.write(encodeURIComponent(process.argv[1]))' -- ${app.shellQuote(query, "powershell")}`;
    const out = execFileSync("powershell.exe", ["-NoProfile", "-NonInteractive", "-EncodedCommand", Buffer.from(command, "utf16le").toString("base64")], { encoding: "utf8", stdio: "pipe" });
    assert.equal(decodeURIComponent(out.trim()), query);
  }
});

// The same cases as in crates/picgrep-dsl/src/lib.rs and crates/picgrep-engine/src/advisor.rs.
test("a query for PowerShell has no double quotes around a printed text", () => {
  const cases = {
    'text:"Exit sign" sofa': "'text:/Exit sign/ sofa'",
    '-text:"a.b"~0.5{2} @top | text: "50%"': "'-text:/a\\.b/~0.5{2} @top | text: /50%/'",
    'text:"INV-1/2"': "'text:/INV\\-1\\/2/'",
    'text:"it\'s"': "'text:/it''s/'",
    'text:"it\u2019s"': "'text:/it\u2019\u2019s/'",
    'text:"say \\"hi\\""': "'text:/say \\x22hi\\x22/'",
    'clip:"a dog"': "'clip:\\\"a dog\\\"'"
  };
  for (const [query, expected] of Object.entries(cases)) {
    assert.equal(app.shellQuery(query, "powershell"), expected);
    assert.equal(app.shellQuery(query, "posix"), app.shellQuote(query, "posix"));
  }
  const note = /PowerShell 7\.3/;
  app.state.shell = "powershell";
  app.state.planQuery = 'clip:"a dog"';
  assert.match(render(app.renderPlan, "planner-output"), note);
  app.state.planQuery = 'text:"Error 500"';
  assert.doesNotMatch(render(app.renderPlan, "planner-output"), note);
  app.state.shell = "posix";
});

test("the planner shows quoted commands and an error banner", () => {
  app.state.planQuery = 'text:"Error 500" wearing_helmet';
  for (const shell of ["posix", "powershell"]) {
    app.state.shell = shell;
    const html = decodeHtml(render(app.renderPlan, "planner-output"));
    assert.ok(html.includes(`picgrep plan ${app.shellQuery(app.state.planQuery, shell)}`), shell);
    assert.ok(html.includes(`candidates.jpg ${app.shellQuery('text:"Error 500"', shell)} ./images`), shell);
  }
  app.state.shell = "posix";
  app.state.planQuery = "cat.dog";
  let html = render(app.renderPlan, "planner-output");
  assert.match(html, /INVALID QUERY/);
  assert.doesNotMatch(html, /picgrep install|vllm/i);
  app.state.planQuery = "cat on";
  html = render(app.renderPlan, "planner-output");
  assert.match(html, /INCOMPLETE QUERY/);
  assert.doesNotMatch(html, /plan-banner fix/);
  app.state.planQuery = '<img src=x onerror="alert(1)">';
  assert.doesNotMatch(render(app.renderPlan, "planner-output"), /<img/);
});

test("every pack card copies the install command of its own pack", () => {
  const html = render(app.renderPacks, "pack-grid");
  const copies = attrValues(html, "data-copy");
  assert.equal(copies.length, catalog.packs.length);
  catalog.packs.forEach((p, i) => {
    const expected = [`picgrep install ${p.id}`].concat(p.is_ecosystem ? [`picgrep trust ${p.id}`] : []);
    assert.deepEqual(copies[i].split("\n"), expected);
  });
  assert.equal((html.match(/6,623 chars/g) || []).length,
    catalog.packs.filter((p) => p.assets.some((a) => a.name === "ppocr_keys_v1.txt")).length);
});

test("every role tab of the pack hub finds packs", () => {
  const roles = attrValues(readSite("packs.html"), "data-pack-role");
  assert.ok(roles.includes("vlm"));
  for (const role of roles) {
    app.state.packRole = role;
    const shown = attrValues(render(app.renderPacks, "pack-grid"), "data-copy").length;
    const expected = catalog.packs.filter((p) => role === "all" || (role === "vlm" ? p.is_ecosystem : p.role === role)).length;
    assert.ok(expected > 0 && shown === expected, `${role}: ${shown} of ${expected}`);
  }
  app.state.packRole = "all";
});

test("the pack dialog shows all terms, real sizes and its own commands", () => {
  for (const p of catalog.packs) {
    const html = modal(p.id);
    assert.doesNotMatch(html, /undefined|\bnull\b|\(0 MB\)|NaN/, p.id);
    const terms = new Set([...p.classes, ...p.tags]);
    if (terms.size) assert.ok(html.includes(`Vocabulary (${terms.size})`), p.id);
    const copies = attrValues(html, "data-copy");
    assert.ok(copies.includes(`picgrep install ${p.id}`), p.id);
    assert.equal(copies.includes(`picgrep trust ${p.id}`), p.is_ecosystem, p.id);
    assert.equal(/Protocol template/.test(html), p.is_ecosystem, p.id);
    assert.ok(html.includes(`/blob/main/registry/packages/${p.id}/manifest.yaml`), p.id);
    // A shortened manifest under the real file name is worse than none.
    if (p.manifest_yaml) assert.ok(copies.includes(p.manifest_yaml), p.id);
    else assert.doesNotMatch(html, /Copy YAML/, p.id);
  }
});

test("file sizes add up to the download size of the pack", () => {
  assert.equal(app.formatSize({ size_bytes: 26249 }), "26 KB");
  assert.equal(app.formatSize({ size_bytes: 35887020 }), "34.2 MB");
  assert.equal(app.formatSize({ size_mb: 0 }), "");
  for (const p of catalog.packs) {
    const files = [...p.weights, ...p.assets];
    if (!files.every((f) => f.size_bytes)) continue;
    const mb = files.reduce((sum, f) => sum + f.size_bytes, 0) / 1048576;
    assert.ok(Math.abs(mb - p.download_mb) < 0.1, `${p.id}: ${mb} and ${p.download_mb}`);
  }
});

test("counts in tiles and pages come from the catalog", () => {
  const stats = app.registryStats();
  const terms = new Set(catalog.packs.flatMap((p) => [...p.classes, ...p.tags, ...Object.keys(p.aliases)]));
  assert.equal(stats.terms, terms.size);
  assert.equal(stats.pinned + stats.builtin + stats.templates, catalog.packs.length);
  const tiles = render(app.renderRegistryStats, "registry-stats");
  for (const n of [stats.packs, stats.terms, stats.pinned, catalog.bundles.length]) assert.ok(tiles.includes(`>${n}`), String(n));

  let seen = 0;
  for (const page of PAGES) {
    const html = readSite(page);
    const check = (pattern, expected) => {
      for (const m of html.matchAll(pattern)) {
        seen++;
        assert.equal(Number(m[1]), expected, `${page}: ${m[0]}`);
      }
    };
    check(/(\d+) (?:picgrep |model )?packs\b/gi, stats.packs);
    check(/Packs \((\d+)\)/g, stats.packs);
    check(/(\d+) (?:curated )?bundles/gi, catalog.bundles.length);
    check(/Bundles \((\d+)\)/g, catalog.bundles.length);
    check(/(\d+) (?:SHA-256-)?pinned/g, stats.pinned);
    check(/(\d+) built-in/g, stats.builtin);
    check(/(\d+) Tier-2 templates/g, stats.templates);
    assert.doesNotMatch(html, /\d+ (?:zero-code|SHA-256 verified|verified) ONNX/i, page);
  }
  assert.ok(seen > 20);
});

test("every tab has a pane, and every pane a tab", () => {
  for (const page of PAGES) {
    const html = readSite(page);
    for (const kind of ["bench", "diagram", "hub"]) {
      assert.deepEqual(attrValues(html, `data-${kind}-tab`).sort(), attrValues(html, `data-${kind}-pane`).sort(), `${page}: ${kind}`);
    }
  }
  const tabs = attrValues(readSite("benchmarks.html"), "data-bench-tab").length;
  assert.match(readSite("index.html"), new RegExp(`Full Benchmarks \\(${tabs} Sections\\)`));
});

test("every CSS variable in use is defined", () => {
  const css = readSite("styles.css");
  const defined = new Set([...css.matchAll(/(--[\w-]+)\s*:/g)].map((m) => m[1]));
  for (const file of [...PAGES, "styles.css", "app.js"]) {
    for (const [, name] of readSite(file).matchAll(/var\((--[\w-]+)/g)) assert.ok(defined.has(name), `${file}: ${name}`);
  }
});

test("the copied benchmark commands are the ones shown", () => {
  const html = readSite("benchmarks.html");
  const box = decodeHtml(html.match(/id="reproduce-commands">([^<]*)</)[1]);
  const shown = box.split("\n").map((line) => line.replace(/\s+#.*$/, ""));
  const copied = attrValues(html, "data-copy").find((c) => c.includes("cache clear"));
  assert.deepEqual(copied.split("\n"), shown);
  assert.match(box, /cache clear\s+# .*whole/);
});

test("the benchmarks page does not contradict itself or promise GPU support", () => {
  const html = readSite("benchmarks.html");
  assert.doesNotMatch(html, /only 44/);
  assert.doesNotMatch(html, /DirectML|CUDA|CoreML/);
});

test("every form field, search box and dialog has a name", () => {
  for (const page of PAGES) {
    const html = readSite(page);
    for (const [tag] of html.matchAll(/<(?:input|select|textarea)\b[^>]*>/g)) {
      const [id] = attrValues(tag, "id");
      const labelled = /\saria-label="/.test(tag) || html.includes(`<label for="${id}"`) ||
        new RegExp(`<label[^>]*>\\s*<input[^>]*id="${id}"`).test(html);
      assert.ok(labelled, `${page}: ${tag}`);
    }
  }
  assert.match(readSite("packs.html"), /role="dialog"[^>]*aria-labelledby="pack-modal-title"/);
  const html = modal("yolo/coco");
  assert.match(html, /id="pack-modal-title"/);
  assert.match(html, /id="modal-close-btn"[^>]*aria-label="Close"/);
  assert.match(html, /id="modal-vocab-filter"[^>]*aria-label=/);
});

test("the dialog takes focus and gives it back", () => {
  const focused = [];
  const opener = { isConnected: true, focus: () => focused.push("opener") };
  const site = loadSite({ document: { activeElement: opener } });
  site.element("modal-close-btn").focus = () => focused.push("close");
  site.app.openPackModal("yolo/coco");
  assert.ok(site.element("pack-modal").classList.contains("open"));
  site.app.closePackModal();
  assert.ok(!site.element("pack-modal").classList.contains("open"));
  assert.deepEqual(focused, ["close", "opener"]);
});

test("dim text keeps a contrast of 4.5 on every background", () => {
  const css = readSite("styles.css");
  const color = (name) => css.match(new RegExp(`${name}: #([0-9a-f]{6})`))[1].match(/../g).map((h) => parseInt(h, 16) / 255);
  const luminance = (rgb) => rgb.map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4))
    .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
  for (const bg of ["--bg", "--bg-elev", "--bg-card"]) {
    const ratio = (luminance(color("--text-dim")) + 0.05) / (luminance(color(bg)) + 0.05);
    assert.ok(ratio >= 4.5, `${bg}: ${ratio.toFixed(2)}`);
  }
});

test("copy buttons restore their label and admit failure", () => {
  const timers = [];
  const overrides = {
    setTimeout: (fn) => timers.push(fn),
    clearTimeout: (id) => { if (id) timers[id - 1] = null; }
  };
  const button = () => ({ textContent: "Copy", dataset: {} });
  const ok = button();
  const site = loadSite(overrides);
  site.app.copyText("x", ok);
  site.app.copyText("x", ok);
  assert.equal(ok.textContent, "Copied!");
  assert.deepEqual(timers.map(Boolean), [false, true]);
  timers[1]();
  assert.equal(ok.textContent, "Copy");

  for (const execCommand of [() => false, () => { throw new Error("blocked"); }]) {
    const failed = button();
    loadSite({ ...overrides, document: { execCommand } }).app.copyText("x", failed);
    assert.equal(failed.textContent, "Copy failed");
  }
});
