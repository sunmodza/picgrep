// The pack builder may only call a manifest valid when `picgrep install` accepts it and its terms can be queried.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { loadSite, readSite, attrValues, plain, SITE } from "./load.mjs";

const { app, catalog } = loadSite();
const SHA = "ab".repeat(32);
const VALID = {
  ...app.BUILDER_PRESETS.yolo, sha: SHA, "weight-url": "https://huggingface.co/acme/ppe/resolve/main/ppe_v1.onnx?download=true",
  activation: "", "box-format": ""
};
const build = (changes = {}) => app.buildPack({ ...VALID, ...changes });
const UNTOUCHED_PLUGIN = { ...app.BUILDER_PRESETS.plugin, sha: "", "input-size": "", activation: "", "box-format": "" };
const PLUGIN = { ...UNTOUCHED_PLUGIN, "weight-url": "http://127.0.0.1:8000/v1/picgrep/infer" };

/** Reads the small YAML subset that the builder writes. */
function parse(yaml) {
  const out = {};
  let key = null;
  let item = null;
  const scalar = (s) => { try { return JSON.parse(s); } catch { return s; } };
  for (const line of yaml.trimEnd().split("\n")) {
    let m;
    if ((m = line.match(/^(\w+):(?: (.*))?$/))) {
      key = m[1];
      out[key] = m[2] === undefined ? null : scalar(m[2]);
    } else if ((m = line.match(/^  - (?:(\w+): )?(.*)$/))) {
      out[key] ??= [];
      item = m[1] ? { [m[1]]: scalar(m[2]) } : null;
      out[key].push(item || scalar(m[2]));
    } else if (item && (m = line.match(/^    (\w+): (.*)$/))) {
      item[m[1]] = scalar(m[2]);
    } else {
      m = line.match(/^  ("(?:[^"\\]|\\.)*"|\w+): (.*)$/);
      assert.ok(m, `unexpected line: ${line}`);
      out[key] ??= {};
      out[key][scalar(m[1])] = scalar(m[2]);
    }
  }
  return out;
}

const TRICKY = ["PPE: hard hats and vests", "*fast* detector", "Detects issue #1 items", "@home", "- dash", "true", "1.0", 'say "hi" \\ bye', "{a}", "ภาพ"];

test("a complete form is valid", () => {
  const pack = build();
  assert.deepEqual(plain(pack.errors), []);
  assert.equal(pack.targetPath, "registry/packages/safety/ppe-v1/manifest.yaml");
  const m = parse(pack.yaml);
  assert.deepEqual(m.classes, ["hard_hat", "safety_vest", "forklift"]);
  assert.deepEqual(m.aliases, { helmet: "hard_hat", vest: "safety_vest" });
  assert.deepEqual(m.weights, [{ name: "ppe_v1.onnx", url: VALID["weight-url"], sha256: SHA }]);
});

test("free text survives the trip through YAML", () => {
  for (const text of TRICKY) {
    const m = parse(build({ desc: text, license: text, version: text, vocab: `${text.replace(/[,:]/g, " ")}`, aliases: "" }).yaml);
    assert.equal(m.description, text);
    assert.equal(m.license, text);
    assert.equal(m.version, text);
    assert.equal(m.classes[0], text.replace(/[,:]/g, " ").trim());
  }
});

test("untouched presets ask for the real model instead of looking valid", () => {
  for (const name of ["yolo", "classifier"]) {
    const { errors } = app.buildPack({ ...app.BUILDER_PRESETS[name], sha: "", activation: "", "box-format": "" });
    assert.equal(errors.length, 2, name);
    assert.match(errors[0], /placeholder weight URL/);
  }
  const { errors } = app.buildPack(UNTOUCHED_PLUGIN);
  assert.equal(errors.length, 1);
  assert.match(errors[0], /endpoint of your adapter/);
  assert.deepEqual(plain(app.buildPack(PLUGIN).errors), []);
  // Switching the first template to a plugin must not turn its example URL into an endpoint or a command.
  for (const runner of app.RUNNERS_BY_ROLE.open_vocab) {
    const switched = app.buildPack({ ...PLUGIN, runner, "weight-url": app.BUILDER_PRESETS.yolo["weight-url"] });
    assert.match(switched.errors[0], /placeholder/, runner);
  }
  assert.doesNotMatch(readSite("submit.html"), /VALID MANIFEST|e3b0c44/);
});

test("unusable packs are rejected", () => {
  const cases = [
    [{ id: "bad id" }, /must match/],
    [{ id: "a/b..c" }, /cannot be used/],
    [{ id: "a/con" }, /cannot be used/],
    [{ id: "bundle/mine" }, /cannot be used/],
    [{ id: "yolo/coco" }, /already exists/],
    [{ sha: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" }, /empty file/],
    [{ sha: "abc" }, /64 hex/],
    [{ "weight-url": "http://example.com/a.onnx" }, /https/],
    [{ "weight-url": "https://example.com/models/" }, /file name/],
    [{ vocab: "", aliases: "" }, /List the classes/],
    [{ aliases: "helmet:hat" }, /points to `hat`/],
    [{ aliases: "helmet" }, /must look like/],
    [{ aliases: "forklift:hard_hat" }, /hides/],
    [{ vocab: "near", aliases: "" }, /not a lower-case query word/],
    [{ "input-size": "" }, /input_size/],
    [{ "input-size": "0" }, /input_size/],
    [{ "input-size": "640x" }, /input_size/],
    [{ "input-size": "640x9000" }, /at most 8192/],
    [{ role: "classifier" }, /cannot fill the role/],
    [{ role: "open_vocab" }, /cannot fill the role/]
  ];
  for (const [changes, message] of cases) {
    const { errors } = build(changes);
    assert.equal(errors.length, 1, `${JSON.stringify(changes)}: ${errors.join(" ")}`);
    assert.match(errors[0], message);
  }
});

test("names that cannot be typed get a suggestion or need an alias", () => {
  const { errors } = build({ vocab: "Hard Hat, Safety-Vest, 123", aliases: "" });
  assert.deepEqual(plain(errors.map((e) => e.match(/Try `([^`]*)`/)?.[1] ?? null)), ["hard_hat", "safety-vest", null]);
  assert.deepEqual(plain(build({ vocab: "Hard Hat", aliases: "hard_hat:Hard Hat" }).errors), []);
  // Releases up to 0.3.6 cannot query a name that starts with a digit, later ones can.
  const digit = build({ vocab: "1girl, 3d-printer", aliases: "one_girl:1girl" });
  assert.deepEqual(plain(digit.errors), []);
  assert.equal(digit.warnings.length, 1);
  assert.match(digit.warnings[0], /0\.3\.6 and older cannot query `3d-printer`/);
});

// Expected answers of Manifest::is_commercial_friendly for a manifest without the `commercial_use` flag.
const LICENSES = {
  "Apache-2.0": true, "Apache 2.0": true, Apache2: true, MIT: true, "MIT Licence": true, "MIT OR Apache-2.0": true,
  "BSD-3-Clause": true, BSD3: true, "0BSD": true, "MPL-2.0": true, "CC0-1.0": true, Zlib: true, Unlicense: true, ISC: true, NCSA: true,
  Proprietary: false, "GPL-3.0": false, "GPL-2.0 AND MIT": false, GPLv3: false, "AGPL-3.0": false, "AGPL-3.0 OR MIT": false, "LGPL-3.0": false,
  "CC-BY-NC-4.0": false, "CC BY 4.0": false, "Research-Only": false, "MIT (research use)": false,
  "NVIDIA-NonCommercial": false, "MIT, non commercial": false, "NVIDIA Limited License": false, "Permission granted": false,
  "Apache-2.0 for evaluation": false, "smithy": false
};

test("commercial_use follows Manifest::is_commercial_friendly", () => {
  for (const [license, ok] of Object.entries(LICENSES)) {
    const pack = build({ license });
    assert.equal(parse(pack.yaml).commercial_use, ok, license);
    assert.equal(pack.warnings.length, ok ? 0 : 1, license);
  }
});

test("plugin commands are kept as typed", () => {
  const stdio = (command) => app.buildPack({ ...PLUGIN, runner: "plugin/stdio", "weight-url": command });
  const uv = parse(stdio('uv run --with torch python "my server.py"').yaml).plugin;
  assert.deepEqual(uv, { transport: "stdio", env_type: "uv_venv", command: ["uv", "run", "--with", "torch", "python", "my server.py"] });
  assert.equal(parse(stdio("node server.js").yaml).plugin.env_type, undefined);
  for (const command of ["", "http://127.0.0.1:8000/v1"]) assert.match(stdio(command).errors[0], /command that starts/);
  assert.match(app.buildPack({ ...PLUGIN, "weight-url": "uv run x" }).errors[0], /endpoint/);
});

test("the form offers every Tier-1 runner except the documented ones", () => {
  const source = fs.readFileSync(path.join(SITE, "../crates/picgrep-registry/src/custom.rs"), "utf8");
  const tier1 = [...source.match(/TIER1_ONNX_RUNNERS[^=]*=\s*&\[([^\]]*)\]/)[1].matchAll(/"([^"]+)"/g)].map((m) => m[1]);
  const needMoreFiles = ["onnx-ocr", "onnx-clip", "onnx-siglip"];
  const html = readSite("submit.html");
  const options = (id) => attrValues(html.match(new RegExp(`<select id="${id}">[\\s\\S]*?</select>`))[0], "value");
  const offered = options("pb-runner");
  assert.deepEqual(offered.filter((r) => !r.startsWith("plugin/")).sort(), tier1.filter((r) => !needMoreFiles.includes(r)).sort());
  assert.deepEqual(options("pb-role").sort(), Object.keys(app.RUNNERS_BY_ROLE).sort());
  assert.deepEqual([...new Set(Object.values(app.RUNNERS_BY_ROLE).flat())].sort(), offered.sort());
  for (const p of catalog.packs.filter((x) => !x.runner.startsWith("builtin/") && !needMoreFiles.includes(x.runner))) {
    assert.ok(app.RUNNERS_BY_ROLE[p.role].includes(p.runner), p.id);
  }
});

test("the suggested input size is filled in for every runner", () => {
  for (const runner of Object.values(app.RUNNERS_BY_ROLE).flat()) {
    const size = app.defaultInputSize(runner);
    assert.equal(size === "", runner.startsWith("plugin/"), runner);
    if (size) assert.match(build({ "input-size": size }).yaml, new RegExp(`^input_size: \\[${size}, ${size}\\]$`, "m"), runner);
  }
  assert.deepEqual(["onnx-yolo", "onnx-seg", "onnx-classifier"].map(app.defaultInputSize), ["640", "512", "224"]);
  for (const preset of Object.values(app.BUILDER_PRESETS)) assert.equal(preset["input-size"] ?? "", app.defaultInputSize(preset.runner));
});

test("runner options reach the manifest", () => {
  const size = (text, runner) => build({ runner, "input-size": text }).yaml.match(/^input_size: .*$/m)[0];
  assert.equal(size("192", "onnx-pose"), "input_size: [192, 192]");
  assert.equal(size("640 x 480", "onnx-detr"), "input_size: [640, 480]");
  assert.doesNotMatch(app.buildPack(PLUGIN).yaml, /input_size/);
  const detr = parse(build({ runner: "onnx-detr", activation: "sigmoid", "box-format": "cxcywh" }).yaml).preprocess;
  assert.deepEqual(detr, { color_order: "rgb", scale: "unit", activation: "sigmoid", box_format: "cxcywh" });
  const yolox = parse(build({ color: "bgr", scale: "raw255" }).yaml).preprocess;
  assert.deepEqual([yolox.letterbox_align, yolox.decode_grid], ["top_left", true]);
  const pose = parse(build({ runner: "onnx-pose", vocab: "person", aliases: "raised:hands_up" }).yaml);
  assert.deepEqual([pose.classes, pose.tags.length], [["person"], 8]);
  const poseTags = new Set(catalog.packs.find((p) => p.id === "pose/movenet").tags);
  assert.deepEqual(new Set(pose.tags), poseTags);
});

// Optional: PICGREP_BIN=<picgrep> installs the generated manifests into a temporary home.
test("picgrep accepts every manifest that the form calls valid", { skip: !process.env.PICGREP_BIN && "set PICGREP_BIN to run" }, () => {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), "picgrep-builder-"));
  try {
    const packs = [build(), app.buildPack(PLUGIN), app.buildPack({ ...PLUGIN, runner: "plugin/stdio", "weight-url": 'uv run "my server.py"' })];
    for (const text of TRICKY) packs.push(build({ desc: text, license: text, vocab: text.replace(/[,:]/g, " "), aliases: `thing:${text.replace(/[,:]/g, " ")}` }));
    for (const [role, runners] of Object.entries(app.RUNNERS_BY_ROLE)) {
      if (role !== "open_vocab") for (const runner of runners) packs.push(build({ role, runner }));
    }
    for (const pack of packs) {
      assert.deepEqual(plain(pack.errors), []);
      const file = path.join(home, "manifest.yaml");
      fs.writeFileSync(file, pack.yaml);
      const out = execFileSync(process.env.PICGREP_BIN, ["install", file, "--manifest-only"], {
        encoding: "utf8", env: { ...process.env, PICGREP_HOME: path.join(home, "home"), PICGREP_OFFLINE: "1" }
      });
      assert.match(out, new RegExp(pack.id), pack.yaml);
    }
  } finally {
    fs.rmSync(home, { recursive: true, force: true });
  }
});

// Needs a binary with the whole-word license rule, so it is part of the optional comparison too.
test("picgrep gives the same answer for every license", { skip: !process.env.PICGREP_BIN && "set PICGREP_BIN to run" }, () => {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), "picgrep-license-"));
  try {
    const file = path.join(home, "manifest.yaml");
    for (const [license, ok] of Object.entries(LICENSES)) {
      fs.writeFileSync(file, build({ license }).yaml.replace(/^commercial_use: .*\n/m, ""));
      const out = execFileSync(process.env.PICGREP_BIN, ["install", file, "--manifest-only"], {
        encoding: "utf8", env: { ...process.env, PICGREP_HOME: path.join(home, "home"), PICGREP_OFFLINE: "1" }
      });
      assert.equal(out.includes("commercial-ok"), ok, `${license}: ${out}`);
    }
  } finally {
    fs.rmSync(home, { recursive: true, force: true });
  }
});
