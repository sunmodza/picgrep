// Checks on the registry data and on its copy for the website. Run: node --test registry/tests/registry.test.mjs

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { CATALOG_PATH, loadRegistry, parseCatalog, parseYaml, renderCatalog } from "../../scripts/sync_catalog.mjs";

const repoFile = (rel) => fileURLToPath(new URL(`../../${rel}`, import.meta.url));
const readText = (file) => fs.readFileSync(file, "utf8").replace(/\r\n/g, "\n");

const registry = loadRegistry();
const manifests = registry.manifests.map((m) => m.data);
const catalogText = readText(CATALOG_PATH);
const catalog = parseCatalog(catalogText);

// Same rule as the identifiers in crates/picgrep-dsl/src/lexer.rs.
const IDENTIFIER = /^[A-Za-z_][A-Za-z0-9_]*(-[A-Za-z0-9_]+)*$/;

const COCO_80 = `person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign
  parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie suitcase
  frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard surfboard tennis_racket bottle
  wine_glass cup fork knife spoon bowl banana apple sandwich orange broccoli carrot hot_dog pizza donut cake chair
  couch potted_plant bed dining_table toilet tv laptop mouse remote keyboard cell_phone microwave oven toaster sink
  refrigerator book clock vase scissors teddy_bear hair_drier toothbrush`.split(/\s+/);

test("the YAML reader understands the subset that the manifests use", () => {
  const text = [
    "# comment",
    "id: a/b   # trailing",
    'quoted: "x: y # z"',
    "single: 'it''s'",
    "ver: 1.0.0",
    "num: 0.40",
    "flag: false",
    "flow: [640, 640]",
    'cmd: ["a b", "c,d", e]',
    "none: []",
    "empty: {}",
    "map:",
    "  k: v",
    "  1girl: solo",
    "list:",
    "  - 1girl",
    "  - two words",
    "files:",
    "  - name: x",
    "    url: https://example.com/a#b",
    "  - name: y"
  ].join("\r\n");
  assert.deepEqual(parseYaml(text), {
    id: "a/b",
    quoted: "x: y # z",
    single: "it's",
    ver: "1.0.0",
    num: 0.4,
    flag: false,
    flow: [640, 640],
    cmd: ["a b", "c,d", "e"],
    none: [],
    empty: {},
    map: { k: "v", "1girl": "solo" },
    list: ["1girl", "two words"],
    files: [{ name: "x", url: "https://example.com/a#b" }, { name: "y" }]
  });
});

test("the YAML reader rejects what it does not support", () => {
  const unsupported = [
    "",
    "a: |\n  text",
    "a: &anchor b",
    "a: *anchor",
    "a: !tag b",
    "a: {b: c}",
    "a: [1, [2]]",
    "a: [1,\n  2]",
    "a: b: c",
    'a: "open',
    "a: 'open",
    "a: null",
    "a: Yes: no",
    "a: True",
    "a: 007",
    "a: 1e5",
    "a:",
    "a: 1\na: 2",
    "a: one\n  two",
    "a:\n- b",
    "a:\n\t- b",
    "a:\n  - b\n    - c",
    "---\na: 1",
    "? a"
  ];
  for (const text of unsupported) assert.throws(() => parseYaml(text, "t.yaml"), /^Error: t\.yaml:\d+: /, text);
});

test("vocabulary is unique, reachable, and can be typed in a query", () => {
  for (const m of manifests) {
    const aliases = m.aliases ?? {};
    for (const key of ["classes", "tags"]) {
      assert.equal(new Set(m[key]).size, (m[key] ?? []).length, `${m.id}: duplicate entries in ${key}`);
    }
    const terms = new Set([...(m.classes ?? []), ...(m.tags ?? [])]);
    for (const [alias, target] of Object.entries(aliases)) {
      assert.ok(terms.has(target), `${m.id}: alias \`${alias}\` points to unknown \`${target}\``);
      assert.ok(!terms.has(alias), `${m.id}: alias \`${alias}\` hides a class or tag of the same name`);
      assert.match(alias, IDENTIFIER, `${m.id}: alias cannot be typed`);
    }
    for (const term of terms) {
      assert.doesNotMatch(term, /^coco_class_\d+$/, `${m.id}: placeholder class`);
      const typable = [term, ...Object.keys(aliases).filter((a) => aliases[a] === term)].some((t) => IDENTIFIER.test(t));
      assert.ok(typable, `${m.id}: \`${term}\` needs an alias, because a query cannot contain it`);
    }
  }
});

test("COCO packs list the COCO classes in order", () => {
  const coco80 = manifests.filter((m) => m.classes?.length === 80);
  assert.equal(coco80.length, 6);
  for (const m of coco80) {
    assert.deepEqual(m.classes.map((c) => (c === "sofa" ? "couch" : c)), COCO_80, m.id);
    assert.equal(m.aliases.coco_class_43, "knife", m.id);
    assert.equal(m.aliases.coco_class_76, "scissors", m.id);
  }
  const rfdetr = manifests.find((m) => m.id === "detr/rfdetr");
  assert.equal(rfdetr.classes.length, 91);
  assert.deepEqual(rfdetr.classes.filter((c) => !c.startsWith("coco_unused_")), COCO_80);
});

test("licenses follow the notices inside the weight files", () => {
  const find = (id) => manifests.find((m) => m.id === id);
  // All five come from Ultralytics or a fork of it.
  for (const id of ["face/yolo", "pose/yolo", "safety/fire-smoke", "plate/anpr", "doc/layout"]) {
    assert.equal(find(id).license, "AGPL-3.0", id);
    assert.equal(find(id).commercial_use, false, id);
  }
  assert.match(find("vllm/gemma3-vision").description, /Gemma Terms of Use/);
});

test("Tier-2 packs say that they need an adapter and cannot load code from the searched folder", () => {
  const plugins = manifests.filter((m) => m.plugin);
  assert.equal(plugins.length, 4);
  for (const m of plugins) {
    assert.match(m.description, /^Protocol template .*your own adapter/, m.id);
    const command = m.plugin.command ?? [];
    if (command.includes("python")) assert.ok(command.includes("-I"), `${m.id}: python needs -I`);
    if (command[0] === "uv") {
      assert.ok(command.includes("--no-project") && command.includes("--no-config"), `${m.id}: uv reads the current folder`);
    }
  }
});

test("CONTRIBUTING.md names every runner in use", () => {
  const guide = readText(repoFile("registry/CONTRIBUTING.md"));
  for (const { id, runner } of manifests) {
    if (!runner.startsWith("builtin/")) assert.ok(guide.includes(runner), `${runner} (${id})`);
  }
});

test("catalog.js matches the registry", () => {
  assert.equal(renderCatalog(registry, catalog), catalogText, "stale, run: node scripts/sync_catalog.mjs");
  const check = spawnSync(process.execPath, [repoFile("scripts/sync_catalog.mjs"), "--check"]);
  assert.equal(check.status, 0);
  for (const p of catalog.packs) {
    assert.equal(p.manifest_yaml, readText(repoFile(`registry/packages/${p.id}/manifest.yaml`)), p.id);
  }
  // release.yml replaces the first `"version": "..."` of the file.
  assert.equal(catalogText.match(/"version":\s*"([^"]*)"/)[1], catalog.version);
});

test("a new run keeps hand-written fields and follows added and removed packs", () => {
  const added = { data: { ...manifests[0], id: "new/pack", tags: ["fresh"], classes: [] }, yaml: "id: new/pack\n" };
  const [removed, ...rest] = registry.manifests;
  const edited = structuredClone(catalog);
  edited.version = "9.9.9";
  edited.packs.reverse();
  edited.packs[0].examples = ["hand written"];
  edited.packs[0].license = "overwritten";
  const next = parseCatalog(renderCatalog({ manifests: [added, ...rest], bundles: registry.bundles }, edited));

  assert.equal(next.version, "9.9.9");
  assert.deepEqual(next.useCases, catalog.useCases);
  assert.deepEqual(next.packs[0].examples, ["hand written"]);
  assert.equal(next.packs[0].license, catalog.packs.at(-1).license);
  assert.deepEqual(
    next.packs.map((p) => p.id),
    [...edited.packs.map((p) => p.id).filter((id) => id !== removed.data.id), "new/pack"]
  );
  assert.deepEqual(next.packs.at(-1).examples, ["fresh"]);
});

test("catalog examples are queries", () => {
  for (const p of catalog.packs) {
    for (const example of p.examples) {
      assert.doesNotMatch(example, /(^|\s)--/, `${p.id}: \`${example}\` is a command line`);
      const words = example.replace(/"[^"]*"|\/(\\.|[^/\\])*\//g, "");
      assert.doesNotMatch(words, /(^|[\s(:-])\d/, `${p.id}: \`${example}\` has a word that starts with a digit`);
    }
  }
});

test("use cases install what they show", () => {
  const packs = new Map(catalog.packs.map((p) => [p.id, p]));
  const bundles = new Map(catalog.bundles.map((b) => [`@bundle/${b.name}`, b.packages]));
  for (const uc of catalog.useCases) {
    const targets = uc.install_cmd.split("&&").map((command) => command.trim().split(/\s+/).at(-1));
    const installed = new Set(targets.flatMap((t) => bundles.get(t) ?? [t]));
    for (const id of uc.packs) {
      assert.ok(packs.has(id), `${uc.id}: unknown pack ${id}`);
      if (packs.get(id).is_ecosystem) {
        assert.notEqual(uc.support, "full", `${uc.id}: ${id} needs an external server`);
      } else {
        assert.ok(id.startsWith("core/") || installed.has(id), `${uc.id}: ${id} is not installed by: ${uc.install_cmd}`);
      }
    }
  }
});
