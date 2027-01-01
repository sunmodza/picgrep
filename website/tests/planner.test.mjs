// The query planner has to say what `picgrep plan` says: same syntax errors, packs, readiness and pre-filter.
import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { loadSite, readSite, attrValues, plain } from "./load.mjs";

const { app, catalog } = loadSite();
const CORE = ["core/quality", "core/color"];
const STARTER = [...CORE, "yolo/coco", "ocr/rapid"];
const plan = (query, installed = CORE) => app.adviseQueryClient(query, new Set(installed));
const ids = (packs) => packs.map((p) => p.id).sort();
const presets = attrValues(readSite("planner.html"), "data-plan");
const normalize = (query) => app.formatQuery(app.parseQuery(query));
const kinds = (query) => app.tokenizeQuery(query).map((t) => t.kind).join(" ");

test("the tokenizer reads quantifiers, prefixes and literals like lexer.rs", () => {
  assert.equal(kinds("-blur person{3,}"), "minus ident ident lbrace number comma rbrace eof");
  assert.equal(kinds('-text:"a, b | c)"'), "minus ident colon string eof");
  assert.equal(kinds("text:/a\\/b c/"), "ident colon regex eof");
  assert.equal(kinds("left-of cat-"), "ident ident minus eof");
  assert.equal(kinds("1girl solo"), "ident ident eof");
  assert.equal(app.tokenizeQuery('"a\\"b\\\\c\\n\\d\\ก"')[0].value, 'a"b\\c\n\\d\\ก');
  assert.equal(app.tokenizeQuery("/a\\/b\\d/")[0].value, "a/b\\d");
});

test("valid queries parse and print back to the same meaning", () => {
  const queries = {
    "-blur person{3,}": "-blur person{3,}",
    "person{2}@top": "person{2} @top",
    "cat+dog": "cat+ dog",
    "cat + dog": "cat dog",
    "(cat | dog){2}": "(cat | dog){2}",
    "cat~0.7{2}": "cat~0.7{2}",
    "cat{2}~0.7": "cat~0.7{2}",
    "text:/x/{2}~0.5": "text:/x/~0.5{2}",
    "@center person": "person @center",
    "-text:\"Draft\" invoice": "-text:\"Draft\" invoice",
    'vllm:"a \\"red\\" car"': 'vllm:"a \\"red\\" car"',
    "text:/a\\/b/": "text:/a\\/b/",
    "person~0.755": "person~0.755",
    "cat?, dog*": "cat? dog*"
  };
  for (const [query, printed] of Object.entries(queries)) {
    assert.equal(normalize(query), printed, query);
    assert.equal(normalize(printed), printed, `printing ${printed} twice`);
  }
});

test("invalid queries report the same error code as the CLI", () => {
  const invalid = {
    E001: ["cat.dog", 'text:"open', "text:/open", "cat & dog", "แมว", "cat~.5"],
    E002: ["(cat", "cat)", "cat |", "| cat", "cat on", "on sofa", "cat {2} on sofa", "()", "--cat", "cat,", "cat -", "yolo:", "yolo: cat", '"cat"', "123", "(".repeat(33) + "cat" + ")".repeat(33)],
    E003: ["cat on (sofa | bed)", "(cat | dog) on sofa"],
    E004: ["@top", "cat @middle", "cat @", "@top (cat)"],
    E005: ["text:hello", "text:", "text:/(/", "text:/a(?=b)/", "text:/(a)\\1/"],
    E006: ["cat~2", "cat~", "cat~0.7.1", "cat~0.7dog"],
    E007: ["cat{", "cat{2x}", "cat{3,1}", "cat{a}", "cat{1.5}"]
  };
  for (const [code, queries] of Object.entries(invalid)) {
    for (const query of queries) {
      const report = plan(query);
      assert.equal(report.readiness, "error", query);
      assert.equal(report.error.code, code, `${query}: ${report.error.message}`);
    }
  }
  assert.equal(normalize("(".repeat(32) + "cat" + ")".repeat(32)).length, 67);
  assert.equal(plan("   "), null);
});

test("half-typed queries are marked incomplete, wrong ones are not", () => {
  for (const query of ["cat on", "(cat | dog", "cat |", 'text:"Err', "text:", "person{2", "cat~", "cat @top-l"]) {
    assert.equal(plan(query).error.incomplete, true, query);
  }
  for (const query of ["on sofa", "cat~2", "cat.dog", "cat on (sofa | bed)", "cat @middle", "text:hello"]) {
    assert.equal(plan(query).error.incomplete, false, query);
  }
});

test("patterns are checked by the rules of the Rust regex crate", () => {
  const valid = [
    "(?i)total", "(?P<year>\\d{4})", "(?<year>\\d{4})", "(?i:a)b", "a\\.b", "[a-z]+", "a{2}{3}", "a**", "^*", "(?R)", "(?i-u:a)", "a{2,}?", "a{ 2 , 3 }",
    "}", "]", "a|", "()", "\\-\\#\\%", "\\x41\\x{1F600}\\u0041", "\\pL\\p{Thai}", "\\b{start}INV", "\\<a\\>", "[]a]", "[^]]", "[-a]", "[a-]", "[[:alpha:]_]",
    "[a-z&&[^b]]", "[\\]\\d.]", "(?x) a # note )\n b"
  ];
  const invalid = [
    "{", "x{", "a{1", "a{,3}", "a{3,1}", "a{x}", "*a", "a|*", "(*)", "(?i)*", "(?)", "(?z)", "(?i-)", "(?ii)", "(", ")", "(a", "[a", "[]", "[z-a]", "[a-\\d]", "[\\b]",
    "\\h", "\\Z", "\\e", "\\0", "\\1", "\\x4", "\\x{}", "\\uD800", "\\b{foo}", "(?=a)", "(?<!a)", "(?P=a)", "(?<1>a)", "(?<a>.)(?<a>.)"
  ];
  for (const pattern of valid) assert.equal(app.regexProblem(pattern), null, pattern);
  for (const pattern of invalid) assert.ok(app.regexProblem(pattern), pattern);
  assert.equal(plan("text:/a{2}{3}/").readiness, "install");
  assert.equal(plan("text:/x{/").error.code, "E005");
});

test("every default class is ready with the starter packs", () => {
  for (const name of catalog.packs.find((p) => p.id === "yolo/coco").classes) {
    if (name === "orange") continue;
    assert.equal(plan(name, STARTER).readiness, "ready", name);
    assert.deepEqual(plain(ids(plan(name).missingPacks)), ["yolo/coco"], name);
  }
  assert.equal(plan("cat{2} on sofa -dog", STARTER).readiness, "ready");
});

test("collisions are reported only between installed packs", () => {
  assert.equal(plan("orange").readiness, "ready");
  const collision = plan("orange", STARTER);
  assert.equal(collision.readiness, "fix");
  assert.match(collision.warnings[0], /`core:orange`.*`yolo:orange`.*`orange:<object>`/);
  for (const query of ["orange{2}", "orange @top", "orange on dining_table", "yolo:orange", "core:orange"]) {
    assert.equal(plan(query, STARTER).readiness, "ready", query);
  }
  // Packs for pose and segmentation must not block the plain detector.
  const many = [...STARTER, "pose/movenet", "pose/yolo", "seg/segformer", "yolo/coco-nano"];
  assert.deepEqual(plain(ids(plan("person", many).usedInstalled)), ["yolo/coco"]);
  assert.equal(plan("person", [...many, "detr/rfdetr"]).readiness, "fix");
  // A namespace prefix uses the installed variant.
  assert.equal(plan("yolo:cat", ["yolo/coco-nano"]).readiness, "ready");
});

test("adjectives fold onto the next object", () => {
  const packs = (query) => [plan(query, STARTER).readiness, plan(query, STARTER).clauses.map((c) => c.expr).join("; ")];
  assert.deepEqual(packs("gray pink cat"), ["ready", "gray:cat; pink:cat; gray pink cat"]);
  assert.deepEqual(packs("cat on red couch"), ["ready", "cat; red:couch; red couch"]);
  assert.deepEqual(packs("@center red cup~0.8 left-of laptop"), ["ready", "red:cup; red cup~0.8 @center; laptop"]);
  assert.deepEqual(packs("red, cat"), ["ready", "red; cat"]);
  assert.deepEqual(packs("-red car"), ["ready", "-red; car"]);
  assert.equal(packs("cat on red sofa left-of tv")[0], "fix");
});

test("whole-image tags cannot take relations, anchors, counts or attributes", () => {
  for (const query of ["blur on sofa", "sharp @top", "blur{2}", "red:landscape", "(cat landscape) @top", 'clip:"a dog" @top', 'yolo:"cat"', 'foo:"cat"']) {
    const report = plan(query, [...STARTER, "clip/open"]);
    assert.equal(report.readiness, "fix", query);
    assert.ok(report.warnings.length, query);
  }
  assert.equal(plan("(cat | dog) @top", STARTER).readiness, "ready");
  assert.equal(plan("(cat | dog) @top", STARTER).clauses[1].expr, "dog @top");
});

test("upper case finds the lower-case class, and object keys are not terms", () => {
  assert.equal(plan("Cat{2}", STARTER).readiness, "ready");
  for (const name of ["constructor", "__proto__", "toString"]) {
    const report = plan(name);
    assert.deepEqual([report.readiness, report.coveragePct], ["vlm", 0], name);
    assert.equal(app.resolveTermInPack(catalog.packs[0], name), null, name);
  }
});

test("open-vocabulary prompts name the pack that answers them", () => {
  const prompt = 'clip:"wild animals in nature"';
  assert.deepEqual(plain(ids(plan(prompt).missingPacks)), ["clip/open"]);
  assert.equal(plan(prompt, ["clip/open", "clip/siglip2"]).usedInstalled[0].id, "clip/open");
  assert.deepEqual(plain(ids(plan('clip:"แมว"').missingPacks)), ["clip/siglip2"]);
  assert.equal(plan('clip:"แมว"', ["clip/siglip2"]).usedInstalled[0].id, "clip/siglip2");
  // Installing a second pack does not change the default choice of the CLI.
  const thai = plan('clip:"แมว"', ["clip/open", "clip/siglip2"]);
  assert.equal(thai.usedInstalled[0].id, "clip/open");
  assert.match(thai.notes[0], /English only.*preferred_open_vocab/);
  // A bare unknown word stays a vLLM hand-off even when CLIP could guess at it.
  assert.equal(plan("unicorn", ["clip/open"]).readiness, "vlm");
  assert.match(plan('vllm:"a cracked screen"').vlmList[0].recommendation, /your own adapter/);
});

test("packs and install commands follow the CLI order", () => {
  const cases = [
    ['text:"Error 500"', ["ocr/rapid"], ["picgrep install ocr/rapid"]],
    ["-blur doc_table text:/Total/", ["doc/layout", "ocr/rapid"], ["picgrep install @bundle/docs", "picgrep install ocr/rapid && picgrep install doc/layout"]],
    ["angry face", ["face/emotion", "face/yolo"], ["picgrep install face/yolo && picgrep install face/emotion"]],
    ["hands_up", ["pose/yolo"], ["picgrep install pose/yolo"]]
  ];
  for (const [query, missing, commands] of cases) {
    const report = plan(query);
    assert.deepEqual(plain(ids(report.missingPacks)), missing, query);
    assert.deepEqual(plain(report.installCmds), commands, query);
  }
  assert.deepEqual(plain(ids(plan('text:"x"', ["ocr/english"]).usedInstalled)), ["ocr/english"]);
  assert.equal(plan("-blur doc_table~0.7 @top helmet").coveragePct, 66);
});

test("the pre-filter keeps every image that the full query could match", () => {
  const cases = {
    "(unicorn | cat) -dark": "-dark",
    "-(unicorn cat)": null,
    "-(unicorn | cat)": "-cat",
    "(cat unicorn) | dog": "cat | dog",
    "-dancing:person unicorn": null,
    "dancing:person{2,3} sharp": "person{2,} sharp",
    "dancing:person{0}": null,
    "-blur doc_table~0.7 @top helmet": "-blur doc_table~0.7 @top",
    "person~0.755 near zebra_toy": "person~0.755",
    "cat{2} on unicorn": "cat{2,}",
    "cat{0} on unicorn": null,
    "unicorn on sofa": "sofa",
    "-(cat on unicorn) dog": "dog",
    "(cat | unicorn){2} dog": "dog",
    "(cat | dog){2} unicorn": "(cat | dog){2}",
    "red, unicorn, cup": "red, cup",
    "red cup unicorn": "red cup",
    "-(red cup) unicorn": "-(red cup)",
    "-(cat on red sofa) unicorn": "-(cat on red sofa)",
    "-(red cat on sofa) unicorn": "-(red cat on sofa)",
    "-(cat on sofa) unicorn": "-cat on sofa",
    // Alone, `orange` could be the color or the fruit.
    "orange near forklift": "yolo:orange",
    "-blur orange near pallet": "-blur yolo:orange",
    "dancing:orange": "yolo:orange",
    "red orange near forklift": "red orange",
    "orange{2} near forklift": "orange{2,}",
    "orange @top near forklift": "orange @top",
    "core:orange forklift": "core:orange",
    "unicorn{0} on sofa": "sofa",
    "(cat | dog) unicorn -blur": "(cat | dog) -blur",
    'text:"a\\"b" unicorn': 'text:"a\\"b"',
    "text:/a\\/b/ unicorn": "text:/a\\/b/",
    "(cat unicorn) @top": "cat @top"
  };
  for (const [query, expected] of Object.entries(cases)) {
    const report = plan(query, STARTER);
    assert.equal(report.prefilter, expected, query);
    // Printing the unfolded parse separates a color from its object, so compare without that comma.
    if (expected) assert.equal(normalize(expected).replace(/, /g, " "), expected.replace(/, /g, " "), expected);
  }
});

// Evaluates a query on a made-up image, a list of objects with attributes and a position, like eval.rs.
const ATTRIBUTES = ["red", "dancing"];
function matches(node, image) {
  const found = (leaf) => {
    const attrs = [...leaf.attrs, ...(ATTRIBUTES.includes(leaf.prefix) ? [leaf.prefix] : [])];
    return image.objects.filter((o) => o.name === leaf.name && attrs.every((a) => o.attrs.includes(a)));
  };
  const allows = (leaf, count) => count >= (leaf.q?.min ?? 1) && count <= (leaf.q ? leaf.q.max ?? Infinity : Infinity);
  switch (node.t) {
    case "and": return node.items.every((n) => matches(n, image));
    case "or": return node.items.some((n) => matches(n, image));
    case "not": return !matches(node.inner, image);
    case "group": return matches(node.inner, image);
    case "spatial": {
      const [subjects, targets] = [found(node.lhs), found(node.rhs)];
      const near = (a, b) => a !== b && Math.abs(a.x - b.x) <= 1;
      const related = subjects.filter((a) => targets.some((b) => near(a, b)));
      const used = related.length ? targets.filter((b) => subjects.some((a) => near(a, b))) : targets;
      return allows(node.lhs, related.length) && allows(node.rhs, used.length);
    }
    default: return image.tags.includes(node.name) || allows(node, found(node).length);
  }
}

test("the pre-filter is a valid superset for random queries and images", () => {
  let seed = 7;
  const random = (n) => (seed = (seed * 48271) % 2147483647) % n;
  const objects = ["cat", "orange", "unicorn", "pallet", "person"];
  const term = () => ["", "", "", "red ", "red:", "dancing:"][random(6)] + objects[random(objects.length)] + ["", "", "", "{0}", "{1,2}", "{2,}", "?"][random(7)];
  const query = (depth) => {
    const pick = random(depth > 2 ? 4 : 9);
    if (pick < 2) return term();
    if (pick === 2) return `${term()} near ${term()}`;
    if (pick === 3) return ["sharp", "red"][random(2)];
    if (pick < 6) return `-(${query(depth + 1)})`;
    return `(${query(depth + 1)}${pick === 6 ? " | " : ", "}${query(depth + 1)})`;
  };
  const read = (text) => app.foldAttributes(app.parseQuery(text));
  let checked = 0;
  for (let i = 0; i < 4000; i++) {
    const text = query(0);
    const installed = [CORE, STARTER][random(2)];
    const { prefilter, missingPacks } = plan(text, installed);
    if (!prefilter) continue;
    // The command on the page has to run once the recommended packs are there, unless they make the query itself ambiguous.
    const later = [...installed, ...ids(missingPacks)];
    if (plan(text, later).readiness === "fix") continue;
    const again = plan(prefilter, later);
    assert.equal(again.readiness, "ready", `${text} -> ${prefilter}: ${again.warnings} ${again.error?.message}`);
    const [full, loose] = [read(text), read(prefilter)];
    for (let j = 0; j < 20; j++) {
      const image = {
        tags: ["sharp", "red"].filter(() => random(2)),
        objects: Array.from({ length: random(7) }, () => ({ name: objects[random(objects.length)], x: random(4), attrs: ATTRIBUTES.filter(() => random(2)) }))
      };
      if (matches(full, image)) assert.ok(matches(loose, image), `${text} -> ${prefilter} on ${JSON.stringify(image)}`);
      checked++;
    }
  }
  assert.ok(checked > 5000, String(checked));
});

test("only presets that need a vLLM are labelled Hybrid, and the collision preset collides", () => {
  const chips = [...readSite("planner.html").matchAll(/<button class="preset-chip"[^>]*>([^<]*)/g)];
  assert.equal(chips.length, presets.length);
  for (const [tag, label] of chips) {
    const [query] = attrValues(tag, "data-plan");
    const packs = attrValues(tag, "data-plan-packs").flatMap((p) => p.split(" "));
    const report = plan(query, [...CORE, ...packs]);
    assert.notEqual(report.readiness, "error", query);
    assert.equal(/hybrid/i.test(label), report.vlmList.length > 0, label);
    assert.equal(/collision|role check/i.test(label), report.readiness === "fix", label);
  }
});

test("every catalog term, example and recipe is a valid query", () => {
  for (const p of catalog.packs) {
    for (const term of [...app.vocabOf(p), ...Object.keys(p.aliases)]) {
      assert.ok(["ready", "install"].includes(plan(term, []).readiness) || p.role === "open_vocab", `${p.id}: ${term}`);
    }
    for (const example of p.examples.filter((ex) => !/(^|\s)--/.test(ex))) {
      assert.ok(!["error", "fix"].includes(plan(example, [...CORE, p.id]).readiness), `${p.id}: ${example}`);
    }
  }
  for (const uc of catalog.useCases) assert.notEqual(plan(uc.query).readiness, "error", uc.id);
});

test("recipes install everything that they claim to run locally", { skip: !catalog.packs[0].manifest_yaml && "catalog.js predates scripts/sync_catalog.mjs" }, () => {
  for (const uc of catalog.useCases.filter((u) => u.support !== "custom")) {
    const installed = uc.install_cmd.split(" && ").map((cmd) => cmd.split(" ").pop()).flatMap((target) => {
      const bundle = catalog.bundles.find((b) => target === `@bundle/${b.name}`);
      return bundle ? bundle.packages : [target];
    });
    const report = plan(uc.query, [...CORE, ...installed]);
    assert.equal(report.readiness, uc.support === "full" ? "ready" : "vlm", uc.id);
    assert.deepEqual(plain(ids(report.missingPacks)), [], uc.id);
  }
});

test("bundles and install commands name existing packs", () => {
  const known = new Set(catalog.packs.map((p) => p.id));
  for (const b of catalog.bundles) {
    assert.equal(b.install_cmd, `picgrep install @bundle/${b.name}`);
    for (const id of b.packages) assert.ok(known.has(id), `${b.name}: ${id}`);
  }
});

// Optional: PICGREP_BIN=<picgrep> and PICGREP_HOME=<home with only the two core packs> compare with a real binary.
test("plans agree with the picgrep binary", { skip: !process.env.PICGREP_BIN && "set PICGREP_BIN to run" }, () => {
  const readiness = { ready: "ready", install_required: "install", vlm_assisted: "vlm", needs_query_fix: "fix" };
  const queries = [...presets, ...catalog.useCases.map((u) => u.query), ...catalog.packs.flatMap((p) => p.examples)];
  const differences = [];
  for (const query of new Set(queries.filter((q) => !/(^|\s)--/.test(q)))) {
    const cli = JSON.parse(execFileSync(process.env.PICGREP_BIN, ["plan", "--json", "--", query], { encoding: "utf8" }));
    const web = plan(query);
    const a = [readiness[cli.readiness], cli.deterministic_coverage_pct, cli.missing_packs_to_install.map((p) => p.id).join(), cli.hybrid_prefilter_query ?? null];
    const b = [web.readiness, web.coveragePct, web.missingPacks.map((p) => p.id).join(), web.prefilter];
    if (JSON.stringify(a) !== JSON.stringify(b)) differences.push({ query, cli: a, web: b });
  }
  assert.deepEqual(differences, []);
});
