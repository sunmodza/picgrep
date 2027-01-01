(function () {
  "use strict";

  const DATA = window.PICGREP_CATALOG;
  const SPATIAL_OPS = new Set([
    "on", "in", "inside", "near", "left-of", "right-of", "above", "below"
  ]);
  const COST_ORDER = { very_low: 0, low: 1, medium: 2, high: 3, very_high: 4 };

  const state = {
    ucQuery: "",
    ucFilter: "all",
    packQuery: "",
    packRole: "all",
    packCommercialOnly: false,
    packSort: "recommended",
    installed: new Set(["core/quality", "core/color"]),
    planQuery: '-blur person text:/INV-\\d+/ near forklift',
    shell: "posix"
  };

  function esc(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  const copyTimers = new WeakMap();

  function copyText(text, btn) {
    const done = (ok) => {
      if (!btn) return;
      // Remember the label once: a second click must not save "Copied!" as the original.
      btn.dataset.label ??= btn.textContent;
      btn.textContent = ok ? "Copied!" : "Copy failed";
      clearTimeout(copyTimers.get(btn));
      copyTimers.set(btn, setTimeout(() => { btn.textContent = btn.dataset.label; }, 1200));
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(() => done(true)).catch(() => done(fallbackCopy(text)));
    } else {
      done(fallbackCopy(text));
    }
  }

  function fallbackCopy(text) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try { ok = document.execCommand("copy"); } catch (_) {}
    document.body.removeChild(ta);
    return ok;
  }

  // ---------- Shell helpers ----------
  const isWindows = () => /Win/i.test(navigator.platform || navigator.userAgent || "");

  // Quotes one argument so that the shell hands the exact text to picgrep.
  function shellQuote(text, shell) {
    const str = String(text);
    if (shell === "powershell") {
      // Windows PowerShell 5.1 does not escape embedded quotes for native programs, so each one needs a backslash,
      // and backslashes directly before it must be doubled.
      return "'" + str.replace(/(\\*)"/g, '$1$1\\"').replace(/'/g, "''") + "'";
    }
    return "'" + str.replace(/'/g, "'\\''") + "'";
  }

  // `a && b` is a syntax error in Windows PowerShell 5.1.
  function shellChain(cmd, shell) {
    return shell === "powershell" ? cmd.replace(/ && /g, "; ") : cmd;
  }

  // ---------- Scene Query DSL (mirrors crates/picgrep-dsl lexer.rs, parser.rs and scope.rs) ----------
  const MAX_NESTING = 32;
  const FRAME_ANCHORS = [
    "top", "bottom", "left", "right", "center", "top-left", "top-right", "bottom-left", "bottom-right"
  ];
  const IDENT_RE = /^(?:[A-Za-z_]|\d+[A-Za-z_])[A-Za-z0-9_]*(?:-[A-Za-z0-9_]+)*$/;
  const PUNCT = {
    "|": "pipe", ",": "comma", "+": "plus", "-": "minus", "?": "question", "*": "star", "~": "tilde",
    "@": "at", ":": "colon", "(": "lparen", ")": "rparen", "{": "lbrace", "}": "rbrace"
  };

  // `incomplete` marks input that only needs more typing, so the page can stay calm about it.
  class QueryError extends Error {
    constructor(code, message, incomplete = false) {
      super(message);
      this.code = code;
      this.incomplete = incomplete;
    }
  }

  function tokenizeQuery(input) {
    const tokens = [];
    let pos = 0;
    let braceDepth = 0;
    const push = (kind, value, ws) => tokens.push({ kind, value, ws });

    while (pos < input.length) {
      const before = pos;
      while (pos < input.length && " \t\n\r\f".includes(input[pos])) pos++;
      const ws = pos > before;
      if (pos >= input.length) break;
      const ch = input[pos];

      if (Object.hasOwn(PUNCT, ch)) {
        if (ch === "{") braceDepth++;
        if (ch === "}") braceDepth = Math.max(0, braceDepth - 1);
        push(PUNCT[ch], ch, ws);
        pos++;
        continue;
      }

      if (ch === '"' || ch === "/") {
        let value = "";
        let closed = false;
        pos++;
        while (pos < input.length) {
          const c = input[pos];
          if (c === "\\" && pos + 1 < input.length) {
            const next = input[pos + 1];
            if (ch === "/") value += next === "/" ? "/" : "\\" + next;
            else value += { n: "\n", t: "\t", '"': '"', "\\": "\\" }[next] ?? "\\" + next;
            pos += 2;
          } else if (c === ch) {
            pos++;
            closed = true;
            break;
          } else {
            value += c;
            pos++;
          }
        }
        if (!closed) {
          throw new QueryError("E001", `unterminated ${ch === "/" ? "regex" : "string"} literal: close it with \`${ch}\``, true);
        }
        push(ch === "/" ? "regex" : "string", value, ws);
        continue;
      }

      const rest = input.slice(pos);
      const prev = tokens[tokens.length - 1];
      const afterTilde = Boolean(prev && prev.kind === "tilde" && !ws);
      const digitWord = /^\d+[A-Za-z_]/.test(rest) && braceDepth === 0 && !afterTilde;
      if (/^\d/.test(rest) && !digitWord) {
        const raw = rest.match(/^[\d.]+/)[0];
        if (afterTilde && /^[A-Za-z_]/.test(rest.slice(raw.length))) {
          throw new QueryError("E006", `put a space after the confidence \`~${raw}\``);
        }
        push("number", raw, ws);
        pos += raw.length;
        continue;
      }
      const ident = rest.match(/^[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*/);
      if (ident) {
        push("ident", ident[0], ws);
        pos += ident[0].length;
        continue;
      }
      throw new QueryError("E001", `unexpected character \`${String.fromCodePoint(input.codePointAt(pos))}\``);
    }

    push("eof", "", false);
    return tokens;
  }

  // Checks a pattern by the rules of Rust's regex crate (regex-syntax, ast/parse.rs). JavaScript's own RegExp cannot
  // do it: it reads `{` and `\h` as plain text, and rejects `a{2}{3}` and `(?R)`. Names inside `\p{...}` and the size
  // limit for compiled patterns are not checked.
  function regexProblem(pattern) {
    const chars = [...pattern];
    const outerVerbose = []; // one entry per open group
    const names = new Set();
    let pos = 0;
    let verbose = false; // (?x): white space and comments do not count
    let repeatable = false; // is there something before this position that `*` could repeat?
    class Problem extends Error {}
    const fail = (message) => { throw new Problem(message); };
    const more = () => pos < chars.length;
    const startsWith = (text) => chars.slice(pos, pos + text.length).join("") === text;
    const skipSpace = () => {
      while (verbose && more() && /[\s#]/.test(chars[pos])) {
        if (chars[pos] === "#") while (more() && chars[pos] !== "\n") pos++;
        else pos++;
      }
    };
    const next = () => { pos++; skipSpace(); return more(); };
    const peek = () => { const at = pos; next(); const c = chars[pos]; pos = at; return c; };

    function hexEscape(kind) {
      let digits = "";
      const digit = () => {
        if (!more() || !/^[0-9A-Fa-f]$/.test(chars[pos])) fail(`\`\\${kind}\` needs hexadecimal digits`);
        digits += chars[pos];
      };
      next();
      if (chars[pos] === "{") {
        while (next() && chars[pos] !== "}") digit();
        if (!more() || !digits) fail(`\`\\${kind}{\` needs hexadecimal digits and a closing \`}\``);
        next();
      } else {
        for (let n = { x: 2, u: 4, U: 8 }[kind]; n > 0; n--) { digit(); next(); }
      }
      const code = parseInt(digits, 16);
      if (code > 0x10ffff || (code >= 0xd800 && code <= 0xdfff)) fail(`\`\\${kind}\` does not name a character`);
      return { literal: String.fromCodePoint(code) };
    }

    function parseEscape() {
      pos++;
      if (!more()) fail("a single `\\` at the end");
      const c = chars[pos];
      if (/^[0-9]$/.test(c)) fail("backreferences are not supported");
      if ("xuU".includes(c)) return hexEscape(c);
      if ("pP".includes(c)) {
        if (!next()) fail(`\`\\${c}\` needs a class name`);
        if (chars[pos] === "{") {
          while (next() && chars[pos] !== "}");
          if (!more()) fail(`unclosed \`\\${c}{\``);
          pos++;
        } else {
          if (!/^[CLMNPSZ]$/i.test(chars[pos])) fail(`unknown Unicode class \`\\${c}${chars[pos]}\``);
          next();
        }
        return { set: true };
      }
      pos++;
      if ("dswDSW".includes(c)) return { set: true };
      if (/^[\x00-\x7f]$/.test(c) && !/[A-Za-z<>]/.test(c)) return { literal: c };
      const special = { a: "\x07", f: "\f", t: "\t", n: "\n", r: "\r", v: "\v" };
      if (Object.hasOwn(special, c)) return { literal: special[c] };
      if (c === "b" && chars[pos] === "{" && /^[A-Za-z-]$/.test(peek() ?? "")) {
        let name = "";
        while (next() && /^[A-Za-z-]$/.test(chars[pos])) name += chars[pos];
        if (chars[pos] !== "}" || !["start", "end", "start-half", "end-half"].includes(name)) fail("unknown word boundary `\\b{...}`");
        pos++;
        return { assertion: true };
      }
      if ("bBAz<>".includes(c)) return { assertion: true };
      return fail(`unknown escape \`\\${c}\``);
    }

    function parseClass() {
      const unclosed = "unclosed character class `[`";
      const nextInside = () => next() || fail(unclosed);
      const item = () => (chars[pos] === "\\" ? parseEscape() : { literal: chars[pos++] });
      let depth = 0;
      do {
        skipSpace();
        if (!more()) fail(unclosed);
        const named = depth && chars.slice(pos, pos + 12).join("")
          .match(/^\[:\^?(alnum|alpha|ascii|blank|cntrl|digit|graph|lower|print|punct|space|upper|word|xdigit):\]/);
        if (named) {
          pos += named[0].length;
        } else if (chars[pos] === "[") {
          depth++;
          nextInside();
          if (chars[pos] === "^") nextInside();
          // `-` and `]` are plain characters at the start.
          if (chars[pos] === "]") nextInside();
          else while (chars[pos] === "-") nextInside();
        } else if (chars[pos] === "]") {
          depth--;
          pos++;
        } else if (["&&", "--", "~~"].some(startsWith)) {
          pos += 2;
        } else {
          const from = item();
          skipSpace();
          if (!more()) fail(unclosed);
          if (chars[pos] !== "-" || ["]", "-"].includes(peek())) {
            if (from.assertion) fail("a word boundary or anchor cannot stand inside `[...]`");
            continue;
          }
          nextInside();
          const to = item();
          if (!from.literal || !to.literal) fail("a range such as `a-z` needs a single character on both sides");
          if (from.literal.codePointAt(0) > to.literal.codePointAt(0)) fail(`the range \`${from.literal}-${to.literal}\` is the wrong way round`);
        }
      } while (depth);
    }

    function parseGroup() {
      const outer = verbose;
      next();
      if (["?=", "?!", "?<=", "?<!"].some(startsWith)) fail("look-around is not supported");
      const named = ["?P<", "?<"].find(startsWith);
      if (named) {
        pos += named.length;
        const end = chars.indexOf(">", pos);
        const name = chars.slice(pos, end).join("");
        if (end < 0 || !/^[\p{Alphabetic}_][\p{Alphabetic}\p{N}_.[\]]*$/u.test(name)) fail("invalid group name");
        if (names.has(name)) fail(`duplicate group name \`${name}\``);
        names.add(name);
        pos = end + 1;
      } else if (startsWith("?")) {
        const end = chars.findIndex((c, k) => k > pos && ":)".includes(c));
        const flags = chars.slice(pos + 1, end).join("");
        const [on, off] = flags.split("-");
        const valid = end > 0 && /^[imsUuRx]*(-[imsUuRx]+)?$/.test(flags) && new Set(flags).size === flags.length;
        if (!valid || (!flags && chars[end] === ")")) fail("unknown group or flag after `(?`");
        if (on.includes("x")) verbose = true;
        if (off?.includes("x")) verbose = false;
        pos = end + 1;
        if (chars[end] === ")") return;
      }
      outerVerbose.push(outer);
    }

    function parseCount() {
      const number = () => {
        let digits = "";
        while (more() && /\s/.test(chars[pos])) pos++;
        while (more() && /^[0-9]$/.test(chars[pos])) { digits += chars[pos]; next(); }
        while (more() && /\s/.test(chars[pos])) next();
        if (!digits || Number(digits) > 0xffffffff) fail("`{` must start a count such as `{2}` or `{1,3}`; write `\\{` for the character");
        return Number(digits);
      };
      next();
      const min = number();
      let max = min;
      if (chars[pos] === ",") {
        next();
        max = chars[pos] === "}" ? Infinity : number();
      }
      if (chars[pos] !== "}") fail("unclosed count `{`");
      if (min > max) fail(`the count \`{${min},${max}}\` is the wrong way round`);
      next();
      if (chars[pos] === "?") pos++;
    }

    try {
      for (skipSpace(); more(); skipSpace()) {
        const c = chars[pos];
        if ("?*+{".includes(c)) {
          if (!repeatable) fail(`there is nothing before \`${c}\` to repeat`);
          if (c === "{") parseCount();
          else if (chars[++pos] === "?") pos++;
        } else if (c === "(") {
          parseGroup();
          repeatable = false;
        } else if (c === "|") {
          pos++;
          repeatable = false;
        } else {
          if (c === "[") parseClass();
          else if (c === "\\") parseEscape();
          else pos++;
          if (c === ")") {
            if (!outerVerbose.length) fail("`)` without `(`");
            verbose = outerVerbose.pop();
          }
          repeatable = true;
        }
      }
      return outerVerbose.length ? "unclosed group `(`" : null;
    } catch (e) {
      if (e instanceof Problem) return e.message;
      throw e;
    }
  }

  function parseQuery(input) {
    if (!input.trim()) throw new QueryError("E001", "empty query", true);
    const tokens = tokenizeQuery(input);
    let pos = 0;
    let depth = 0;
    const peek = () => tokens[pos];
    const at = (...kinds) => kinds.includes(peek().kind);
    const advance = () => tokens[pos + 1 < tokens.length ? pos++ : pos];
    const fail = (code, message) => { throw new QueryError(code, message, at("eof")); };

    function parseOr() {
      const branches = [parseAnd()];
      while (at("pipe")) {
        advance();
        if (at("eof", "rparen", "pipe")) fail("E002", "expected an expression after `|`");
        branches.push(parseAnd());
      }
      return branches.length === 1 ? branches[0] : { t: "or", items: branches };
    }

    function parseAnd() {
      const items = [parseUnary()];
      const seps = [];
      while (!at("eof", "pipe", "rparen")) {
        // `cat + dog` is AND, while `cat+` is a quantifier and was consumed with its term.
        if (at("comma") || (at("plus") && peek().ws)) {
          const op = advance().value;
          if (at("eof", "rparen", "pipe")) fail("E002", `expected an expression after \`${op}\``);
          seps.push("explicit");
        } else {
          seps.push("space");
        }
        items.push(parseUnary());
      }
      return items.length === 1 ? items[0] : { t: "and", items, seps };
    }

    function parseUnary() {
      if (!at("minus")) return parseRelation();
      advance();
      if (at("eof", "rparen", "pipe", "comma")) fail("E002", "expected a term or group after `-`");
      return { t: "not", inner: parseRelation() };
    }

    function parseRelation() {
      const lhs = parsePrimary();
      if (!at("ident") || !SPATIAL_OPS.has(peek().value)) return lhs;
      const rel = advance().value;
      if (lhs.t === "group") throw new QueryError("E003", `the left side of \`${rel}\` must be an object or \`text:\` term, not a group`);
      if (at("eof", "rparen", "pipe", "comma")) fail("E002", `expected a target object after \`${rel}\``);
      const rhs = parsePrimary();
      if (rhs.t === "group") throw new QueryError("E003", `the right side of \`${rel}\` must be an object or \`text:\` term, not a group`);
      return { t: "spatial", lhs, rel, rhs };
    }

    const atOcr = () => at("ident") && peek().value === "text" && tokens[pos + 1].kind === "colon";

    function parsePrimary() {
      if (at("lparen")) {
        if (++depth > MAX_NESTING) throw new QueryError("E002", "query is nested too deeply");
        advance();
        if (at("rparen")) fail("E002", "empty group `()`");
        const inner = parseOr();
        if (!at("rparen")) fail("E002", "unclosed parenthesis `(`");
        advance();
        depth--;
        const q = parseQuantifier();
        return { t: "group", inner, q, anchors: parseAnchors() };
      }
      if (at("at")) {
        const anchor = parseAnchor();
        if (!at("ident")) fail("E004", `frame anchor \`@${anchor}\` is not attached to any term`);
        const leaf = atOcr() ? parseOcr() : parseTerm();
        leaf.anchors.unshift(anchor);
        leaf.leading = 1;
        return leaf;
      }
      if (atOcr()) return parseOcr();
      if (at("ident")) return parseTerm();
      return fail("E002", at("eof") ? "expected a term, `text:...` or `(`" : `expected a term, \`text:...\` or \`(\` but found \`${peek().value}\``);
    }

    // `~conf` and the quantifier are accepted in either order.
    function parseModifiers(leaf) {
      leaf.conf = parseConfidence();
      leaf.q = parseQuantifier();
      if (leaf.conf === null) leaf.conf = parseConfidence();
      leaf.anchors = parseAnchors();
      return leaf;
    }

    function parseOcr() {
      advance();
      advance();
      if (!at("string", "regex")) fail("E005", "expected a quoted string or `/regex/` after `text:`");
      const tok = advance();
      if (tok.kind === "regex") {
        const problem = regexProblem(tok.value);
        if (problem) throw new QueryError("E005", `invalid regular expression: ${problem}`);
      }
      return parseModifiers({ t: "ocr", regex: tok.kind === "regex", value: tok.value });
    }

    function parseTerm() {
      const first = advance().value;
      if (SPATIAL_OPS.has(first) && !at("colon")) {
        fail("E002", `\`${first}\` must stand between two objects, e.g. \`cat ${first} sofa\``);
      }
      let prefix = null;
      let name = first;
      let quoted = false;
      if (at("colon") && !peek().ws) {
        advance();
        if (!at("ident", "string") || peek().ws) fail("E002", `expected a class or tag name after \`${first}:\``);
        quoted = at("string");
        prefix = first;
        name = advance().value;
      }
      return parseModifiers({ t: "term", prefix, name, quoted, attrs: [] });
    }

    function parseConfidence() {
      if (!at("tilde") || peek().ws) return null;
      advance();
      if (!at("number") || peek().ws) fail("E006", "expected a number between 0 and 1 after `~`");
      const raw = advance().value;
      if (!(Number(raw) >= 0 && Number(raw) <= 1)) throw new QueryError("E006", `confidence \`${raw}\` must be between 0 and 1`);
      return raw;
    }

    function parseQuantifier() {
      if (peek().ws) return null;
      if (at("question")) { advance(); return { min: 0, max: 1 }; }
      if (at("plus")) { advance(); return { min: 1, max: null }; }
      if (at("star")) { advance(); return { min: 0, max: null }; }
      if (!at("lbrace")) return null;
      advance();
      const count = () => {
        if (!at("number") || !/^\d+$/.test(peek().value)) fail("E007", "expected a whole number in the quantifier: `{2}`, `{1,3}` or `{2,}`");
        return Number(advance().value);
      };
      const min = count();
      let max = min;
      if (at("comma")) {
        advance();
        max = at("rbrace") ? null : count();
      }
      if (!at("rbrace")) fail("E007", "unclosed quantifier `{`");
      advance();
      if (max !== null && min > max) throw new QueryError("E007", `invalid quantifier \`{${min},${max}}\`: the minimum is larger than the maximum`);
      return { min, max };
    }

    function parseAnchors() {
      const anchors = [];
      while (at("at")) anchors.push(parseAnchor());
      return anchors;
    }

    function parseAnchor() {
      advance();
      if (!at("ident") || peek().ws) fail("E004", "expected a region name after `@`");
      const name = advance().value;
      if (!FRAME_ANCHORS.includes(name)) {
        // While `@top-le` is being typed it is not wrong yet.
        const typing = at("eof") && FRAME_ANCHORS.some((a) => a.startsWith(name));
        throw new QueryError("E004", `unknown frame anchor \`@${name}\`: use ${FRAME_ANCHORS.map((a) => "@" + a).join(", ")}`, typing);
      }
      return name;
    }

    const ast = parseOr();
    if (!at("eof")) fail("E002", `unexpected \`${peek().value}\``);
    return ast;
  }

  // ---------- Printing an AST back to a query that parses to the same AST ----------
  const escapeLiteral = (s) => s.replace(/\\/g, "\\\\").replace(/"/g, '\\"').replace(/\n/g, "\\n").replace(/\t/g, "\\t");

  function formatQuantifier(q) {
    if (!q) return "";
    if (q.min === 0 && q.max === 1) return "?";
    if (q.max === null) return q.min === 0 ? "*" : q.min === 1 ? "+" : `{${q.min},}`;
    return q.min === q.max ? `{${q.min}}` : `{${q.min},${q.max}}`;
  }

  function formatLeaf(leaf) {
    const tail = (leaf.conf === null ? "" : `~${leaf.conf}`) + formatQuantifier(leaf.q) +
      leaf.anchors.map((a) => ` @${a}`).join("");
    if (leaf.t === "ocr") {
      return (leaf.regex ? `text:/${leaf.value.replace(/\//g, "\\/")}/` : `text:"${escapeLiteral(leaf.value)}"`) + tail;
    }
    const name = leaf.quoted || !IDENT_RE.test(leaf.name) ? `"${escapeLiteral(leaf.name)}"` : leaf.name;
    return leaf.attrs.map((a) => a + " ").join("") + (leaf.prefix ? leaf.prefix + ":" : "") + name + tail;
  }

  function formatQuery(node) {
    switch (node.t) {
      case "or":
        return node.items.map(formatQuery).join(" | ");
      case "and":
        return node.items.map((it, i) => {
          const text = it.t === "or" ? `(${formatQuery(it)})` : formatQuery(it);
          // A lone color followed by a space would turn into an attribute of the next term.
          const sep = i + 1 === node.items.length ? "" : isBareEnricher(it) ? ", " : " ";
          return text + sep;
        }).join("");
      case "not": {
        const inner = node.inner;
        const plain = inner.t === "ocr" || inner.t === "group" || (inner.t === "term" && !inner.attrs.length) ||
          (inner.t === "spatial" && !inner.lhs.attrs?.length && !inner.rhs.attrs?.length);
        return plain ? `-${formatQuery(inner)}` : `-(${formatQuery(inner)})`;
      }
      case "spatial":
        return `${formatLeaf(node.lhs)} ${node.rel} ${formatLeaf(node.rhs)}`;
      case "group":
        return `(${formatQuery(node.inner)})${formatQuantifier(node.q)}${node.anchors.map((a) => ` @${a}`).join("")}`;
      default:
        return formatLeaf(node);
    }
  }

  // ---------- Resolving terms against the packs (mirrors crates/picgrep-engine/src/advisor.rs) ----------
  const YOLO_DEFAULT = "yolo/coco";
  const OCR_DEFAULT = "ocr/rapid";
  const BOX_RUNNERS = new Set(["onnx-yolo", "onnx-detr"]);

  function resolveTermInPack(pack, term) {
    const canon = Object.hasOwn(pack.aliases || {}, term) ? pack.aliases[term] : term;
    return (pack.classes || []).includes(canon) || (pack.tags || []).includes(canon) ? canon : null;
  }

  // The exact spelling wins, and lower case is only tried when no pack knows it.
  function packsWithTerm(packs, term) {
    for (const spelling of new Set([term, term.toLowerCase()])) {
      const found = [];
      for (const pack of packs) {
        const canon = resolveTermInPack(pack, spelling);
        if (canon !== null) found.push({ pack, canon });
      }
      if (found.length) return found;
    }
    return [];
  }

  function packsInNamespace(prefix) {
    for (const ns of new Set([prefix, prefix.toLowerCase()])) {
      const found = DATA.packs.filter((p) => p.namespace === ns || p.id === ns);
      if (found.length) return found;
    }
    return [];
  }

  const compareKeys = (a, b) => {
    for (let i = 0; i < a.length; i++) {
      if (a[i] < b[i]) return -1;
      if (a[i] > b[i]) return 1;
    }
    return 0;
  };
  const minBy = (list, key) => list.reduce((best, x) => (best === null || compareKeys(key(x), key(best)) < 0 ? x : best), null);
  const withRole = (role) => DATA.packs.filter((p) => p.role === role);

  // A lone `red` or `smiling` that may describe the noun after it. A leading anchor (`@center red mug`) is fine.
  function isBareEnricher(node) {
    return node.t === "term" && !node.prefix && !node.quoted && !node.attrs.length && !node.q && node.conf === null &&
      node.anchors.length === (node.leading || 0) &&
      packsWithTerm(withRole("enricher"), node.name).length > 0 &&
      packsWithTerm(withRole("detector"), node.name).length === 0;
  }

  function isDetectorTerm(node) {
    if (node.t !== "term" || node.quoted) return false;
    const ns = node.prefix ? packsInNamespace(node.prefix) : [];
    return packsWithTerm((ns.length ? ns : DATA.packs).filter((p) => p.role === "detector"), node.name).length > 0;
  }

  // `gray red mug` -> one `mug` term with the attributes `gray` and `red`; also on the right side of a relation.
  function foldAttributes(node) {
    if (node.t === "not" || node.t === "group") return { ...node, inner: foldAttributes(node.inner) };
    if (node.t === "or") return { ...node, items: node.items.map(foldAttributes) };
    if (node.t !== "and") return node;

    const describe = (adj, noun) => ({
      ...noun,
      attrs: [adj.name, ...noun.attrs],
      anchors: [...adj.anchors, ...noun.anchors],
      leading: (adj.leading || 0) + (noun.leading || 0)
    });
    const source = node.items.map(foldAttributes);
    const items = [];
    const seps = [];
    for (let i = source.length - 1; i >= 0; i--) {
      const cur = source[i];
      const next = items[0];
      if (next && node.seps[i] === "space") {
        if (isBareEnricher(cur) && isDetectorTerm(next)) { items[0] = describe(cur, next); continue; }
        if (isBareEnricher(cur) && next.t === "spatial" && isDetectorTerm(next.lhs)) {
          items[0] = { ...next, lhs: describe(cur, next.lhs) };
          continue;
        }
        if (cur.t === "spatial" && isBareEnricher(cur.rhs) && isDetectorTerm(next)) {
          items[0] = { ...cur, rhs: describe(cur.rhs, next) };
          continue;
        }
      }
      if (next) seps.unshift(node.seps[i]);
      items.unshift(cur);
    }
    return items.length === 1 ? items[0] : { ...node, items, seps };
  }

  // An anchor on a group applies to every term inside it, and to the subject of a relation.
  function pushAnchorsDown(node, anchors) {
    const add = (leaf) => ({ ...leaf, anchors: [...leaf.anchors, ...anchors] });
    switch (node.t) {
      case "or":
      case "and":
        return { ...node, items: node.items.map((it) => pushAnchorsDown(it, anchors)) };
      case "not":
        return { ...node, inner: pushAnchorsDown(node.inner, anchors) };
      case "group":
        return { ...node, anchors: [], inner: pushAnchorsDown(node.inner, [...node.anchors, ...anchors]) };
      case "spatial":
        return { ...node, lhs: add(node.lhs) };
      default:
        return add(node);
    }
  }

  // Loosest and tightest local query around the original one. `over` never rejects an image that the full query
  // accepts, `under` never accepts one that it rejects; `null` means that nothing useful is known locally.
  // Negation swaps the two, which is why an OR or a NOT with an unknown term cannot simply lose that term.
  function prefilterOver(node) {
    switch (node.t) {
      case "and": return joinParts(node, node.items.map(prefilterOver), false);
      case "or": return joinParts(node, node.items.map(prefilterOver), true);
      case "not": return negate(prefilterUnder(node.inner));
      case "group":
        if (!node.q) return prefilterOver(node.inner);
        if (isFullyLocal(node)) return node;
        return node.q.min >= 1 ? prefilterOver(node.inner) : null;
      case "spatial":
        if (isFullyLocal(node)) return node;
        return joinParts({ t: "and" }, [atLeast(node.lhs), atLeast(node.rhs)], false);
      default: return node.status === "local" ? node : atLeast(node);
    }
  }

  function prefilterUnder(node) {
    switch (node.t) {
      case "and": return joinParts(node, node.items.map(prefilterUnder), true);
      case "or": return joinParts(node, node.items.map(prefilterUnder), false);
      case "not": return negate(prefilterOver(node.inner));
      case "group":
        return node.q ? (isFullyLocal(node) ? node : null) : prefilterUnder(node.inner);
      default: return isFullyLocal(node) ? node : null;
    }
  }

  const negate = (node) => node && { t: "not", inner: node };

  function joinParts(node, parts, needAll) {
    const known = parts.filter(Boolean);
    if (!known.length || (needAll && known.length < parts.length)) return null;
    if (known.length === 1) return known[0];
    return { t: node.t, items: known.flatMap((p) => (p.t === node.t ? p.items : [p])) };
  }

  // Once a relation or an attribute is dropped, only the lower bound of a count still holds.
  function atLeast(leaf) {
    if (leaf.status !== "local" && leaf.status !== "attr-unknown") return null;
    if (leaf.q && leaf.q.min === 0) return null;
    const attrs = leaf.status === "local" ? { attrs: leaf.attrs, prefix: leaf.prefix } : { attrs: [], prefix: leaf.namespace };
    const loose = { ...leaf, ...attrs, q: leaf.q && { min: leaf.q.min, max: null } };
    // `orange near forklift` means the fruit, but `orange` alone could also be the color: name the pack that was meant.
    if (leaf.tagNamesake && !loose.prefix && !loose.attrs.length && !loose.anchors.length && !loose.q) loose.prefix = leaf.tagNamesake;
    return loose;
  }

  function isFullyLocal(node) {
    if (node.items) return node.items.every(isFullyLocal);
    if (node.t === "spatial") return isFullyLocal(node.lhs) && isFullyLocal(node.rhs);
    return node.inner ? isFullyLocal(node.inner) : node.status === "local";
  }

  function adviseQueryClient(query, installedSet) {
    const trimmed = query.trim();
    if (!trimmed) return null;

    let ast;
    try {
      ast = pushAnchorsDown(foldAttributes(parseQuery(trimmed)), []);
    } catch (e) {
      if (!(e instanceof QueryError)) throw e;
      return { query: trimmed, readiness: "error", error: { code: e.code, message: e.message, incomplete: e.incomplete } };
    }

    const packTerms = new Map();
    const vlmReqs = new Map();
    const clauses = [];
    const warnings = [];
    const notes = [];
    let hasFix = false;

    const isInstalled = (p) => installedSet.has(p.id);
    const costKey = (p) => [!isInstalled(p), COST_ORDER[p.cost], p.est_ms, p.id];

    const usePack = (pack, label, expr, what) => {
      if (!packTerms.has(pack.id)) packTerms.set(pack.id, new Set());
      packTerms.get(pack.id).add(label);
      const size = pack.download_mb ? ` (${pack.download_mb} MB)` : "";
      clauses.push({
        expr,
        coverage: isInstalled(pack) ? "installed" : "registry",
        packId: pack.id,
        role: pack.role,
        note: isInstalled(pack) ? `${what} ${pack.id}` : `Install ${pack.id}${size}`
      });
    };
    const needsFix = (leaf, expr, pack, msg) => {
      leaf.status = "fix";
      hasFix = true;
      if (!warnings.includes(msg)) warnings.push(msg);
      clauses.push({ expr, coverage: "fix", packId: pack ? pack.id : null, role: pack ? pack.role : null, note: msg });
    };
    const needsVlm = (term, needsBoxes, reason, recommendation, note) => {
      vlmReqs.set(term, { term, needsBoxes, reason, recommendation });
      clauses.push({ expr: term, coverage: "vlm", packId: null, role: "vlm", note });
    };

    function analyzeOcr(ocr, expr) {
      const pack = minBy(withRole("ocr"), (p) => [!isInstalled(p), p.id !== OCR_DEFAULT, ...costKey(p).slice(1)]);
      if (!pack) {
        ocr.status = "unknown";
        needsVlm(formatLeaf(ocr), ocr.anchors.length > 0, "No OCR pack is available.", "Install an OCR pack such as `ocr/rapid`.", "Needs an OCR pack");
        return;
      }
      ocr.status = "local";
      usePack(pack, formatLeaf(ocr), expr, "Ready via");
    }

    // `clip:"a phrase"`: an explicit open-vocabulary prompt.
    function analyzePrompt(term, expr, pool, inSpatial) {
      const runnable = pool.filter((p) => !p.is_ecosystem);
      if (!runnable.length) {
        term.status = "unknown";
        needsVlm(formatLeaf(term), false, `\`${pool[0].id}\` is a Tier-2 template.`,
          `\`${pool[0].id}\` only works with your own adapter that speaks picgrep JSON-RPC.`, "Needs your own Tier-2 adapter");
        return;
      }
      const usable = runnable.some(isInstalled) ? runnable.filter(isInstalled) : runnable;
      const nonEnglish = /[^\x00-\x7f]/.test(term.name);
      const multilingual = nonEnglish && !isInstalled(usable[0]) && usable.find((p) => p.runner === "onnx-siglip");
      const pack = multilingual || minBy(usable, costKey);
      if (inSpatial || term.anchors.length || term.attrs.length || (term.q && term.q.min >= 2)) {
        needsFix(term, expr, pack, `\`${term.prefix}:\` scores the whole image (${pack.id}), so it cannot take a relation, \`@anchor\`, attribute or count.`);
        return;
      }
      if (nonEnglish && pack.runner !== "onnx-siglip") {
        notes.push(`${pack.id} understands English only. Install clip/siglip2 and set preferred_open_vocab = "clip/siglip2" in config.toml for other languages.`);
      }
      term.status = "local";
      usePack(pack, term.name, expr, "Ready via");
    }

    function analyzeAttribute(attr, term) {
      const key = `${attr}:${term.name}`;
      const best = minBy(packsWithTerm(withRole("enricher"), attr), (m) => costKey(m.pack));
      if (best) {
        usePack(best.pack, `${best.canon} (on ${term.name})`, key, "Crop enricher:");
        return true;
      }
      needsVlm(key, false, `No local enricher pack for attribute \`${attr}\` on \`${term.name}\`.`,
        `Locate \`${term.name}\` with picgrep first, then verify \`${attr}\` via vLLM.`, "Needs vLLM semantic check");
      return false;
    }

    function analyzeTerm(term, expr, inSpatial) {
      let inNamespace = null;
      const attrs = [...term.attrs];
      if (term.prefix) {
        const found = term.prefix.toLowerCase() === "semantic" ? withRole("open_vocab") : packsInNamespace(term.prefix);
        if (term.quoted && !found.some((p) => p.role === "open_vocab")) {
          needsFix(term, expr, null, `\`${term.prefix}:\` does not take a quoted phrase; write \`clip:"..."\` for a description or \`text:"..."\` for printed words.`);
          return;
        }
        if (found.length) inNamespace = found;
        else attrs.push(term.prefix);
      }
      term.namespace = inNamespace ? term.prefix : null;
      const attrsKnown = attrs.map((a) => analyzeAttribute(a, term)).every(Boolean);

      let matches = packsWithTerm((inNamespace || DATA.packs).filter((p) => p.role !== "open_vocab"), term.name);
      if (!matches.length && inNamespace) {
        const prompts = inNamespace.filter((p) => p.role === "open_vocab");
        if (prompts.length) { analyzePrompt(term, expr, prompts, inSpatial); return; }
      }

      // Boxes are needed here, so a detector wins over a tag of the same name (`orange` the fruit, not the color).
      const needsObject = inSpatial || term.anchors.length > 0 || attrs.length > 0 || Boolean(term.q && term.q.min >= 2);
      if (needsObject && matches.length) {
        const detectors = matches.filter((m) => m.pack.role === "detector");
        if (!detectors.length) {
          const { pack } = matches[0];
          const why = inSpatial ? "a relation such as `on` needs bounding boxes" : term.anchors.length ? "an `@anchor` needs bounding boxes"
            : attrs.length ? "an attribute needs an object" : "a count needs objects";
          const hint = inSpatial && pack.role === "enricher" ? ` For an object of that kind write \`${term.name}:<object>\`.` : "";
          needsFix(term, expr, pack, `\`${term.name}\` is a whole-image tag (${pack.id}), but ${why}.${hint}`);
          return;
        }
        term.tagNamesake = detectors.length < matches.length;
        matches = detectors;
      }

      const installed = matches.filter((m) => isInstalled(m.pack));
      if (installed.length) matches = installed;
      if (installed.length || !inNamespace) {
        // Size variants of one model (yolo/coco, yolo/coco-nano) share a namespace: keep the default one.
        const byNs = new Map();
        for (const m of matches) {
          const key = `${m.pack.namespace}|${m.pack.role}`;
          const rank = (x) => [x.pack.id !== YOLO_DEFAULT, x.pack.id.length, COST_ORDER[x.pack.cost], x.pack.id];
          if (!byNs.has(key) || compareKeys(rank(m), rank(byNs.get(key))) < 0) byNs.set(key, m);
        }
        matches = [...byNs.values()];
      } else {
        matches = matches.length ? [minBy(matches, (m) => [m.pack.id])] : [];
      }

      if (matches.length > 1 && installed.length) {
        // A plain object detector beats pose and segmentation packs that also know `person`.
        const boxers = matches.filter((m) => BOX_RUNNERS.has(m.pack.runner));
        const detectors = matches.filter((m) => m.pack.role === "detector");
        if (detectors.length === matches.length && boxers.length === 1) matches = boxers;
        else if (term.q && detectors.length === 1) matches = detectors;
      } else if (matches.length > 1) {
        matches = [minBy(matches, ({ pack: p }) => [p.id !== YOLO_DEFAULT, COST_ORDER[p.cost], p.est_ms, p.id.length, p.id])];
      }

      if (matches.length > 1) {
        const options = matches.map((m) => `\`${m.pack.namespace}:${term.name}\` (${m.pack.id})`).join(" or ");
        const color = matches.some((m) => m.pack.role === "enricher") ? ` For an object of that color write \`${term.name}:<object>\`.` : "";
        needsFix(term, expr, null, `\`${term.name}\` collides across installed packs: write ${options}.${color}`);
        return;
      }

      if (matches.length) {
        const { pack, canon } = matches[0];
        if (canon.toLowerCase() !== term.name.toLowerCase()) notes.push(`Alias \`${term.name}\` -> \`${canon}\` (${pack.id})`);
        term.status = attrsKnown ? "local" : "attr-unknown";
        // The namespace to write when this name alone could also mean a whole-image tag.
        term.tagNamesake = term.tagNamesake ? pack.namespace : null;
        usePack(pack, canon, expr, "Ready via");
        return;
      }

      term.status = "unknown";
      const needsBoxes = Boolean(inSpatial || term.anchors.length || (term.q && !(term.q.min === 1 && term.q.max === null)));
      if (needsBoxes) {
        needsVlm(formatLeaf(term), true, `\`${term.name}\` is in no detector pack and needs bounding boxes (relation, anchor or count).`,
          "Use a grounding VLM via vLLM (Qwen2.5-VL / Molmo), or a custom ONNX detector.", "Needs Grounding VLM / Custom ONNX");
      } else {
        needsVlm(formatLeaf(term), false, `\`${term.name}\` is outside the local ONNX packs.`,
          "Use `clip/open` for coarse scenes, or hand off picgrep candidates to vLLM (Qwen2.5-VL / Gemma-3).", "Needs vLLM / Open-Vocab");
      }
    }

    function visit(node, negated, inSpatial) {
      if (node.items) { node.items.forEach((it) => visit(it, negated, false)); return; }
      if (node.t === "not") { visit(node.inner, !negated, false); return; }
      if (node.t === "group") { visit(node.inner, negated, false); return; }
      if (node.t === "spatial") { visit(node.lhs, false, true); visit(node.rhs, false, true); return; }
      const expr = (negated ? "-" : "") + formatLeaf(node);
      if (node.t === "ocr") analyzeOcr(node, expr);
      else analyzeTerm(node, expr, inSpatial);
    }
    visit(ast, false, false);

    const usedInstalled = [];
    const missingPacks = [];
    for (const [id, labels] of packTerms) {
      const entry = { ...DATA.packs.find((p) => p.id === id), matchedTerms: [...labels] };
      (installedSet.has(id) ? usedInstalled : missingPacks).push(entry);
    }
    const byCost = (a, b) => compareKeys([COST_ORDER[a.cost], a.est_ms, a.id], [COST_ORDER[b.cost], b.est_ms, b.id]);
    usedInstalled.sort(byCost);
    missingPacks.sort(byCost);

    const installCmds = [];
    if (missingPacks.length === 1) {
      installCmds.push(`picgrep install ${missingPacks[0].id}`);
    } else if (missingPacks.length > 1) {
      const missing = new Set(missingPacks.map((p) => p.id));
      let best = null;
      for (const b of DATA.bundles) {
        const extra = b.packages.filter((id) => !missing.has(id) && !installedSet.has(id)).length;
        if (extra > 2 || ![...missing].every((id) => b.packages.includes(id))) continue;
        if (!best || b.packages.length < best.packages.length) best = b;
      }
      if (best) installCmds.push(best.install_cmd);
      installCmds.push(missingPacks.map((p) => `picgrep install ${p.id}`).join(" && "));
    }

    // Enrichers that only look at crops cannot run before the detector that finds them.
    const allPacks = [...usedInstalled, ...missingPacks];
    const slowestDetector = allPacks.filter((p) => p.role === "detector").sort(byCost).pop();
    const stageKey = (p) => {
      const cropsOnly = p.role === "enricher" && p.matchedTerms.every((t) => t.includes("(on "));
      if (cropsOnly && slowestDetector) return [COST_ORDER[slowestDetector.cost], slowestDetector.est_ms + p.est_ms, 1, p.id];
      return [COST_ORDER[p.cost], p.est_ms, 0, p.id];
    };
    const stages = allPacks.sort((a, b) => compareKeys(stageKey(a), stageKey(b))).map((p, idx) => ({
      index: idx + 1,
      executor: p.id,
      status: installedSet.has(p.id) ? "installed" : "to-install",
      role: p.role,
      cost: p.cost,
      est_ms: p.est_ms,
      handles: p.matchedTerms
    }));
    const vlmList = [...vlmReqs.values()];
    if (vlmList.length) {
      stages.push({
        index: stages.length + 1,
        executor: "vLLM / VLM Stage",
        status: "vlm-handoff",
        role: "vlm",
        cost: "very_high",
        est_ms: null,
        handles: vlmList.map((v) => v.term)
      });
    }

    const covered = clauses.filter((c) => c.coverage === "installed" || c.coverage === "registry").length;
    const coveragePct = clauses.length ? Math.floor((covered * 100) / clauses.length) : 100;
    const readiness = hasFix ? "fix" : vlmList.length ? "vlm" : missingPacks.length ? "install" : "ready";
    const over = vlmList.length ? prefilterOver(ast) : null;

    return {
      query: trimmed,
      readiness,
      coveragePct,
      usedInstalled,
      missingPacks,
      installCmds,
      vlmList,
      prefilter: over && formatQuery(over),
      stages,
      clauses,
      warnings,
      notes
    };
  }

  function selectTab(buttons, active) {
    buttons.forEach((b) => {
      b.classList.toggle("active", b === active);
      b.setAttribute("aria-pressed", String(b === active));
    });
  }

  function renderUseCases() {
    const grid = document.getElementById("usecase-grid");
    const q = state.ucQuery.trim().toLowerCase();
    const list = DATA.useCases.filter((uc) => {
      if (state.ucFilter !== "all" && uc.category !== state.ucFilter) return false;
      if (!q) return true;
      return [uc.title, uc.query, uc.note, uc.support_label, ...uc.keywords, ...uc.packs]
        .join(" ").toLowerCase().includes(q);
    });

    if (!list.length) {
      grid.innerHTML = `<div class="card" style="grid-column:1/-1;text-align:center;color:var(--text-muted)">
        No preset matched "${esc(state.ucQuery)}". Try typing your query in the <strong>Query Planner</strong> above.
      </div>`;
      return;
    }

    grid.innerHTML = list.map((uc) => {
      const pillCls = uc.support === "full" ? "pill-ready" : uc.support === "hybrid" ? "pill-vlm" : "pill-info";
      return `
        <article class="card uc-card">
          <div class="uc-top">
            <h3 class="uc-title">${esc(uc.title)}</h3>
            <span class="pill ${pillCls}">${esc(uc.support_label)}</span>
          </div>
          <div class="uc-query">$ picgrep -r ${esc(shellQuote(uc.query, state.shell))} ./images</div>
          <p class="uc-why">${esc(uc.note)}</p>
          <div class="uc-foot">
            <div class="pack-chips">
              ${uc.packs.map((pid) => `<span class="pill ${pid.startsWith("vllm/") ? "pill-vlm" : "pill-muted"}">${esc(pid)}</span>`).join("")}
            </div>
            <div style="display:flex;gap:6px">
              <button class="btn btn-sm" data-copy="${esc(shellChain(uc.install_cmd, state.shell))}">Install</button>
              <button class="btn btn-sm btn-primary" data-plan="${esc(uc.query)}">Plan &rarr;</button>
            </div>
          </div>
        </article>`;
    }).join("");
  }

  function renderBundles() {
    const el = document.getElementById("bundle-grid");
    el.innerHTML = DATA.bundles.map((b) => `
      <div class="card" style="display:flex;flex-direction:column;gap:10px">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <span class="pill pill-info">@bundle/${esc(b.name)}</span>
          <span class="pill pill-muted">${b.packages.length} packs</span>
        </div>
        <p style="margin:0;font-size:0.86rem;color:var(--text-muted)">${esc(b.description)}</p>
        <div class="pack-chips">${b.packages.map((p) => `<span class="vocab-tag">${esc(p)}</span>`).join("")}</div>
        <div class="install-bar" style="margin-top:auto">
          <span><span class="prompt">$</span>${esc(b.install_cmd)}</span>
          <button class="btn btn-sm" data-copy="${esc(b.install_cmd)}">Copy</button>
        </div>
      </div>`).join("");
  }

  const vocabOf = (p) => [...new Set([...(p.classes || []), ...(p.tags || [])])];

  function registryStats() {
    return {
      packs: DATA.packs.length,
      templates: DATA.packs.filter((p) => p.is_ecosystem).length,
      builtin: DATA.packs.filter((p) => !p.is_ecosystem && !p.weights.length).length,
      pinned: DATA.packs.filter((p) => !p.is_ecosystem && p.weights.length).length,
      terms: new Set(DATA.packs.flatMap((p) => [...vocabOf(p), ...Object.keys(p.aliases || {})])).size
    };
  }

  // MB here means MiB, like `download_mb` and the CLI.
  function formatSize(file) {
    const bytes = file.size_bytes || (file.size_mb || 0) * 1048576;
    if (!bytes) return "";
    return bytes < 1048576 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / 1048576).toFixed(1)} MB`;
  }

  // Two lines rather than `&&`, which Windows PowerShell 5.1 does not understand.
  const installLines = (p) => [`picgrep install ${p.id}`, ...(p.is_ecosystem ? [`picgrep trust ${p.id}`] : [])];

  // Tier-2 packs describe a protocol, not a working integration.
  const TIER2_SERVERS = {
    "vllm/qwen25-vl": "a vLLM server with Qwen/Qwen2.5-VL-7B-Instruct",
    "vllm/gemma3-vision": "a vLLM server with a Gemma 3 vision model",
    "ollama/vision": "Ollama with a vision model such as qwen2.5vl or llama3.2-vision",
    "grounding/dino": "a Grounding DINO model in your own Python environment"
  };

  function tier2Prerequisite(p) {
    const server = TIER2_SERVERS[p.id] || "a model server of your own";
    const spec = p.plugin || {};
    const bridge = spec.transport === "stdio"
      ? `your own program, started as "${(spec.command || []).join(" ")}" and answering on stdin/stdout`
      : `your own HTTP adapter at ${spec.endpoint || "the endpoint in the manifest"}`;
    return `Protocol template: you need ${server}, and in front of it ${bridge}. The adapter must implement the picgrep JSON-RPC method "infer"; picgrep does not ship one.`;
  }

  function renderRegistryStats() {
    const el = document.getElementById("registry-stats");
    if (!el) return;
    const stats = registryStats();
    el.innerHTML = `
      <div class="stat-tile"><div class="stat-val">${stats.packs}</div><div class="stat-lbl">Packs (${stats.packs - stats.templates} runnable, ${stats.templates} Tier-2 templates)</div></div>
      <div class="stat-tile"><div class="stat-val">${DATA.bundles.length}</div><div class="stat-lbl">One-Command Bundles</div></div>
      <div class="stat-tile"><div class="stat-val">${stats.terms}</div><div class="stat-lbl">Unique Classes, Tags &amp; Aliases</div></div>
      <div class="stat-tile"><div class="stat-val" style="color:var(--emerald)">${stats.pinned} SHA-256</div><div class="stat-lbl">Zero-Code ONNX Packs with Pinned Weights</div></div>
    `;
  }

  // The generator of data/catalog.js stores the manifest files verbatim. Rebuilding one here would drift from the original.
  const manifestText = (p) => p.manifest_yaml || (window.PICGREP_MANIFESTS || {})[p.id] || null;
  const manifestUrl = (p) => `https://github.com/sunmodza/picgrep/blob/main/registry/packages/${p.id}/manifest.yaml`;

  function renderPacks() {
    const el = document.getElementById("pack-grid");
    const countEl = document.getElementById("pack-count-label");
    const q = state.packQuery.trim().toLowerCase();
    let list = DATA.packs.filter((p) => {
      if (state.packRole === "vlm" ? !p.is_ecosystem : state.packRole !== "all" && p.role !== state.packRole) return false;
      if (state.packCommercialOnly && !p.commercial) return false;
      if (!q) return true;
      return [p.id, p.role, p.tier, p.license, p.summary, ...p.tags, ...p.classes, ...Object.keys(p.aliases || {}), ...Object.values(p.aliases || {})]
        .join(" ").toLowerCase().includes(q);
    });

    if (state.packSort === "fastest") list = [...list].sort((a, b) => a.est_ms - b.est_ms);
    else if (state.packSort === "smallest") list = [...list].sort((a, b) => a.download_mb - b.download_mb);
    else if (state.packSort === "vocab") {
      list = [...list].sort((a, b) => vocabOf(b).length - vocabOf(a).length);
    }

    if (countEl) countEl.textContent = `Showing ${list.length} of ${DATA.packs.length} packs`;

    if (!list.length) {
      el.innerHTML = `<div class="card" style="grid-column:1/-1;text-align:center;color:var(--text-muted)">
        No pack matched "${esc(state.packQuery)}" — <a href="submit.html">submit a community pack</a> or run with <strong>vLLM</strong>.
      </div>`;
      return;
    }

    el.innerHTML = list.map((p) => {
      const vocab = vocabOf(p);
      const matched = q ? vocab.filter((v) => v.includes(q)) : vocab;
      const preview = (matched.length ? matched : vocab).slice(0, 7);
      const extra = vocab.length - preview.length;
      const rolePill = p.is_ecosystem ? "pill-vlm" : p.cost === "very_low" ? "pill-ready" : "pill-info";
      const sizeStr = p.download_mb === 0 ? "0 MB" : `${p.download_mb} MB`;
      const charset = p.assets.some((f) => f.name === "ppocr_keys_v1.txt") ? "6,623 chars" : "English";
      const verifiedBadge = p.is_ecosystem
        ? `<span class="pill pill-vlm" title="Needs your own adapter">Tier-2 template</span>`
        : (p.download_mb === 0 ? `<span class="pill pill-ready">Built-in</span>` : `<span class="pill pill-ready">SHA-256 ✓</span>`);
      return `
        <article class="card pack-card">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px">
            <div>
              <h3 style="margin:0;font-family:var(--mono)">${esc(p.id)}</h3>
              <div style="font-size:0.76rem;color:var(--text-dim);margin-top:3px;display:flex;gap:6px;flex-wrap:wrap;align-items:center">
                <span>${esc(p.license)}</span> · <span>${sizeStr}</span> · <span>~${p.est_ms}ms</span>
                <span class="cost-meter c-${esc(p.cost)}" title="Compute cost: ${esc(p.cost)}"><span></span><span></span><span></span><span></span></span>
              </div>
            </div>
            <span class="pill ${rolePill}">${esc(p.role)}</span>
          </div>
          <div style="display:flex;gap:6px;flex-wrap:wrap">${verifiedBadge}${p.commercial ? `<span class="pill pill-muted">commercial-ok</span>` : ""}</div>
          <p style="margin:0;font-size:0.85rem;color:var(--text-muted)">${esc(p.summary)}</p>
          ${preview.length ? `<div class="vocab-preview">
            ${preview.map((v) => `<button type="button" class="vocab-tag clickable" title="Try '${esc(v)}' in Query Planner" data-plan="${esc(v)}">${esc(v)}</button>`).join("")}
            ${extra > 0 ? `<button type="button" class="vocab-tag clickable" data-inspect="${esc(p.id)}">+${extra} more</button>` : ""}
          </div>` : `<div class="vocab-preview"><button type="button" class="vocab-tag clickable" data-plan='text:"Error 500"'>text:"..."</button><button type="button" class="vocab-tag clickable" data-plan='text:/INV-\\d+/'>text:/regex/</button><span class="vocab-tag">${charset}</span></div>`}
          <div style="margin-top:auto;display:flex;gap:8px;padding-top:8px;border-top:1px solid rgba(35,45,66,0.7)">
            <button class="btn btn-sm" style="flex:1;justify-content:center" data-inspect="${esc(p.id)}">Inspect &amp; YAML</button>
            <button class="btn btn-sm btn-primary" data-copy="${esc(installLines(p).join("\n"))}">Copy Install</button>
          </div>
        </article>`;
    }).join("");
  }

  function renderInstalledToggles() {
    const wrap = document.getElementById("installed-toggles");
    const coreToggleIds = ["core/quality", "core/color", "yolo/coco", "ocr/rapid", "face/yolo", "plate/anpr", "doc/layout", "safety/nsfw", "clip/open"];
    const toggleable = DATA.packs.filter((p) => coreToggleIds.includes(p.id));
    wrap.innerHTML = `<span style="color:var(--text-muted);font-weight:600">Simulated installed packs:</span>` +
      toggleable.map((p) => `
        <label class="toggle-label">
          <input type="checkbox" data-toggle-pack="${esc(p.id)}" ${state.installed.has(p.id) ? "checked" : ""} />
          <span>${esc(p.id)}</span>
        </label>`).join("") +
      `<button class="btn btn-sm" id="btn-install-none" type="button">Empty</button>
       <button class="btn btn-sm" id="btn-install-starter" type="button">@bundle/starter</button>`;
  }

  function loadPlan(query, packIds) {
    state.planQuery = query;
    if (packIds) state.installed = new Set([...state.installed, ...packIds.split(" ")]);
    document.getElementById("planner-input").value = query;
    renderInstalledToggles();
    renderPlan();
  }

  function renderPlan() {
    const out = document.getElementById("planner-output");
    const report = adviseQueryClient(state.planQuery, state.installed);
    if (!report) {
      out.innerHTML = `<div class="plan-panel" style="color:var(--text-muted)">Type a query above to inspect required packs and vLLM handoff.</div>`;
      return;
    }

    if (report.readiness === "error") {
      const { code, message, incomplete } = report.error;
      out.innerHTML = `
      <div class="plan-banner ${incomplete ? "incomplete" : "fix"}">
        <div>
          <div style="font-weight:700;font-size:0.95rem">${incomplete ? "INCOMPLETE QUERY" : "INVALID QUERY"}</div>
          <div style="font-size:0.85rem;color:var(--text-muted);margin-top:2px"><code>${esc(code)}</code> ${esc(message)}</div>
        </div>
      </div>`;
      return;
    }

    const bannerMeta = {
      ready: { cls: "ready", title: "READY — 100% Local Packs (no vLLM needed)" },
      install: { cls: "install", title: "INSTALL REQUIRED — Covered by local ONNX packs after install" },
      vlm: { cls: "vlm", title: "HYBRID / vLLM ASSISTED — Local ONNX pre-filter + vLLM handoff" },
      fix: { cls: "fix", title: "QUERY FIX NEEDED — Resolve collision or spatial role warning" }
    }[report.readiness];

    const cliCmd = `picgrep plan ${shellQuote(report.query, state.shell)}`;

    let html = `
      <div class="plan-banner ${bannerMeta.cls}">
        <div>
          <div style="font-weight:700;font-size:0.95rem">${bannerMeta.title}</div>
          <div style="font-size:0.82rem;color:var(--text-muted);margin-top:2px">
            Local pack coverage: <strong style="color:var(--text)">${report.coveragePct}%</strong> ·
            <code>${esc(cliCmd)}</code>
          </div>
        </div>
        <button class="btn btn-sm" data-copy="${esc(cliCmd)}">Copy CLI</button>
      </div>`;

    if (report.warnings.length) {
      html += `<div class="plan-panel" style="margin-bottom:14px;border-color:rgba(251,113,133,0.45)">
        <h4 style="color:var(--rose)">Warnings</h4>
        ${report.warnings.map((w) => `<div style="font-size:0.85rem">! ${esc(w)}</div>`).join("")}
      </div>`;
    }

    html += `<div class="grid-2">
      <div class="plan-panel">
        <h4>Execution Funnel <span class="pill pill-muted">Cheapest &rarr; Expensive</span></h4>
        ${report.stages.map((s, i) => `
          ${i > 0 ? `<div class="funnel-arrow">&darr;</div>` : ""}
          <div class="funnel-stage ${s.status === "vlm-handoff" ? "vlm-stage" : ""}">
            <div>
              <div style="font-family:var(--mono);font-weight:700;font-size:0.84rem">Stage ${s.index}: ${esc(s.executor)}</div>
              <div style="font-size:0.78rem;color:var(--text-muted)"><code>${esc(s.handles.join(", "))}</code></div>
            </div>
            <div style="text-align:right">
              <span class="pill ${s.status === "installed" ? "pill-ready" : s.status === "to-install" ? "pill-install" : "pill-vlm"}">${esc(s.status)}</span>
              <div style="font-family:var(--mono);font-size:0.72rem;color:var(--text-dim);margin-top:3px">${s.est_ms !== null ? `~${s.est_ms}ms` : "vLLM API"}</div>
            </div>
          </div>`).join("")}
      </div>
      <div class="plan-panel">
        <h4>Required Packs &amp; Clauses</h4>`;

    if (report.usedInstalled.length) {
      html += `<div class="pack-chips" style="margin-bottom:10px">${report.usedInstalled.map((p) => `<span class="pill pill-ready">${esc(p.id)}</span>`).join("")}</div>`;
    }
    if (report.missingPacks.length) {
      const totalMb = report.missingPacks.reduce((s, p) => s + p.download_mb, 0).toFixed(1);
      html += `<div style="font-size:0.76rem;color:var(--amber);font-weight:700;margin-bottom:6px">INSTALL (~${totalMb} MB)</div>`;
      html += report.installCmds.map((cmd) => shellChain(cmd, state.shell)).map((cmd) => `
        <div class="install-bar" style="margin-bottom:6px">
          <span><span class="prompt">$</span>${esc(cmd)}</span>
          <button class="btn btn-sm" data-copy="${esc(cmd)}">Copy</button>
        </div>`).join("");
    }

    html += `<div style="margin-top:10px;border-top:1px solid var(--border);padding-top:8px">
      ${report.clauses.map((c) => `
        <div style="display:flex;justify-content:space-between;gap:8px;font-size:0.8rem;padding:4px 0;border-bottom:1px dashed rgba(35,45,66,0.5)">
          <code>${esc(c.expr)}</code>
          <span style="color:var(--text-muted);text-align:right">${esc(c.note)}</span>
        </div>`).join("")}
    </div>`;
    if (report.notes.length) {
      html += `<div style="margin-top:6px;font-size:0.78rem;color:var(--accent)">${report.notes.map((n) => `<div>&bull; ${esc(n)}</div>`).join("")}</div>`;
    }
    html += `</div></div>`;

    if (report.vlmList.length > 0) {
      const vlmTerms = report.vlmList.map((v) => v.term).join(", ");
      const prefilterCmd = report.prefilter
        ? `picgrep -r --jsonl --contact-sheet candidates.jpg ${shellQuote(report.prefilter, state.shell)} ./images`
        : null;
      html += `<div class="vlm-box">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px">
          <strong style="color:var(--violet)">vLLM Handoff (${report.vlmList.length} term${report.vlmList.length > 1 ? "s" : ""})</strong>
          <span class="pill pill-vlm">3.2x Fewer Tokens (AgenticBench)</span>
        </div>
        ${report.vlmList.map((v) => `
          <div style="margin-bottom:8px;padding:8px 10px;border-radius:8px;background:rgba(8,11,17,0.55);border:1px solid rgba(167,139,250,0.3);font-size:0.82rem">
            <code style="color:#fff;font-weight:700">${esc(v.term)}</code>
            <span class="pill pill-vlm" style="margin-left:6px">${v.needsBoxes ? "Grounding VLM / Custom ONNX" : "Semantic VLM"}</span>
            <div style="color:var(--text-muted);margin-top:3px">${esc(v.recommendation)}</div>
          </div>`).join("")}
        <div class="code-box"># 1. Fast local pre-filter
${prefilterCmd ? `$ ${esc(prefilterCmd)}` : "# No part of this query can be checked locally without losing matches. Add a cheap filter such as -blur."}

# 2. Verify remaining terms (${esc(vlmTerms)}) via vLLM
$ vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8000</div>
      </div>`;
    }

    out.innerHTML = html;
  }

  const commandBar = (cmd) => `<div class="install-bar" style="margin-bottom:8px">
          <span><span class="prompt">$</span>${esc(cmd)}</span>
          <button class="btn btn-sm btn-primary" type="button" data-copy="${esc(cmd)}">Copy</button>
        </div>`;

  let modalOpener = null;

  function closePackModal() {
    const modal = document.getElementById("pack-modal");
    if (!modal || !modal.classList.contains("open")) return;
    modal.classList.remove("open");
    if (modalOpener && modalOpener.isConnected) modalOpener.focus();
    modalOpener = null;
  }

  // Keeps Tab inside the dialog while it covers the page.
  function trapModalFocus(e) {
    const modal = document.getElementById("pack-modal");
    if (e.key !== "Tab" || !modal || !modal.classList.contains("open")) return;
    const items = [...modal.querySelectorAll("button, input, a[href]")].filter((el) => el.offsetParent !== null);
    if (!items.length) return;
    const last = items[items.length - 1];
    const inside = modal.contains(document.activeElement);
    if (e.shiftKey && (!inside || document.activeElement === items[0])) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && (!inside || document.activeElement === last)) { e.preventDefault(); items[0].focus(); }
  }

  function openPackModal(packId) {
    const p = DATA.packs.find((x) => x.id === packId);
    if (!p) return;
    const modal = document.getElementById("pack-modal");
    const body = document.getElementById("pack-modal-body");
    const vocab = vocabOf(p);
    const aliases = Object.entries(p.aliases || {});
    const yamlText = manifestText(p);
    const files = [...p.weights, ...p.assets];

    body.innerHTML = `
      <div class="modal-head">
        <div>
          <h3 id="pack-modal-title" style="margin:0;font-family:var(--mono);font-size:1.2rem">${esc(p.id)} <span class="brand-ver">v${esc(p.version)}</span></h3>
          <div style="color:var(--text-muted);font-size:0.85rem;margin-top:4px">${esc(p.summary)}</div>
        </div>
        <button class="modal-close" id="modal-close-btn" type="button" aria-label="Close">&times;</button>
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px">
        <span class="pill pill-info">role: ${esc(p.role)}</span>
        <span class="pill pill-muted">cost: ${esc(p.cost)} (~${p.est_ms}ms)</span>
        <span class="pill pill-ready">${esc(p.license)}</span>
        <span class="pill pill-muted">${esc(p.runner)}</span>
      </div>
      <div class="modal-tabs">
        <button class="tab active" type="button" aria-pressed="true" data-modal-tab="overview">Overview &amp; Vocab</button>
        <button class="tab" type="button" aria-pressed="false" data-modal-tab="yaml">manifest.yaml</button>
        <button class="tab" type="button" aria-pressed="false" data-modal-tab="install">Install &amp; Try</button>
      </div>
      <div data-modal-pane="overview">
        ${files.length ? `
          <h4 style="margin:0 0 6px;font-size:0.84rem">SHA-256 Verified Weights &amp; Assets</h4>
          <div class="code-box">${files.map((w) => `${esc(w.name)}${formatSize(w) ? ` (${formatSize(w)})` : ""}\n  sha256: ${esc(w.sha256)}`).join("\n")}</div>` : ""}
        ${aliases.length ? `
          <h4 style="margin:12px 0 6px;font-size:0.84rem">Aliases (${aliases.length})</h4>
          <div class="vocab-preview">${aliases.map(([k, v]) => `<button type="button" class="vocab-tag clickable" data-plan="${esc(k)}">${esc(k)} &rarr; ${esc(v)}</button>`).join("")}</div>` : ""}
        ${vocab.length ? `
          <div style="display:flex;justify-content:space-between;align-items:center;margin:12px 0 6px;gap:8px">
            <h4 style="margin:0;font-size:0.84rem">Vocabulary (${vocab.length})</h4>
            <input id="modal-vocab-filter" class="input" style="min-width:160px;max-width:220px;padding:5px 9px;font-size:0.78rem" type="search" placeholder="Filter vocab..." aria-label="Filter vocabulary" />
          </div>
          <div id="modal-vocab-list" class="vocab-preview">${vocab.map((v) => `<button type="button" class="vocab-tag clickable" data-plan="${esc(v)}">${esc(v)}</button>`).join("")}</div>` : ""}
      </div>
      <div data-modal-pane="yaml" style="display:none">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
          <a href="${esc(manifestUrl(p))}" target="_blank" rel="noopener" style="font-family:var(--mono);font-size:0.78rem">registry/packages/${esc(p.id)}/manifest.yaml</a>
          ${yamlText ? `<button class="btn btn-sm" type="button" data-copy="${esc(yamlText)}">Copy YAML</button>` : ""}
        </div>
        ${yamlText ? `<pre class="code-box" style="margin:0;max-height:360px;overflow:auto" tabindex="0">${esc(yamlText)}</pre>`
          : `<p style="font-size:0.85rem;color:var(--text-muted)">Open the link above to read the manifest on GitHub.</p>`}
      </div>
      <div data-modal-pane="install" style="display:none">
        ${installLines(p).map(commandBar).join("")}
        ${p.is_ecosystem ? `<p style="font-size:0.85rem;color:var(--amber)">${esc(tier2Prerequisite(p))}
          <a href="https://github.com/sunmodza/picgrep/blob/main/docs/ARCHITECTURE.md#3-tier-2-isolated-plugin-protocol-json-rpc-20" target="_blank" rel="noopener">Protocol &rarr;</a></p>` : ""}
        <h4 style="margin:12px 0 6px;font-size:0.84rem">Try Example Queries in Planner</h4>
        <div style="display:flex;flex-wrap:wrap;gap:8px">
          ${p.examples.map((ex) => `<button class="preset-chip" type="button" data-plan="${esc(ex)}">${esc(ex)}</button>`).join("")}
        </div>
      </div>
    `;
    modalOpener = document.activeElement;
    modal.classList.add("open");
    document.getElementById("modal-close-btn").onclick = closePackModal;
    document.getElementById("modal-close-btn").focus();

    body.querySelectorAll("[data-modal-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        selectTab(body.querySelectorAll("[data-modal-tab]"), btn);
        const target = btn.dataset.modalTab;
        body.querySelectorAll("[data-modal-pane]").forEach((pane) => {
          pane.style.display = pane.dataset.modalPane === target ? "" : "none";
        });
      });
    });

    const vf = document.getElementById("modal-vocab-filter");
    const vl = document.getElementById("modal-vocab-list");
    if (vf && vl) {
      vf.addEventListener("input", () => {
        const fq = vf.value.trim().toLowerCase();
        const filtered = fq ? vocab.filter((v) => v.toLowerCase().includes(fq)) : vocab;
        vl.innerHTML = filtered.map((v) => `<button type="button" class="vocab-tag clickable" data-plan="${esc(v)}">${esc(v)}</button>`).join("");
      });
    }
  }

  // ---------- Community Pack Builder ----------
  const EMPTY_FILE_SHA = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

  // Runner per role, default first. onnx-ocr, onnx-clip and onnx-siglip are left out on purpose: they need two weights
  // and a dictionary or tokenizer, which this one-weight form cannot describe. submit.html links to complete manifests.
  const RUNNERS_BY_ROLE = {
    detector: ["onnx-yolo", "onnx-detr", "onnx-pose", "onnx-seg"],
    classifier: ["onnx-classifier", "onnx-embed", "onnx-score"],
    enricher: ["onnx-enricher", "onnx-classifier"],
    open_vocab: ["plugin/http", "plugin/stdio"]
  };
  const ACTIVATION_RUNNERS = new Set(["onnx-detr", "onnx-classifier", "onnx-enricher"]);
  // The pose runner derives these tags from the keypoints, so the manifest has to declare them.
  const POSE_TAGS = ["hands_up", "arms_raised", "standing", "sitting", "lying", "facing_camera", "full_body", "close_up"];

  const BUILDER_FIELDS = [
    "id", "version", "role", "runner", "cost", "license", "desc", "vocab", "aliases", "weight-url", "sha",
    "input-size", "color", "scale", "activation", "box-format"
  ];
  // Sizes that most models of a runner use; the runners themselves fall back to the same numbers.
  const INPUT_SIZES = { "onnx-yolo": "640", "onnx-detr": "640", "onnx-pose": "640", "onnx-seg": "512" };
  const MAX_INPUT_SIDE = 8192; // same limit as Manifest::validate
  const defaultInputSize = (runner) => (runner.startsWith("plugin/") ? "" : INPUT_SIZES[runner] || "224");
  const BUILDER_PRESETS = {
    yolo: {
      id: "safety/ppe-v1", version: "1.0.0", role: "detector", runner: "onnx-yolo",
      cost: "medium", license: "Apache-2.0",
      desc: "Hard-hat, safety-vest, and forklift detector via zero-code ONNX Runtime.",
      vocab: "hard_hat, safety_vest, forklift",
      aliases: "helmet:hard_hat, vest:safety_vest",
      "weight-url": "https://huggingface.co/your-org/ppe-onnx/resolve/main/ppe_v1.onnx",
      "input-size": "640", color: "rgb", scale: "unit"
    },
    classifier: {
      id: "content/scene-v1", version: "1.0.0", role: "classifier", runner: "onnx-classifier",
      cost: "low", license: "MIT",
      desc: "Lightweight ONNX image classifier for studio, outdoor, and screenshot tags.",
      vocab: "studio_photo, outdoor_scene, ui_screenshot, whiteboard",
      aliases: "screenshot:ui_screenshot",
      "weight-url": "https://huggingface.co/your-org/scene-clf/resolve/main/scene_v1.onnx",
      "input-size": "224", color: "rgb", scale: "imagenet"
    },
    plugin: {
      id: "community/qwen25vl-adapter", version: "0.1.0", role: "open_vocab", runner: "plugin/http",
      cost: "high", license: "Apache-2.0",
      desc: "Tier-2 adapter in front of Qwen2.5-VL that answers the picgrep JSON-RPC infer method.",
      vocab: "wearing_helmet, cracked_screen, smiling",
      aliases: "",
      "weight-url": "",
      color: "rgb", scale: "unit"
    }
  };

  // Same rule as Manifest::is_commercial_friendly in crates/picgrep-core/src/manifest.rs.
  function isCommercialLicense(license) {
    // Whole words only: "Limited" contains "mit" and "Licence" contains "nc".
    const words = license.toLowerCase().split(/[^\p{Alphabetic}\p{N}]+/u).filter(Boolean);
    const joined = words.join("");
    if (joined.includes("noncommercial") || joined.includes("research")) return false;
    if (words.some((w) => /^(nc|limited|evaluation)$|^a?gpl/.test(w))) return false;
    return words.some((w) => /^(mit|isc|zlib|ncsa|unlicense|cc0|0bsd|(apache|bsd|mpl)\d*)$/.test(w));
  }

  const isPlainFileName = (name) => /^[A-Za-z0-9_][A-Za-z0-9._%+-]*$/.test(name) && !name.includes("..") && !name.endsWith(".");
  const isReservedName = (name) => /^(con|prn|aux|nul|com\d|lpt\d)(\.|$)/i.test(name);

  function idProblem(id) {
    if (!/^[a-z0-9][a-z0-9_-]*\/[a-z0-9][a-z0-9._-]*$/.test(id)) {
      return "`id` must match `<namespace>/<name>` (lowercase, e.g. `safety/ppe-v1`).";
    }
    if (id.includes("..") || id.endsWith(".") || id.split("/").some((s) => s.length > 64 || isReservedName(s)) || id.startsWith("bundle/")) {
      return `\`${id}\` cannot be used as a package id: no \`..\`, no final dot, no reserved name, at most 64 characters per part.`;
    }
    if (DATA.packs.some((p) => p.id === id)) return `\`${id}\` already exists in the registry. Choose another id.`;
    return null;
  }

  // Splits a command on spaces; double quotes keep an argument together.
  function splitCommand(text) {
    return (text.match(/(?:"[^"]*"|[^\s"])+/g) || []).map((arg) => arg.replace(/"/g, ""));
  }

  function buildPack(form) {
    const id = form.id.trim().toLowerCase();
    const version = form.version.trim();
    const license = form.license.trim();
    const { role, runner, cost } = form;
    const source = form["weight-url"].trim();
    const sha = form.sha.trim().toLowerCase();
    const isTier2 = runner.startsWith("plugin/");
    const errors = [];
    const warnings = [];

    const badId = idProblem(id);
    if (badId) errors.push(badId);
    if (!version) errors.push("`version` is required.");
    if (!license) errors.push("`license` is required.");
    if (!(RUNNERS_BY_ROLE[role] || []).includes(runner)) {
      errors.push(`Runner \`${runner}\` cannot fill the role \`${role}\`. Use ${(RUNNERS_BY_ROLE[role] || []).join(", ")}.`);
    }

    // Source of the model
    const weightName = source.split(/[?#]/)[0].split("/").pop();
    const command = runner === "plugin/stdio" ? splitCommand(source) : [];
    if (source.includes("your-org")) {
      errors.push(`Replace the placeholder weight URL with ${isTier2 ? "the endpoint or command of your own adapter" : "the address of your own model"}.`);
    } else if (!isTier2) {
      if (!/^https:\/\/[^/\s]+\/\S+$/.test(source)) errors.push("The weight URL must be an `https://` address (Hugging Face / GitHub Releases).");
      else if (!isPlainFileName(weightName) || isReservedName(weightName)) errors.push("The weight URL must end in a plain file name such as `model.onnx`.");
    } else if (runner === "plugin/http") {
      if (!/^https?:\/\/[^/\s]+/.test(source)) errors.push("A plugin/http pack needs the `http://` or `https://` endpoint of your adapter.");
    } else if (!command.length || /^https?:\/\//i.test(source)) {
      errors.push("A plugin/stdio pack needs the command that starts your plugin, e.g. `uv tool run --no-config my-plugin`, not a URL.");
    }
    const [, width, height = width] = form["input-size"].trim().match(/^(\d+)(?:\s*[x,]\s*(\d+))?$/i) || [];
    if (!isTier2) {
      if (![width, height].every((side) => side >= 1 && side <= MAX_INPUT_SIDE)) {
        errors.push(`\`input_size\` must be the size in pixels that the model expects, e.g. \`640\` or \`640x480\` (width x height), at most ${MAX_INPUT_SIDE}.`);
      }
      if (!sha) errors.push("Fill in the SHA-256 of your weight file.");
      else if (sha === EMPTY_FILE_SHA) errors.push("Replace the placeholder SHA-256: this is the hash of an empty file.");
      else if (!/^[0-9a-f]{64}$/.test(sha)) errors.push("`sha256` must be exactly 64 hex characters.");
    }

    // Vocabulary
    const splitList = (text) => text.split(",").map((s) => s.trim()).filter(Boolean);
    const vocab = splitList(form.vocab);
    const aliases = [];
    for (const item of splitList(form.aliases)) {
      const pair = item.split(":").map((s) => s.trim());
      if (pair.length === 2 && pair[0] && pair[1]) aliases.push(pair);
      else errors.push(`Alias \`${item}\` must look like \`helmet:hard_hat\`.`);
    }
    if (role !== "open_vocab" && !vocab.length) errors.push("List the classes or tags of the model: without them nothing can be queried.");
    const known = new Set(runner === "onnx-pose" ? [...vocab, ...POSE_TAGS] : vocab);
    const aliased = new Set(aliases.map(([, target]) => target));
    const queryable = (name) => IDENT_RE.test(name) && name === name.toLowerCase() && !SPATIAL_OPS.has(name);
    const suggest = (name) => {
      const fixed = name.toLowerCase().replace(/[^a-z0-9_-]+/g, "_").replace(/^[_-]+|[_-]+$/g, "");
      return queryable(fixed) ? ` Try \`${fixed}\`, or add an alias for it.` : " Add an alias for it.";
    };
    for (const name of vocab) {
      if (aliased.has(name)) continue;
      if (!queryable(name)) errors.push(`\`${name}\` is not a lower-case query word.${suggest(name)}`);
      else if (/^\d/.test(name)) {
        warnings.push(`picgrep 0.3.6 and older cannot query \`${name}\`, because it starts with a digit. An alias such as \`one_girl:1girl\` helps those users.`);
      }
    }
    for (const [alias, target] of aliases) {
      if (!queryable(alias)) errors.push(`Alias \`${alias}\` is not a lower-case query word.`);
      if (known.has(alias)) errors.push(`Alias \`${alias}\` hides the class or tag of the same name.`);
      if (!known.has(target)) errors.push(`Alias \`${alias}\` points to \`${target}\`, which is not in the list of classes or tags.`);
    }

    const commercial = isCommercialLicense(license);
    if (license && !commercial) {
      warnings.push(`\`commercial_use\` is false because \`${license}\` is not a known permissive license. Change it in the YAML if the license allows commercial use.`);
    }

    // JSON strings are valid double-quoted YAML, so no text can break the file or change its type.
    const str = (s) => JSON.stringify(s);
    const list = (key, names) => (names.length ? [`${key}:`, ...names.map((n) => `  - ${str(n)}`)] : [`${key}: []`]);
    const yaml = [
      `id: ${str(id || "namespace/model")}`,
      `version: ${str(version || "1.0.0")}`,
      `license: ${str(license)}`,
      `commercial_use: ${commercial}`,
      `description: ${str(form.desc.trim() || "Community model pack for picgrep.")}`,
      `role: ${role}`,
      `cost: ${cost}`,
      `runner: ${runner}`,
      "default_conf: 0.35",
      "cache_conf_floor: 0.15",
      `est_ms: ${{ very_low: "0.5", low: "6.0", medium: "14.0" }[cost] || "80.0"}`
    ];

    if (!isTier2) {
      yaml.push(`input_size: [${Number(width) || 0}, ${Number(height) || 0}]`);
      yaml.push("preprocess:", `  color_order: ${form.color}`, `  scale: ${form.scale}`);
      if (runner === "onnx-yolo") {
        const yolox = form.color === "bgr" && form.scale === "raw255";
        yaml.push("  pad_value: 114", `  letterbox_align: ${yolox ? "top_left" : "center"}`, `  decode_grid: ${yolox}`);
      }
      if (ACTIVATION_RUNNERS.has(runner) && form.activation) yaml.push(`  activation: ${form.activation}`);
      if (runner === "onnx-detr" && form["box-format"]) yaml.push(`  box_format: ${form["box-format"]}`);
    }

    yaml.push(...list(role === "detector" ? "classes" : "tags", vocab));
    if (runner === "onnx-pose") yaml.push(...list("tags", POSE_TAGS));
    yaml.push(...(aliases.length ? ["aliases:", ...aliases.map(([k, v]) => `  ${str(k)}: ${str(v)}`)] : ["aliases: {}"]));

    if (!isTier2) {
      yaml.push("weights:", `  - name: ${str(weightName || "model.onnx")}`, `    url: ${str(source)}`, `    sha256: ${str(sha)}`);
    } else {
      yaml.push("weights: []", "plugin:");
      if (runner === "plugin/http") yaml.push("  transport: http", `  endpoint: ${str(source)}`);
      else {
        yaml.push("  transport: stdio");
        if (command[0] === "uv") yaml.push("  env_type: uv_venv");
        yaml.push(`  command: ${JSON.stringify(command)}`);
      }
    }

    return {
      id,
      errors,
      warnings,
      yaml: yaml.join("\n") + "\n",
      targetPath: `registry/packages/${id || "namespace/model"}/manifest.yaml`
    };
  }

  // Keeps the chosen runner when the new role still allows it.
  function keepRunnerAllowed() {
    const runner = document.getElementById("pb-runner");
    const allowed = RUNNERS_BY_ROLE[document.getElementById("pb-role").value];
    if (!allowed.includes(runner.value)) runner.value = allowed[0];
  }

  // Follows the runner until the user enters another size.
  let suggestedInputSize = "640";
  function suggestInputSize() {
    const field = document.getElementById("pb-input-size");
    const size = defaultInputSize(document.getElementById("pb-runner").value);
    if (!size) return;
    if (!field.value.trim() || field.value.trim() === suggestedInputSize) field.value = size;
    suggestedInputSize = size;
  }

  function updatePackBuilder() {
    const form = Object.fromEntries(BUILDER_FIELDS.map((f) => [f, document.getElementById(`pb-${f}`).value]));
    const pack = buildPack(form);

    const show = (id, visible) => { document.getElementById(id).style.display = visible ? "" : "none"; };
    const isTier2 = form.runner.startsWith("plugin/");
    show("pb-sha-field", !isTier2);
    show("pb-input-size-field", !isTier2);
    show("pb-color-field", !isTier2);
    show("pb-scale-field", !isTier2);
    show("pb-activation-field", ACTIVATION_RUNNERS.has(form.runner));
    show("pb-box-format-field", form.runner === "onnx-detr");
    document.getElementById("pb-weight-url-label").textContent = {
      "plugin/http": "endpoint of your adapter (must speak the picgrep JSON-RPC)",
      "plugin/stdio": "command that starts your plugin"
    }[form.runner] || "weight URL (Hugging Face / GitHub Releases)";
    document.getElementById("pb-weight-url").placeholder = {
      "plugin/http": "http://127.0.0.1:8000/v1/picgrep/infer",
      "plugin/stdio": "uv tool run --no-config my-plugin"
    }[form.runner] || "https://huggingface.co/<org>/<repo>/resolve/main/model.onnx";

    document.getElementById("pb-target-path").textContent = pack.targetPath;
    document.getElementById("pb-yaml-preview").textContent = pack.yaml;
    document.getElementById("pb-copy-yaml").dataset.copy = pack.yaml;
    document.getElementById("pb-download-yaml").onclick = () => {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([pack.yaml], { type: "text/yaml" }));
      a.download = "manifest.yaml";
      a.click();
      URL.revokeObjectURL(a.href);
    };

    const pill = document.getElementById("pb-status-pill");
    pill.className = `pill ${pack.errors.length ? "pill-fix" : "pill-ready"}`;
    pill.textContent = pack.errors.length ? `${pack.errors.length} TO FIX` : "VALID · READY FOR PR";
    const list = document.getElementById("pb-errors");
    list.style.display = pack.errors.length || pack.warnings.length ? "block" : "none";
    list.innerHTML = pack.errors.map((e) => `<div>! ${esc(e)}</div>`).join("") +
      pack.warnings.map((w) => `<div style="color:var(--amber)">${esc(w)}</div>`).join("");

    const prLink = document.getElementById("pb-github-pr");
    if (pack.errors.length) {
      prLink.removeAttribute("href");
      prLink.setAttribute("aria-disabled", "true");
    } else {
      prLink.href = `https://github.com/sunmodza/picgrep/new/main?filename=${encodeURIComponent(pack.targetPath)}&value=${encodeURIComponent(pack.yaml)}&message=${encodeURIComponent(`feat(registry): add ${pack.id} pack`)}`;
      prLink.removeAttribute("aria-disabled");
    }
  }

  function init() {
    state.shell = isWindows() ? "powershell" : "posix";
    document.querySelectorAll(".tab, .install-tab").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.classList.contains("active")));
    });

    // 1. Home Hero OS install switcher (if present)
    const installCmdsByOs = {
      unix: "curl -fsSL https://sunmodza.github.io/picgrep/install.sh | sh",
      windows: "irm https://sunmodza.github.io/picgrep/install.ps1 | iex",
      cargo: "cargo install --git https://github.com/sunmodza/picgrep picgrep-cli",
      try: 'picgrep -r "cat{2} on sofa -dog" ./photos'
    };
    const heroCmdEl = document.getElementById("hero-install-cmd");
    const heroCopyEl = document.getElementById("hero-install-copy");
    if (heroCmdEl && heroCopyEl) {
      const defaultOs = isWindows() ? "windows" : "unix";
      const setOs = (os) => {
        const osTabs = [...document.querySelectorAll("[data-install-os]")];
        selectTab(osTabs, osTabs.find((b) => b.dataset.installOs === os));
        const cmd = installCmdsByOs[os] || installCmdsByOs.unix;
        heroCmdEl.textContent = cmd;
        heroCopyEl.dataset.copy = cmd;
      };
      setOs(defaultOs);
      document.querySelectorAll("[data-install-os]").forEach((btn) => {
        btn.addEventListener("click", () => setOs(btn.dataset.installOs));
      });
    }

    // Home visual toggle (Funnel GIF vs Architecture SVG)
    document.querySelectorAll("[data-diagram-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        selectTab(document.querySelectorAll("[data-diagram-tab]"), btn);
        const target = btn.dataset.diagramTab;
        document.querySelectorAll("[data-diagram-pane]").forEach((pane) => {
          pane.style.display = pane.dataset.diagramPane === target ? "" : "none";
        });
      });
    });

    // 2. Pack Hub page (`packs.html`)
    if (document.getElementById("pack-grid")) {
      renderRegistryStats();
      renderBundles();
      renderPacks();
      document.getElementById("pack-search")?.addEventListener("input", (e) => {
        state.packQuery = e.target.value;
        renderPacks();
      });
      document.getElementById("pack-commercial-only")?.addEventListener("change", (e) => {
        state.packCommercialOnly = e.target.checked;
        renderPacks();
      });
      document.getElementById("pack-sort")?.addEventListener("change", (e) => {
        state.packSort = e.target.value;
        renderPacks();
      });
      document.querySelectorAll("[data-pack-role]").forEach((btn) => {
        btn.addEventListener("click", () => {
          selectTab(document.querySelectorAll("[data-pack-role]"), btn);
          state.packRole = btn.dataset.packRole;
          renderPacks();
        });
      });
      // Switch between `35 Packs` and `11 Bundles` cleanly on packs.html
      document.querySelectorAll("[data-hub-tab]").forEach((btn) => {
        btn.addEventListener("click", () => {
          selectTab(document.querySelectorAll("[data-hub-tab]"), btn);
          const target = btn.dataset.hubTab;
          document.querySelectorAll("[data-hub-pane]").forEach((pane) => {
            pane.style.display = pane.dataset.hubPane === target ? "" : "none";
          });
        });
      });
    }

    // 3. Query Planner + Use-Case Finder page (`planner.html`)
    const planInput = document.getElementById("planner-input");
    if (planInput) {
      const urlQ = new URLSearchParams(window.location.search).get("q");
      if (urlQ) state.planQuery = urlQ;
      planInput.value = state.planQuery;
      renderInstalledToggles();
      renderPlan();
      planInput.addEventListener("input", (e) => {
        state.planQuery = e.target.value;
        renderPlan();
      });
      const shellSelect = document.getElementById("shell-select");
      shellSelect.value = state.shell;
      shellSelect.addEventListener("change", () => {
        state.shell = shellSelect.value;
        renderPlan();
        renderUseCases();
      });
    }
    if (document.getElementById("usecase-grid")) {
      renderUseCases();
      document.getElementById("usecase-search")?.addEventListener("input", (e) => {
        state.ucQuery = e.target.value;
        renderUseCases();
      });
      document.querySelectorAll("[data-uc-filter]").forEach((btn) => {
        btn.addEventListener("click", () => {
          selectTab(document.querySelectorAll("[data-uc-filter]"), btn);
          state.ucFilter = btn.dataset.ucFilter;
          renderUseCases();
        });
      });
    }

    // 4. Community Pack Builder page (`submit.html`)
    if (document.getElementById("pack-builder-form")) {
      updatePackBuilder();
      document.getElementById("pack-builder-form").addEventListener("input", updatePackBuilder);
      document.getElementById("pack-builder-form").addEventListener("change", (e) => {
        if (e.target.id === "pb-role") keepRunnerAllowed();
        if (["pb-role", "pb-runner"].includes(e.target.id)) suggestInputSize();
        updatePackBuilder();
      });
      document.querySelectorAll("[data-builder-preset]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const preset = BUILDER_PRESETS[btn.dataset.builderPreset];
          if (!preset) return;
          for (const field of BUILDER_FIELDS) document.getElementById(`pb-${field}`).value = preset[field] ?? "";
          suggestedInputSize = preset["input-size"] ?? "";
          updatePackBuilder();
        });
      });
    }

    // 5. Benchmarks page (`benchmarks.html`) tab switcher
    document.querySelectorAll("[data-bench-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        selectTab(document.querySelectorAll("[data-bench-tab]"), btn);
        const target = btn.dataset.benchTab;
        document.querySelectorAll("[data-bench-pane]").forEach((pane) => {
          pane.style.display = pane.dataset.benchPane === target ? "" : "none";
        });
      });
    });

    // 6. Live-sync header version badge with latest GitHub Release (cached 30 min in sessionStorage)
    const brandVer = document.querySelector(".brand .brand-ver");
    if (brandVer) {
      const CACHE_KEY = "picgrep_latest_release_v1";
      const applyVer = (tag) => {
        if (tag && /^v\d+\.\d+\.\d+/.test(tag)) {
          brandVer.textContent = `${tag} · MIT`;
        }
      };
      try {
        const cached = JSON.parse(sessionStorage.getItem(CACHE_KEY) || "null");
        if (cached && cached.tag && Date.now() - cached.ts < 30 * 60 * 1000) {
          applyVer(cached.tag);
        } else {
          fetch("https://api.github.com/repos/sunmodza/picgrep/releases/latest", {
            headers: { Accept: "application/vnd.github+json" },
          })
            .then((r) => (r.ok ? r.json() : null))
            .then((d) => {
              if (d && d.tag_name) {
                applyVer(d.tag_name);
                try {
                  sessionStorage.setItem(CACHE_KEY, JSON.stringify({ tag: d.tag_name, ts: Date.now() }));
                } catch (_) {}
              }
            })
            .catch(() => {});
        }
      } catch (_) {}
    }

    // 7. Responsive mobile navigation drawer
    const topbar = document.querySelector(".topbar");
    const navToggle = document.querySelector(".nav-toggle");
    if (topbar && navToggle) {
      const closeNav = () => {
        topbar.classList.remove("nav-open");
        navToggle.setAttribute("aria-expanded", "false");
      };
      navToggle.addEventListener("click", (e) => {
        e.stopPropagation();
        const open = topbar.classList.toggle("nav-open");
        navToggle.setAttribute("aria-expanded", String(open));
      });
      topbar.querySelectorAll(".nav a").forEach((a) => a.addEventListener("click", closeNav));
      document.addEventListener("click", (e) => {
        if (topbar.classList.contains("nav-open") && !topbar.contains(e.target)) closeNav();
      });
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape") closeNav();
      });
    }

    // Global delegated clicks (copy, deep-link to planner, inspect modal, toggles)
    document.addEventListener("click", (e) => {
      const copyBtn = e.target.closest("[data-copy]");
      if (copyBtn) { copyText(copyBtn.dataset.copy, copyBtn); return; }

      const planBtn = e.target.closest("[data-plan]");
      if (planBtn) {
        const q = planBtn.dataset.plan;
        const localInput = document.getElementById("planner-input");
        if (localInput) {
          closePackModal();
          loadPlan(q, planBtn.dataset.planPacks);
          localInput.scrollIntoView({ behavior: "smooth", block: "center" });
        } else {
          window.location.href = `planner.html?q=${encodeURIComponent(q)}`;
        }
        return;
      }

      const inspectBtn = e.target.closest("[data-inspect]");
      if (inspectBtn) { openPackModal(inspectBtn.dataset.inspect); return; }

      if (e.target.id === "btn-install-none") {
        state.installed = new Set();
        renderInstalledToggles();
        renderPlan();
      } else if (e.target.id === "btn-install-starter") {
        state.installed = new Set(["core/quality", "core/color", "yolo/coco", "ocr/rapid"]);
        renderInstalledToggles();
        renderPlan();
      } else if (e.target.id === "pack-modal") {
        closePackModal();
      }
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closePackModal();
      trapModalFocus(e);
    });

    document.addEventListener("change", (e) => {
      const cb = e.target.closest("[data-toggle-pack]");
      if (!cb) return;
      const pid = cb.dataset.togglePack;
      if (cb.checked) state.installed.add(pid);
      else state.installed.delete(pid);
      renderPlan();
    });
  }

  document.addEventListener("DOMContentLoaded", init);

  // website/tests load this file with a `module` object; browsers have none.
  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      state, shellQuote, shellChain, tokenizeQuery, parseQuery, foldAttributes, formatQuery, regexProblem,
      adviseQueryClient, resolveTermInPack, vocabOf, registryStats, formatSize, installLines, copyText, renderPacks, renderPlan,
      renderUseCases, renderRegistryStats, openPackModal, closePackModal, BUILDER_PRESETS, RUNNERS_BY_ROLE, defaultInputSize,
      buildPack, isCommercialLicense
    };
  }
})();
