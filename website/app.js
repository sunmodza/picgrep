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
    planQuery: '-blur person text:/INV-\\d+/ near forklift'
  };

  function esc(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function copyText(text, btn) {
    const done = () => {
      if (!btn) return;
      const orig = btn.textContent;
      btn.textContent = "Copied!";
      setTimeout(() => { btn.textContent = orig; }, 1200);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done).catch(() => fallbackCopy(text, done));
    } else {
      fallbackCopy(text, done);
    }
  }

  function fallbackCopy(text, cb) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand("copy"); } catch (_) {}
    document.body.removeChild(ta);
    cb();
  }

  function resolveTermInPack(pack, lower) {
    if (pack.aliases && pack.aliases[lower]) return pack.aliases[lower];
    if (pack.classes && pack.classes.includes(lower)) return lower;
    if (pack.tags && pack.tags.includes(lower)) return lower;
    return null;
  }

  function isDeterministicPack(pack) {
    return !pack.is_ecosystem && pack.role !== "open_vocab" && pack.role !== "vlm";
  }

  function tokenizeQuery(input) {
    const tokens = [];
    let i = 0;
    while (i < input.length) {
      const ch = input[i];
      if (/\s/.test(ch)) { i++; continue; }
      if ("()|,".includes(ch)) { tokens.push({ type: "punct", value: ch }); i++; continue; }
      if (ch === "+" && (i + 1 >= input.length || /\s/.test(input[i + 1]))) {
        tokens.push({ type: "punct", value: "+" }); i++; continue;
      }
      if (input.slice(i, i + 5).toLowerCase() === "text:") {
        let j = i + 5;
        if (input[j] === '"' || input[j] === "/") {
          const delim = input[j]; j++;
          while (j < input.length && input[j] !== delim) { if (input[j] === "\\") j++; j++; }
          if (j < input.length) j++;
          while (j < input.length && !/[\s()|,]/.test(input[j])) j++;
          tokens.push({ type: "ocr", value: input.slice(i, j) });
          i = j; continue;
        }
      }
      if (ch === "@") {
        let j = i + 1;
        while (j < input.length && /[a-zA-Z0-9_-]/.test(input[j])) j++;
        tokens.push({ type: "anchor", value: input.slice(i, j) });
        i = j; continue;
      }
      if (ch === "-") {
        if (input[i + 1] === "(") { tokens.push({ type: "neg", value: "-" }); i++; continue; }
        let j = i + 1;
        while (j < input.length && !/[\s()|,]/.test(input[j])) j++;
        const word = input.slice(i + 1, j);
        if (word.length > 0) { tokens.push({ type: "term", value: word, negated: true }); i = j; continue; }
      }
      let j = i;
      while (j < input.length && !/[\s()|,]/.test(input[j])) j++;
      const raw = input.slice(i, j);
      if (SPATIAL_OPS.has(raw.toLowerCase())) tokens.push({ type: "spatial", value: raw.toLowerCase() });
      else tokens.push({ type: "term", value: raw, negated: false });
      i = j;
    }
    return tokens;
  }

  function parseTermToken(raw) {
    let s = raw;
    let conf = null;
    const tilde = s.indexOf("~");
    if (tilde !== -1) { conf = parseFloat(s.slice(tilde + 1)); s = s.slice(0, tilde); }
    let quantifier = "";
    const qMatch = s.match(/(\{\d+(?:,\d*)?\}|[?*+])$/);
    if (qMatch) { quantifier = qMatch[1]; s = s.slice(0, -quantifier.length); }
    let namespace = null;
    let inlineAttrs = [];
    let name = s;
    if (s.includes(":")) {
      const parts = s.split(":");
      name = parts[parts.length - 1];
      const prefix = parts[0];
      const isNs = DATA.packs.some(
        (p) => p.namespace.toLowerCase() === prefix.toLowerCase() || p.id.toLowerCase() === prefix.toLowerCase()
      );
      if (isNs && parts.length === 2) namespace = prefix.toLowerCase();
      else inlineAttrs = parts.slice(0, -1);
    }
    return { raw, name, namespace, inlineAttrs, quantifier, conf, anchors: [] };
  }

  function adviseQueryClient(query, installedSet) {
    const trimmed = query.trim();
    if (!trimmed) return null;

    const rawTokens = tokenizeQuery(trimmed);
    const tokens = [];
    for (let i = 0; i < rawTokens.length; i++) {
      const tk = rawTokens[i];
      if (tk.type === "anchor") {
        const prev = tokens[tokens.length - 1];
        if (prev && (prev.type === "term" || prev.type === "ocr")) {
          prev.anchors = prev.anchors || [];
          prev.anchors.push(tk.value);
        }
        continue;
      }
      tokens.push({ ...tk, anchors: [] });
    }

    for (let i = 0; i < tokens.length; i++) {
      if (tokens[i].type === "spatial") {
        if (tokens[i - 1]) tokens[i - 1].inSpatial = true;
        if (tokens[i + 1]) tokens[i + 1].inSpatial = true;
      }
    }

    const folded = [];
    for (let i = 0; i < tokens.length; i++) {
      const cur = tokens[i];
      const next = tokens[i + 1];
      if (cur.type === "term" && !cur.negated && next && next.type === "term" && !next.negated) {
        const curParsed = parseTermToken(cur.value);
        const nextParsed = parseTermToken(next.value);
        const curLower = curParsed.name.toLowerCase();
        const nextLower = nextParsed.name.toLowerCase();
        const isEnricher = DATA.packs.some((p) => p.role === "enricher" && resolveTermInPack(p, curLower))
          && !DATA.packs.some((p) => p.role === "detector" && resolveTermInPack(p, curLower));
        const isDetector = DATA.packs.some((p) => p.role === "detector" && resolveTermInPack(p, nextLower));
        if (isEnricher && isDetector && !curParsed.namespace && !curParsed.quantifier) {
          next.foldedAttrs = (next.foldedAttrs || []).concat([curParsed.name]);
          continue;
        }
      }
      folded.push(cur);
    }

    const packTerms = new Map();
    const vlmReqs = new Map();
    const clauses = [];
    const warnings = [];
    const notes = [];
    const detFragments = [];
    let hasFix = false;

    const addPackTerm = (packId, label) => {
      if (!packTerms.has(packId)) packTerms.set(packId, new Set());
      packTerms.get(packId).add(label);
    };

    for (const tk of folded) {
      if (tk.type === "punct" || tk.type === "neg" || tk.type === "spatial") continue;

      if (tk.type === "ocr") {
        const ocrPack = DATA.packs.find((p) => p.role === "ocr");
        const isInst = installedSet.has(ocrPack.id);
        addPackTerm(ocrPack.id, tk.value);
        clauses.push({
          expr: tk.value + (tk.anchors.length ? " " + tk.anchors.join(" ") : ""),
          coverage: isInst ? "installed" : "registry",
          packId: ocrPack.id,
          role: "ocr",
          note: isInst ? `Ready via ${ocrPack.id}` : `Install ${ocrPack.id}`
        });
        detFragments.push(tk.value + (tk.anchors.length ? " " + tk.anchors.join(" ") : ""));
        continue;
      }

      if (tk.type === "term") {
        const parsed = parseTermToken(tk.value);
        const allAttrs = (tk.foldedAttrs || []).concat(parsed.inlineAttrs);
        const lower = parsed.name.toLowerCase();
        const displayExpr = (tk.negated ? "-" : "") +
          (tk.foldedAttrs && tk.foldedAttrs.length ? tk.foldedAttrs.join(" ") + " " : "") +
          tk.value + (tk.anchors.length ? " " + tk.anchors.join(" ") : "");

        let attrsOk = true;
        for (const attr of allAttrs) {
          const aLower = attr.toLowerCase();
          const enr = DATA.packs.find((p) => p.role === "enricher" && resolveTermInPack(p, aLower));
          if (enr) {
            const canon = resolveTermInPack(enr, aLower);
            const isInst = installedSet.has(enr.id);
            addPackTerm(enr.id, `${canon} (on ${parsed.name})`);
            clauses.push({
              expr: `${attr}:${parsed.name}`,
              coverage: isInst ? "installed" : "registry",
              packId: enr.id,
              role: "enricher",
              note: isInst ? `Crop enricher: ${enr.id}` : `Install ${enr.id}`
            });
          } else {
            attrsOk = false;
            const key = `${attr}:${parsed.name}`;
            vlmReqs.set(key, {
              term: key,
              needsBoxes: false,
              reason: `No local enricher pack for attribute \`${attr}\` on \`${parsed.name}\`.`,
              recommendation: `Locate \`${parsed.name}\` with picgrep first, then verify \`${attr}\` via vLLM.`
            });
            clauses.push({ expr: key, coverage: "vlm", packId: null, role: "vlm", note: "Needs vLLM semantic check" });
          }
        }

        let matches = [];
        for (const p of DATA.packs) {
          if (!isDeterministicPack(p)) continue;
          if (parsed.namespace && p.namespace.toLowerCase() !== parsed.namespace && p.id.toLowerCase() !== parsed.namespace) continue;
          const canon = resolveTermInPack(p, lower);
          if (canon) matches.push({ pack: p, canon });
        }

        if (tk.inSpatial) {
          const detOnly = matches.filter((m) => m.pack.role === "detector");
          if (detOnly.length > 0) matches = detOnly;
          else if (matches.length > 0) {
            hasFix = true;
            const m = matches[0].pack;
            const msg = `\`${parsed.name}\` is a whole-image tag (${m.id}) — spatial ops require bounding boxes.`;
            warnings.push(msg);
            clauses.push({ expr: displayExpr, coverage: "fix", packId: m.id, role: m.role, note: msg });
            continue;
          }
        }

        if (matches.length > 1 && !parsed.namespace) {
          // Deduplicate model size variants within the same namespace (e.g. yolo/coco vs yolo/coco-nano)
          const byNs = new Map();
          for (const m of matches) {
            const ns = m.pack.namespace.toLowerCase();
            const cur = byNs.get(ns);
            if (!cur || m.pack.id === "yolo/coco" || (cur.pack.id !== "yolo/coco" && m.pack.id.length < cur.pack.id.length)) {
              byNs.set(ns, m);
            }
          }
          matches = Array.from(byNs.values());
        }

        if (matches.length > 1 && !parsed.namespace) {
          hasFix = true;
          const opts = matches.map((m) => `\`${m.pack.namespace}:${parsed.name}\``).join(" or ");
          const msg = `\`${parsed.name}\` collides across packs — disambiguate with ${opts}.`;
          warnings.push(msg);
          clauses.push({ expr: displayExpr, coverage: "fix", packId: null, role: null, note: msg });
          continue;
        }

        if (matches.length >= 1) {
          const { pack, canon } = matches[0];
          const isInst = installedSet.has(pack.id);
          if (canon !== lower) notes.push(`Alias \`${parsed.name}\` -> \`${canon}\` (${pack.id})`);
          addPackTerm(pack.id, canon);
          clauses.push({
            expr: displayExpr,
            coverage: isInst ? "installed" : "registry",
            packId: pack.id,
            role: pack.role,
            note: isInst ? `Ready via ${pack.id}` : `Install ${pack.id} (${pack.download_mb} MB)`
          });
          const base = (tk.negated ? "-" : "") + (attrsOk && tk.foldedAttrs ? tk.foldedAttrs.join(" ") + " " : "") + parsed.name + parsed.quantifier;
          detFragments.push(base);
          continue;
        }

        const needsBoxes = Boolean(tk.inSpatial || tk.anchors.length || (parsed.quantifier && parsed.quantifier !== "+"));
        const reason = needsBoxes
          ? `\`${parsed.name}\` is outside COCO-80 and requires bounding boxes (spatial/anchor/count).`
          : `\`${parsed.name}\` is outside the built-in local ONNX packs.`;
        const recommendation = needsBoxes
          ? "Use a Grounding VLM via vLLM (Qwen2.5-VL / Molmo), Grounding DINO plugin, or custom ONNX."
          : "Use `clip/open` for coarse scenes, or hand off picgrep candidates to vLLM (Qwen2.5-VL / Gemma-3).";
        vlmReqs.set(displayExpr, { term: displayExpr, needsBoxes, reason, recommendation });
        clauses.push({ expr: displayExpr, coverage: "vlm", packId: null, role: "vlm", note: needsBoxes ? "Needs Grounding VLM / Custom ONNX" : "Needs vLLM / Open-Vocab" });
      }
    }

    const usedInstalled = [];
    const missingPacks = [];
    for (const [id, termsSet] of packTerms.entries()) {
      const p = DATA.packs.find((x) => x.id === id);
      const entry = { ...p, matchedTerms: Array.from(termsSet) };
      if (installedSet.has(id)) usedInstalled.push(entry);
      else missingPacks.push(entry);
    }
    const sortByCost = (a, b) => (COST_ORDER[a.cost] - COST_ORDER[b.cost]) || (a.est_ms - b.est_ms);
    usedInstalled.sort(sortByCost);
    missingPacks.sort(sortByCost);

    const installCmds = [];
    if (missingPacks.length === 1) {
      installCmds.push(`picgrep install ${missingPacks[0].id}`);
    } else if (missingPacks.length > 1) {
      const mSet = new Set(missingPacks.map((p) => p.id));
      let bestBundle = null;
      for (const b of DATA.bundles) {
        if ([...mSet].every((id) => b.packages.includes(id))) {
          if (!bestBundle || b.packages.length < bestBundle.packages.length) bestBundle = b;
        }
      }
      if (bestBundle) installCmds.push(bestBundle.install_cmd);
      installCmds.push(missingPacks.map((p) => `picgrep install ${p.id}`).join(" && "));
    }

    const allPacks = [...usedInstalled, ...missingPacks];
    const detPacks = allPacks.filter((p) => p.role === "detector");
    const maxDet = detPacks.length
      ? detPacks.reduce((a, b) => (COST_ORDER[a.cost] > COST_ORDER[b.cost] || (COST_ORDER[a.cost] === COST_ORDER[b.cost] && a.est_ms >= b.est_ms)) ? a : b)
      : null;
    const effStageKey = (p) => {
      const cropOnly = p.role === "enricher" && p.matchedTerms.length > 0 && p.matchedTerms.every((t) => t.includes("(on "));
      if (cropOnly && maxDet) return [COST_ORDER[maxDet.cost], maxDet.est_ms + p.est_ms, 1];
      return [COST_ORDER[p.cost], p.est_ms, 0];
    };
    const stages = allPacks.sort((a, b) => {
      const ea = effStageKey(a), eb = effStageKey(b);
      return (ea[0] - eb[0]) || (ea[1] - eb[1]) || (ea[2] - eb[2]);
    }).map((p, idx) => ({
      index: idx + 1,
      executor: p.id,
      status: installedSet.has(p.id) ? "installed" : "to-install",
      role: p.role,
      cost: p.cost,
      est_ms: p.est_ms,
      handles: p.matchedTerms
    }));
    const vlmList = Array.from(vlmReqs.values());
    if (vlmList.length > 0) {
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

    const totalClauses = clauses.length || 1;
    const coveredCount = clauses.filter((c) => c.coverage === "installed" || c.coverage === "registry").length;
    const coveragePct = Math.round((coveredCount * 100) / totalClauses);

    let readiness = "ready";
    if (hasFix) readiness = "fix";
    else if (vlmList.length > 0) readiness = "vlm";
    else if (missingPacks.length > 0) readiness = "install";

    const uniqueFrags = Array.from(new Set(detFragments));
    const prefilter = vlmList.length > 0 && uniqueFrags.length > 0 ? uniqueFrags.join(" ") : null;

    return {
      query: trimmed,
      readiness,
      coveragePct,
      usedInstalled,
      missingPacks,
      installCmds,
      vlmList,
      prefilter,
      stages,
      clauses,
      warnings,
      notes
    };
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
          <div class="uc-query">$ picgrep -r '${esc(uc.query)}' ./images</div>
          <p class="uc-why">${esc(uc.note)}</p>
          <div class="uc-foot">
            <div class="pack-chips">
              ${uc.packs.map((pid) => `<span class="pill ${pid.startsWith("vllm/") ? "pill-vlm" : "pill-muted"}">${esc(pid)}</span>`).join("")}
            </div>
            <div style="display:flex;gap:6px">
              <button class="btn btn-sm" data-copy="${esc(uc.install_cmd)}">Install</button>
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

  function renderRegistryStats() {
    const el = document.getElementById("registry-stats");
    if (!el) return;
    const totalPacks = DATA.packs.length;
    const verifiedPacks = DATA.packs.filter((p) => !p.is_ecosystem).length;
    const totalVocab = DATA.packs.reduce((acc, p) => {
      return acc + (p.classes ? p.classes.length : 0) + (p.tags ? p.tags.length : 0) + Object.keys(p.aliases || {}).length;
    }, 0);
    el.innerHTML = `
      <div class="stat-tile"><div class="stat-val">${totalPacks}</div><div class="stat-lbl">Registry Packs + vLLM</div></div>
      <div class="stat-tile"><div class="stat-val">${DATA.bundles.length}</div><div class="stat-lbl">One-Command Bundles</div></div>
      <div class="stat-tile"><div class="stat-val">${totalVocab}+</div><div class="stat-lbl">Queryable Classes, Tags &amp; Aliases</div></div>
      <div class="stat-tile"><div class="stat-val" style="color:var(--emerald)">${verifiedPacks}/${verifiedPacks} SHA-256</div><div class="stat-lbl">Zero-Code Verified Tier-1 Packs</div></div>
    `;
  }

  function packToYaml(p) {
    let lines = [
      `id: ${p.id}`,
      `version: ${p.version}`,
      `license: ${p.license}`,
      `commercial_use: ${p.commercial ? "true" : "false"}`,
      `description: ${p.summary}`,
      `role: ${p.role}`,
      `cost: ${p.cost}`,
      `runner: ${p.runner}`,
      `est_ms: ${p.est_ms}`
    ];
    if (p.preprocess) {
      lines.push("preprocess:");
      for (const [k, v] of Object.entries(p.preprocess)) lines.push(`  ${k}: ${v}`);
    }
    if (p.classes && p.classes.length) {
      lines.push(`classes: # ${p.classes.length} classes`);
      p.classes.slice(0, 12).forEach((c) => lines.push(`  - ${c}`));
      if (p.classes.length > 12) lines.push(`  # ... (${p.classes.length - 12} more)`);
    }
    if (p.tags && p.tags.length) {
      lines.push("tags:");
      p.tags.forEach((t) => lines.push(`  - ${t}`));
    }
    const aliases = Object.entries(p.aliases || {});
    if (aliases.length) {
      lines.push("aliases:");
      aliases.forEach(([k, v]) => lines.push(`  ${k}: ${v}`));
    }
    if (p.weights && p.weights.length) {
      lines.push("weights:");
      p.weights.forEach((w) => {
        lines.push(`  - name: ${w.name}`);
        if (w.url) lines.push(`    url: ${w.url}`);
        lines.push(`    sha256: ${w.sha256}`);
      });
    }
    if (p.assets && p.assets.length) {
      lines.push("assets:");
      p.assets.forEach((a) => {
        lines.push(`  - name: ${a.name}`);
        if (a.url) lines.push(`    url: ${a.url}`);
        lines.push(`    sha256: ${a.sha256}`);
      });
    }
    return lines.join("\n");
  }

  function renderPacks() {
    const el = document.getElementById("pack-grid");
    const countEl = document.getElementById("pack-count-label");
    const q = state.packQuery.trim().toLowerCase();
    let list = DATA.packs.filter((p) => {
      if (state.packRole !== "all" && p.role !== state.packRole) return false;
      if (state.packCommercialOnly && !p.commercial) return false;
      if (!q) return true;
      return [p.id, p.role, p.tier, p.license, p.summary, ...p.tags, ...p.classes, ...Object.keys(p.aliases || {}), ...Object.values(p.aliases || {})]
        .join(" ").toLowerCase().includes(q);
    });

    if (state.packSort === "fastest") list = [...list].sort((a, b) => a.est_ms - b.est_ms);
    else if (state.packSort === "smallest") list = [...list].sort((a, b) => a.download_mb - b.download_mb);
    else if (state.packSort === "vocab") {
      const vc = (p) => (p.classes ? p.classes.length : 0) + (p.tags ? p.tags.length : 0);
      list = [...list].sort((a, b) => vc(b) - vc(a));
    }

    if (countEl) countEl.textContent = `Showing ${list.length} of ${DATA.packs.length} packs`;

    if (!list.length) {
      el.innerHTML = `<div class="card" style="grid-column:1/-1;text-align:center;color:var(--text-muted)">
        No pack matched "${esc(state.packQuery)}" — <a href="submit.html">submit a community pack</a> or run with <strong>vLLM</strong>.
      </div>`;
      return;
    }

    el.innerHTML = list.map((p) => {
      const vocab = p.classes.length ? p.classes : p.tags;
      const matched = q ? vocab.filter((v) => v.includes(q)) : vocab;
      const preview = (matched.length ? matched : vocab).slice(0, 7);
      const extra = vocab.length - preview.length;
      const rolePill = p.role === "vlm" ? "pill-vlm" : p.cost === "very_low" ? "pill-ready" : "pill-info";
      const sizeStr = p.download_mb === 0 ? "0 MB" : `${p.download_mb} MB`;
      const installCmd = p.is_ecosystem ? "vllm serve Qwen/Qwen2.5-VL-7B-Instruct" : `picgrep install ${p.id}`;
      const verifiedBadge = p.is_ecosystem
        ? `<span class="pill pill-vlm">Tier-2 / vLLM</span>`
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
          </div>` : `<div class="vocab-preview"><button type="button" class="vocab-tag clickable" data-plan='text:"Error 500"'>text:"..."</button><button type="button" class="vocab-tag clickable" data-plan='text:/INV-\\d+/'>text:/regex/</button><span class="vocab-tag">6,623 chars</span></div>`}
          <div style="margin-top:auto;display:flex;gap:8px;padding-top:8px;border-top:1px solid rgba(35,45,66,0.7)">
            <button class="btn btn-sm" style="flex:1;justify-content:center" data-inspect="${esc(p.id)}">Inspect &amp; YAML</button>
            <button class="btn btn-sm btn-primary" data-copy="${esc(installCmd)}">Copy Install</button>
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

  function renderPlan() {
    const out = document.getElementById("planner-output");
    const report = adviseQueryClient(state.planQuery, state.installed);
    if (!report) {
      out.innerHTML = `<div class="plan-panel" style="color:var(--text-muted)">Type a query above to inspect required packs and vLLM handoff.</div>`;
      return;
    }

    const bannerMeta = {
      ready: { cls: "ready", title: "READY — 100% Local Packs (no vLLM needed)" },
      install: { cls: "install", title: "INSTALL REQUIRED — Covered by local ONNX packs after install" },
      vlm: { cls: "vlm", title: "HYBRID / vLLM ASSISTED — Local ONNX pre-filter + vLLM handoff" },
      fix: { cls: "fix", title: "QUERY FIX NEEDED — Resolve collision or spatial role warning" }
    }[report.readiness];

    const cliCmd = `picgrep plan "${report.query.replace(/"/g, '\\"')}"`;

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
      html += `<div style="font-size:0.76rem;color:var(--amber);font-weight:700;margin-bottom:6px">INSTALL (~${totalMb} MB, SHA-256 verified)</div>`;
      html += report.installCmds.map((cmd) => `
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
        ? `picgrep -r --jsonl --contact-sheet candidates.jpg "${report.prefilter}" ./images`
        : `# Add cheap filters (e.g. -blur, person, car) before sending to vLLM`;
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
$ ${esc(prefilterCmd)}

# 2. Verify remaining terms (${esc(vlmTerms)}) via vLLM
$ vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8000</div>
      </div>`;
    }

    out.innerHTML = html;
  }

  function openPackModal(packId) {
    const p = DATA.packs.find((x) => x.id === packId);
    if (!p) return;
    const modal = document.getElementById("pack-modal");
    const body = document.getElementById("pack-modal-body");
    const vocab = p.classes.length ? p.classes : p.tags;
    const aliases = Object.entries(p.aliases || {});
    const yamlText = packToYaml(p);
    const installCmd = p.is_ecosystem ? "vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8000" : `picgrep install ${p.id}`;

    body.innerHTML = `
      <div class="modal-head">
        <div>
          <h3 style="margin:0;font-family:var(--mono);font-size:1.2rem">${esc(p.id)} <span class="brand-ver">v${esc(p.version)}</span></h3>
          <div style="color:var(--text-muted);font-size:0.85rem;margin-top:4px">${esc(p.summary)}</div>
        </div>
        <button class="modal-close" id="modal-close-btn">&times;</button>
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px">
        <span class="pill pill-info">role: ${esc(p.role)}</span>
        <span class="pill pill-muted">cost: ${esc(p.cost)} (~${p.est_ms}ms)</span>
        <span class="pill pill-ready">${esc(p.license)}</span>
        <span class="pill pill-muted">${esc(p.runner)}</span>
      </div>
      <div class="modal-tabs">
        <button class="tab active" type="button" data-modal-tab="overview">Overview &amp; Vocab</button>
        <button class="tab" type="button" data-modal-tab="yaml">manifest.yaml</button>
        <button class="tab" type="button" data-modal-tab="install">Install &amp; Try</button>
      </div>
      <div data-modal-pane="overview">
        ${p.weights.length || p.assets.length ? `
          <h4 style="margin:0 0 6px;font-size:0.84rem">SHA-256 Verified Weights &amp; Assets</h4>
          <div class="code-box">${[...p.weights, ...p.assets].map((w) => `${w.name} (${w.size_mb} MB)\n  sha256: ${w.sha256}`).join("\n")}</div>` : ""}
        ${aliases.length ? `
          <h4 style="margin:12px 0 6px;font-size:0.84rem">Aliases (${aliases.length})</h4>
          <div class="vocab-preview">${aliases.map(([k, v]) => `<button type="button" class="vocab-tag clickable" data-plan="${esc(k)}">${esc(k)} &rarr; ${esc(v)}</button>`).join("")}</div>` : ""}
        ${vocab.length ? `
          <div style="display:flex;justify-content:space-between;align-items:center;margin:12px 0 6px;gap:8px">
            <h4 style="margin:0;font-size:0.84rem">Vocabulary (${vocab.length})</h4>
            <input id="modal-vocab-filter" class="input" style="min-width:160px;max-width:220px;padding:5px 9px;font-size:0.78rem" type="search" placeholder="Filter vocab..." />
          </div>
          <div id="modal-vocab-list" class="vocab-preview">${vocab.map((v) => `<button type="button" class="vocab-tag clickable" data-plan="${esc(v)}">${esc(v)}</button>`).join("")}</div>` : ""}
      </div>
      <div data-modal-pane="yaml" style="display:none">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
          <code style="font-size:0.78rem;color:var(--accent)">registry/packages/${esc(p.id)}/manifest.yaml</code>
          <button class="btn btn-sm" type="button" data-copy="${esc(yamlText)}">Copy YAML</button>
        </div>
        <pre class="code-box" style="margin:0;max-height:360px;overflow:auto">${esc(yamlText)}</pre>
      </div>
      <div data-modal-pane="install" style="display:none">
        <div class="install-bar" style="margin-bottom:12px">
          <span><span class="prompt">$</span>${esc(installCmd)}</span>
          <button class="btn btn-sm btn-primary" type="button" data-copy="${esc(installCmd)}">Copy</button>
        </div>
        <h4 style="margin:12px 0 6px;font-size:0.84rem">Try Example Queries in Planner</h4>
        <div style="display:flex;flex-wrap:wrap;gap:8px">
          ${p.examples.map((ex) => `<button class="preset-chip" type="button" data-plan="${esc(ex)}">${esc(ex)}</button>`).join("")}
        </div>
      </div>
    `;
    modal.classList.add("open");
    document.getElementById("modal-close-btn").onclick = () => modal.classList.remove("open");

    body.querySelectorAll("[data-modal-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        body.querySelectorAll("[data-modal-tab]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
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
  const BUILDER_PRESETS = {
    yolo: {
      id: "safety/ppe-v1", version: "1.0.0", role: "detector", runner: "onnx-yolo",
      cost: "medium", license: "Apache-2.0",
      desc: "Hard-hat, safety-vest, and forklift detector via zero-code ONNX Runtime.",
      vocab: "hard_hat, safety_vest, forklift",
      aliases: "helmet:hard_hat, vest:safety_vest",
      url: "https://huggingface.co/your-org/ppe-onnx/resolve/main/ppe_v1.onnx",
      sha: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
      color: "rgb", scale: "unit"
    },
    classifier: {
      id: "content/scene-v1", version: "1.0.0", role: "classifier", runner: "onnx-classifier",
      cost: "low", license: "MIT",
      desc: "Lightweight ONNX image classifier for studio, outdoor, and screenshot tags.",
      vocab: "studio_photo, outdoor_scene, ui_screenshot, whiteboard",
      aliases: "screenshot:ui_screenshot",
      url: "https://huggingface.co/your-org/scene-clf/resolve/main/scene_v1.onnx",
      sha: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
      color: "rgb", scale: "imagenet"
    },
    ocr: {
      id: "ocr/custom-ppocr", version: "1.0.0", role: "ocr", runner: "onnx-ocr",
      cost: "medium", license: "Apache-2.0",
      desc: "Custom language PP-OCRv4 recognizer + detector via zero-code ONNX Runtime.",
      vocab: "",
      aliases: "",
      url: "https://huggingface.co/your-org/custom-ocr/resolve/main/rec.onnx",
      sha: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
      color: "bgr", scale: "symmetric"
    },
    plugin: {
      id: "community/vllm-qwen25vl", version: "0.1.0", role: "open_vocab", runner: "plugin/http",
      cost: "high", license: "Apache-2.0",
      desc: "Tier-2 OpenAI-compatible vLLM bridge for Qwen2.5-VL semantic verification.",
      vocab: "wearing_helmet, cracked_screen, smiling",
      aliases: "",
      url: "http://127.0.0.1:8000/v1",
      sha: "",
      color: "rgb", scale: "unit"
    }
  };

  function updatePackBuilder() {
    const id = (document.getElementById("pb-id")?.value || "").trim().toLowerCase();
    const version = (document.getElementById("pb-version")?.value || "1.0.0").trim();
    const role = document.getElementById("pb-role")?.value || "detector";
    const runner = document.getElementById("pb-runner")?.value || "onnx-yolo";
    const cost = document.getElementById("pb-cost")?.value || "medium";
    const license = (document.getElementById("pb-license")?.value || "").trim();
    const desc = (document.getElementById("pb-desc")?.value || "").trim();
    const vocabRaw = (document.getElementById("pb-vocab")?.value || "").trim();
    const aliasesRaw = (document.getElementById("pb-aliases")?.value || "").trim();
    const weightUrl = (document.getElementById("pb-weight-url")?.value || "").trim();
    const sha = (document.getElementById("pb-sha")?.value || "").trim().toLowerCase();
    const color = document.getElementById("pb-color")?.value || "rgb";
    const scale = document.getElementById("pb-scale")?.value || "unit";

    const isTier2 = runner.startsWith("plugin/");
    const errors = [];
    if (!/^[a-z0-9][a-z0-9_-]*\/[a-z0-9][a-z0-9._-]*$/.test(id)) {
      errors.push("`id` must match `<namespace>/<name>` (lowercase, e.g. `safety/ppe-v1`).");
    }
    if (!version) errors.push("`version` is required.");
    if (!license) errors.push("`license` is required.");
    if (!isTier2) {
      if (!weightUrl.startsWith("https://")) errors.push("Tier-1 weight URL should be an `https://` pointer (Hugging Face / GitHub Releases).");
      if (!/^[0-9a-f]{64}$/.test(sha)) errors.push("Tier-1 `sha256` must be exactly 64 lowercase hex characters.");
    } else if (!weightUrl) {
      errors.push("Tier-2 plugin requires an HTTP endpoint or command.");
    }

    const commercialOk = !/(agpl|nc|non-commercial|research)/i.test(license);
    const items = vocabRaw ? vocabRaw.split(",").map((s) => s.trim()).filter(Boolean) : [];
    const aliasPairs = aliasesRaw
      ? aliasesRaw.split(",").map((p) => p.split(":").map((x) => x.trim())).filter((p) => p.length === 2 && p[0] && p[1])
      : [];
    const weightName = (weightUrl.split("/").pop() || "model.onnx").split("?")[0] || "model.onnx";

    const yaml = [
      `id: ${id || "namespace/model"}`,
      `version: ${version || "1.0.0"}`,
      `license: ${license || "Apache-2.0"}`,
      `commercial_use: ${commercialOk ? "true" : "false"}`,
      `description: ${desc || "Community model pack for picgrep."}`,
      `role: ${role}`,
      `cost: ${cost}`,
      `runner: ${runner}`,
      `default_conf: ${role === "ocr" ? "0.50" : "0.35"}`,
      `cache_conf_floor: 0.15`,
      `est_ms: ${cost === "very_low" ? "0.5" : cost === "low" ? "6.0" : cost === "medium" ? "14.0" : "80.0"}`
    ];

    if (role === "detector") yaml.push("input_size: [640, 640]");
    if (!isTier2) {
      yaml.push("preprocess:");
      yaml.push(`  color_order: ${color}`);
      yaml.push(`  scale: ${scale}`);
      if (role === "detector") {
        yaml.push("  pad_value: 114");
        yaml.push(`  letterbox_align: ${color === "bgr" && scale === "raw255" ? "top_left" : "center"}`);
        yaml.push(`  decode_grid: ${color === "bgr" && scale === "raw255" ? "true" : "false"}`);
      }
    }

    if (role === "detector") {
      if (items.length) { yaml.push("classes:"); items.forEach((c) => yaml.push(`  - ${c}`)); }
      else yaml.push("classes: []");
    } else if (items.length) {
      yaml.push("tags:");
      items.forEach((t) => yaml.push(`  - ${t}`));
    }

    if (aliasPairs.length) {
      yaml.push("aliases:");
      aliasPairs.forEach(([k, v]) => yaml.push(`  ${k}: ${v}`));
    } else {
      yaml.push("aliases: {}");
    }

    if (!isTier2) {
      yaml.push("weights:");
      yaml.push(`  - name: ${weightName}`);
      yaml.push(`    url: ${weightUrl}`);
      yaml.push(`    sha256: ${sha}`);
    } else {
      yaml.push("weights: []");
      yaml.push("plugin:");
      if (runner === "plugin/http") {
        yaml.push("  transport: http");
        yaml.push(`  endpoint: ${weightUrl}`);
      } else {
        yaml.push("  transport: stdio");
        yaml.push("  env_type: uv_venv");
        yaml.push(`  command: ["uv", "run", "python", "server.py"]`);
      }
    }

    const yamlText = yaml.join("\n") + "\n";
    const targetPath = `registry/packages/${id || "namespace/model"}/manifest.yaml`;

    const pathEl = document.getElementById("pb-target-path");
    const prevEl = document.getElementById("pb-yaml-preview");
    const pillEl = document.getElementById("pb-status-pill");
    const errEl = document.getElementById("pb-errors");
    const prBtn = document.getElementById("pb-github-pr");
    const copyBtn = document.getElementById("pb-copy-yaml");
    const dlBtn = document.getElementById("pb-download-yaml");

    if (pathEl) pathEl.textContent = targetPath;
    if (prevEl) prevEl.textContent = yamlText;
    if (copyBtn) copyBtn.dataset.copy = yamlText;
    if (dlBtn) {
      dlBtn.onclick = () => {
        const blob = new Blob([yamlText], { type: "text/yaml" });
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = "manifest.yaml";
        a.click();
        URL.revokeObjectURL(a.href);
      };
    }

    if (errors.length) {
      if (pillEl) { pillEl.className = "pill pill-fix"; pillEl.textContent = `${errors.length} ISSUE(S)`; }
      if (errEl) { errEl.style.display = "block"; errEl.innerHTML = errors.map((e) => `<div>! ${esc(e)}</div>`).join(""); }
    } else {
      if (pillEl) { pillEl.className = "pill pill-ready"; pillEl.textContent = "VALID · READY FOR PR"; }
      if (errEl) errEl.style.display = "none";
    }

    if (prBtn) {
      const ghUrl = `https://github.com/sunmodza/picgrep/new/main?filename=${encodeURIComponent(targetPath)}&value=${encodeURIComponent(yamlText)}&message=${encodeURIComponent("feat(registry): add " + (id || "community/pack") + " pack")}`;
      prBtn.href = ghUrl;
    }
  }

  function init() {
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
      const isWin = /Win/i.test(navigator.platform || navigator.userAgent || "");
      const defaultOs = isWin ? "windows" : "unix";
      const setOs = (os) => {
        document.querySelectorAll("[data-install-os]").forEach((b) => {
          b.classList.toggle("active", b.dataset.installOs === os);
        });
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
        document.querySelectorAll("[data-diagram-tab]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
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
          document.querySelectorAll("[data-pack-role]").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          state.packRole = btn.dataset.packRole;
          renderPacks();
        });
      });
      // Switch between `35 Packs` and `11 Bundles` cleanly on packs.html
      document.querySelectorAll("[data-hub-tab]").forEach((btn) => {
        btn.addEventListener("click", () => {
          document.querySelectorAll("[data-hub-tab]").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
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
    }
    if (document.getElementById("usecase-grid")) {
      renderUseCases();
      document.getElementById("usecase-search")?.addEventListener("input", (e) => {
        state.ucQuery = e.target.value;
        renderUseCases();
      });
      document.querySelectorAll("[data-uc-filter]").forEach((btn) => {
        btn.addEventListener("click", () => {
          document.querySelectorAll("[data-uc-filter]").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          state.ucFilter = btn.dataset.ucFilter;
          renderUseCases();
        });
      });
    }

    // 4. Community Pack Builder page (`submit.html`)
    if (document.getElementById("pack-builder-form")) {
      updatePackBuilder();
      document.getElementById("pack-builder-form").addEventListener("input", updatePackBuilder);
      document.getElementById("pack-builder-form").addEventListener("change", updatePackBuilder);
      document.querySelectorAll("[data-builder-preset]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const pr = BUILDER_PRESETS[btn.dataset.builderPreset];
          if (!pr) return;
          document.getElementById("pb-id").value = pr.id;
          document.getElementById("pb-version").value = pr.version;
          document.getElementById("pb-role").value = pr.role;
          document.getElementById("pb-runner").value = pr.runner;
          document.getElementById("pb-cost").value = pr.cost;
          document.getElementById("pb-license").value = pr.license;
          document.getElementById("pb-desc").value = pr.desc;
          document.getElementById("pb-vocab").value = pr.vocab;
          document.getElementById("pb-aliases").value = pr.aliases;
          document.getElementById("pb-weight-url").value = pr.url;
          document.getElementById("pb-sha").value = pr.sha;
          document.getElementById("pb-color").value = pr.color;
          document.getElementById("pb-scale").value = pr.scale;
          updatePackBuilder();
        });
      });
    }

    // 5. Benchmarks page (`benchmarks.html`) tab switcher
    document.querySelectorAll("[data-bench-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-bench-tab]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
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
          state.planQuery = q;
          localInput.value = q;
          renderPlan();
          document.getElementById("pack-modal")?.classList.remove("open");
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
        e.target.classList.remove("open");
      }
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
})();
