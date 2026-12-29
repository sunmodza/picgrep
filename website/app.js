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
    installed: new Set(["core/quality", "core/color"]),
    planQuery: '-blur dog text:/INV-\\d+/ near forklift'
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
              reason: `No deterministic enricher for attribute \`${attr}\` on \`${parsed.name}\`.`,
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
          : `\`${parsed.name}\` is outside deterministic starter packs.`;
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

  function renderPacks() {
    const el = document.getElementById("pack-grid");
    const q = state.packQuery.trim().toLowerCase();
    const list = DATA.packs.filter((p) => {
      if (state.packRole !== "all" && p.role !== state.packRole) return false;
      if (!q) return true;
      return [p.id, p.role, p.tier, p.license, p.summary, ...p.tags, ...p.classes, ...Object.keys(p.aliases || {})]
        .join(" ").toLowerCase().includes(q);
    });

    if (!list.length) {
      el.innerHTML = `<div class="card" style="grid-column:1/-1;text-align:center;color:var(--text-muted)">
        No pack matched "${esc(state.packQuery)}" — use <strong>vLLM</strong> or a custom Tier-1 ONNX manifest.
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
      return `
        <article class="card pack-card">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px">
            <div>
              <h3 style="margin:0;font-family:var(--mono)">${esc(p.id)}</h3>
              <div style="font-size:0.76rem;color:var(--text-dim);margin-top:2px">${esc(p.tier)} · ${esc(p.license)} · ${sizeStr}</div>
            </div>
            <span class="pill ${rolePill}">${esc(p.role)}</span>
          </div>
          <p style="margin:0;font-size:0.85rem;color:var(--text-muted)">${esc(p.summary)}</p>
          ${preview.length ? `<div class="vocab-preview">
            ${preview.map((v) => `<span class="vocab-tag">${esc(v)}</span>`).join("")}
            ${extra > 0 ? `<span class="vocab-tag">+${extra}</span>` : ""}
          </div>` : `<div class="vocab-preview"><span class="vocab-tag">text:"..."</span><span class="vocab-tag">text:/regex/</span><span class="vocab-tag">6,623 chars</span></div>`}
          <div style="margin-top:auto;display:flex;gap:8px;padding-top:8px;border-top:1px solid rgba(35,45,66,0.7)">
            <button class="btn btn-sm" style="flex:1;justify-content:center" data-inspect="${esc(p.id)}">Inspect</button>
            <button class="btn btn-sm btn-primary" data-copy="${esc(installCmd)}">Copy</button>
          </div>
        </article>`;
    }).join("");
  }

  function renderInstalledToggles() {
    const wrap = document.getElementById("installed-toggles");
    const toggleable = DATA.packs.filter((p) => !p.is_ecosystem);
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
      ready: { cls: "ready", title: "READY — 100% Deterministic with installed packs" },
      install: { cls: "install", title: "INSTALL REQUIRED — 100% Deterministic after installing packs" },
      vlm: { cls: "vlm", title: "HYBRID / vLLM ASSISTED — Deterministic pre-filter + vLLM handoff" },
      fix: { cls: "fix", title: "QUERY FIX NEEDED — Resolve collision or spatial role warning" }
    }[report.readiness];

    const cliCmd = `picgrep plan "${report.query.replace(/"/g, '\\"')}"`;

    let html = `
      <div class="plan-banner ${bannerMeta.cls}">
        <div>
          <div style="font-weight:700;font-size:0.95rem">${bannerMeta.title}</div>
          <div style="font-size:0.82rem;color:var(--text-muted);margin-top:2px">
            Deterministic coverage: <strong style="color:var(--text)">${report.coveragePct}%</strong> ·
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

    html += `<div class="plan-grid">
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
          <span class="pill pill-vlm">10x–50x Fewer VLM Tokens</span>
        </div>
        ${report.vlmList.map((v) => `
          <div style="margin-bottom:8px;padding:8px 10px;border-radius:8px;background:rgba(8,11,17,0.55);border:1px solid rgba(167,139,250,0.3);font-size:0.82rem">
            <code style="color:#fff;font-weight:700">${esc(v.term)}</code>
            <span class="pill pill-vlm" style="margin-left:6px">${v.needsBoxes ? "Grounding VLM / Custom ONNX" : "Semantic VLM"}</span>
            <div style="color:var(--text-muted);margin-top:3px">${esc(v.recommendation)}</div>
          </div>`).join("")}
        <div class="code-box"># 1. Fast deterministic pre-filter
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
        <span class="pill pill-muted">cost: ${esc(p.cost)}</span>
        <span class="pill pill-ready">${esc(p.license)}</span>
        <span class="pill pill-muted">${esc(p.runner)}</span>
      </div>
      ${p.weights.length || p.assets.length ? `
        <h4 style="margin:12px 0 6px;font-size:0.84rem">SHA-256 Verified Weights &amp; Assets</h4>
        <div class="code-box">${[...p.weights, ...p.assets].map((w) => `${w.name} (${w.size_mb} MB)\n  sha256: ${w.sha256}`).join("\n")}</div>` : ""}
      ${p.preprocess ? `
        <h4 style="margin:12px 0 6px;font-size:0.84rem">Preprocess Config</h4>
        <div class="code-box">${esc(JSON.stringify(p.preprocess, null, 2))}</div>` : ""}
      ${aliases.length ? `
        <h4 style="margin:12px 0 6px;font-size:0.84rem">Aliases (${aliases.length})</h4>
        <div class="vocab-preview">${aliases.map(([k, v]) => `<span class="vocab-tag">${esc(k)} &rarr; ${esc(v)}</span>`).join("")}</div>` : ""}
      ${vocab.length ? `
        <h4 style="margin:12px 0 6px;font-size:0.84rem">Vocabulary (${vocab.length})</h4>
        <div class="vocab-preview">${vocab.map((v) => `<span class="vocab-tag">${esc(v)}</span>`).join("")}</div>` : ""}
      <h4 style="margin:12px 0 6px;font-size:0.84rem">Try in Planner</h4>
      <div style="display:flex;flex-wrap:wrap;gap:8px">
        ${p.examples.map((ex) => `<button class="preset-chip" data-plan="${esc(ex)}">${esc(ex)}</button>`).join("")}
      </div>
    `;
    modal.classList.add("open");
    document.getElementById("modal-close-btn").onclick = () => modal.classList.remove("open");
  }

  function init() {
    renderUseCases();
    renderBundles();
    renderPacks();
    renderInstalledToggles();
    renderPlan();

    const installCmdsByOs = {
      unix: "curl -fsSL https://sunmodza.github.io/picgrep/install.sh | sh",
      windows: "irm https://sunmodza.github.io/picgrep/install.ps1 | iex",
      cargo: "cargo install --git https://github.com/sunmodza/picgrep picgrep-cli",
      packs: "picgrep install @bundle/starter && picgrep doctor"
    };
    const heroCmdEl = document.getElementById("hero-install-cmd");
    const heroCopyEl = document.getElementById("hero-install-copy");
    document.querySelectorAll("[data-install-os]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-install-os]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const cmd = installCmdsByOs[btn.dataset.installOs] || installCmdsByOs.unix;
        if (heroCmdEl) heroCmdEl.textContent = cmd;
        if (heroCopyEl) heroCopyEl.dataset.copy = cmd;
      });
    });

    document.getElementById("usecase-search").addEventListener("input", (e) => { state.ucQuery = e.target.value; renderUseCases(); });
    document.querySelectorAll("[data-uc-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-uc-filter]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.ucFilter = btn.dataset.ucFilter;
        renderUseCases();
      });
    });

    document.getElementById("pack-search").addEventListener("input", (e) => { state.packQuery = e.target.value; renderPacks(); });
    document.querySelectorAll("[data-pack-role]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-pack-role]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.packRole = btn.dataset.packRole;
        renderPacks();
      });
    });

    const planInput = document.getElementById("planner-input");
    planInput.value = state.planQuery;
    planInput.addEventListener("input", (e) => { state.planQuery = e.target.value; renderPlan(); });

    document.addEventListener("click", (e) => {
      const copyBtn = e.target.closest("[data-copy]");
      if (copyBtn) { copyText(copyBtn.dataset.copy, copyBtn); return; }

      const planBtn = e.target.closest("[data-plan]");
      if (planBtn) {
        state.planQuery = planBtn.dataset.plan;
        planInput.value = state.planQuery;
        renderPlan();
        document.getElementById("pack-modal").classList.remove("open");
        document.getElementById("planner").scrollIntoView({ behavior: "smooth" });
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
