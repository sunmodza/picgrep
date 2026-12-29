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
    planQuery: "-blur red mug~0.8 left-of laptop @center"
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

  // ---------- Pack vocab helpers ----------
  function resolveTermInPack(pack, lower) {
    if (pack.aliases && pack.aliases[lower]) return pack.aliases[lower];
    if (pack.classes && pack.classes.includes(lower)) return lower;
    if (pack.tags && pack.tags.includes(lower)) return lower;
    return null;
  }

  function isDeterministicPack(pack) {
    return !pack.is_ecosystem && pack.role !== "open_vocab" && pack.role !== "vlm";
  }

  // ---------- Client-side mirror of Rust `picgrep plan` (`advisor.rs`) ----------
  function tokenizeQuery(input) {
    const tokens = [];
    let i = 0;
    while (i < input.length) {
      const ch = input[i];
      if (/\s/.test(ch)) { i++; continue; }
      if ("()|,".includes(ch)) {
        tokens.push({ type: "punct", value: ch });
        i++;
        continue;
      }
      if (ch === "+" && (i + 1 >= input.length || /\s/.test(input[i + 1]))) {
        tokens.push({ type: "punct", value: "+" });
        i++;
        continue;
      }
      // OCR predicate: text:"..." or text:/.../
      if (input.slice(i, i + 5).toLowerCase() === "text:") {
        let j = i + 5;
        if (input[j] === '"' || input[j] === "/") {
          const delim = input[j];
          j++;
          while (j < input.length && input[j] !== delim) {
            if (input[j] === "\\") j++;
            j++;
          }
          if (j < input.length) j++;
          // optional quantifier/conf suffix
          while (j < input.length && !/[\s()|,]/.test(input[j])) j++;
          tokens.push({ type: "ocr", value: input.slice(i, j) });
          i = j;
          continue;
        }
      }
      // Anchor @top-right
      if (ch === "@") {
        let j = i + 1;
        while (j < input.length && /[a-zA-Z0-9_-]/.test(input[j])) j++;
        tokens.push({ type: "anchor", value: input.slice(i, j) });
        i = j;
        continue;
      }
      // Negation prefix
      if (ch === "-") {
        if (input[i + 1] === "(") {
          tokens.push({ type: "neg", value: "-" });
          i++;
          continue;
        }
        let j = i + 1;
        while (j < input.length && !/[\s()|,]/.test(input[j])) j++;
        const word = input.slice(i + 1, j);
        if (word.length > 0) {
          tokens.push({ type: "term", value: word, negated: true });
          i = j;
          continue;
        }
      }
      // Generic term / spatial keyword
      let j = i;
      while (j < input.length && !/[\s()|,]/.test(input[j])) j++;
      const raw = input.slice(i, j);
      if (SPATIAL_OPS.has(raw.toLowerCase())) {
        tokens.push({ type: "spatial", value: raw.toLowerCase() });
      } else {
        tokens.push({ type: "term", value: raw, negated: false });
      }
      i = j;
    }
    return tokens;
  }

  function parseTermToken(raw) {
    let s = raw;
    let conf = null;
    const tilde = s.indexOf("~");
    if (tilde !== -1) {
      conf = parseFloat(s.slice(tilde + 1));
      s = s.slice(0, tilde);
    }
    let quantifier = "";
    const qMatch = s.match(/(\{\d+(?:,\d*)?\}|[?*+])$/);
    if (qMatch) {
      quantifier = qMatch[1];
      s = s.slice(0, -quantifier.length);
    }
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
      if (isNs && parts.length === 2) {
        namespace = prefix.toLowerCase();
      } else {
        inlineAttrs = parts.slice(0, -1);
      }
    }
    return { raw, name, namespace, inlineAttrs, quantifier, conf, anchors: [] };
  }

  function adviseQueryClient(query, installedSet) {
    const trimmed = query.trim();
    if (!trimmed) return null;

    const rawTokens = tokenizeQuery(trimmed);
    // Attach @anchors to preceding term/ocr token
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

    // Mark tokens participating in spatial relations
    for (let i = 0; i < tokens.length; i++) {
      if (tokens[i].type === "spatial") {
        if (tokens[i - 1]) tokens[i - 1].inSpatial = true;
        if (tokens[i + 1]) tokens[i + 1].inSpatial = true;
      }
    }

    // Fold whitespace enricher adjectives (`red mug` -> attr `red` on `mug`)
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

    for (let idx = 0; idx < folded.length; idx++) {
      const tk = folded[idx];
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
          note: isInst
            ? `รองรับแล้วด้วย ${ocrPack.id}`
            : `ติดตั้ง ${ocrPack.id} เพื่อจับข้อความ/Regex แบบ Deterministic`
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

        // Check attributes first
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
              note: isInst
                ? `ตรวจสีเฉพาะกรอบวัตถุด้วย ${enr.id}`
                : `ติดตั้ง ${enr.id} สำหรับ enrich สีกรอบวัตถุ`
            });
          } else {
            attrsOk = false;
            const key = `${attr}:${parsed.name}`;
            vlmReqs.set(key, {
              term: key,
              needsBoxes: false,
              reason: `คุณลักษณะเฉพาะทาง \`${attr}\` บน \`${parsed.name}\` ไม่มี Enricher Pack สำเร็จรูป`,
              recommendation: `ใช้ picgrep คัดภาพที่มี \`${parsed.name}\` ออกมาก่อน แล้วส่งเข้า vLLM (เช่น Qwen2.5-VL / Gemma-3) ตรวจว่ามีคุณลักษณะ \`${attr}\` หรือไม่`
            });
            clauses.push({
              expr: key,
              coverage: "vlm",
              packId: null,
              role: "vlm",
              note: `ต้องใช้ vLLM ตรวจคุณลักษณะ \`${attr}\` บน \`${parsed.name}\``
            });
          }
        }

        // Match deterministic packs
        let matches = [];
        for (const p of DATA.packs) {
          if (!isDeterministicPack(p)) continue;
          if (parsed.namespace && p.namespace.toLowerCase() !== parsed.namespace && p.id.toLowerCase() !== parsed.namespace) {
            continue;
          }
          const canon = resolveTermInPack(p, lower);
          if (canon) matches.push({ pack: p, canon });
        }

        if (tk.inSpatial) {
          const detOnly = matches.filter((m) => m.pack.role === "detector");
          if (detOnly.length > 0) {
            matches = detOnly;
          } else if (matches.length > 0) {
            hasFix = true;
            const m = matches[0].pack;
            const msg = `\`${parsed.name}\` เป็นแท็กทั้งภาพจาก \`${m.id}\` (${m.role}) ไม่มีกรอบพิกัด จึงใช้ในความสัมพันธ์เชิงพื้นที่ไม่ได้`;
            warnings.push(msg);
            clauses.push({ expr: displayExpr, coverage: "fix", packId: m.id, role: m.role, note: msg });
            continue;
          }
        }

        if (matches.length > 1 && !parsed.namespace) {
          hasFix = true;
          const opts = matches.map((m) => `\`${m.pack.namespace}:${parsed.name}\` (${m.pack.id})`).join(" หรือ ");
          const msg = `คำว่า \`${parsed.name}\` ชนกันหลาย Pack — ระบุ namespace เช่น ${opts}`;
          warnings.push(msg);
          clauses.push({ expr: displayExpr, coverage: "fix", packId: null, role: null, note: msg });
          continue;
        }

        if (matches.length >= 1) {
          const { pack, canon } = matches[0];
          const isInst = installedSet.has(pack.id);
          if (canon !== lower) {
            notes.push(`Alias \`${parsed.name}\` แปลงเป็น \`${canon}\` ใน \`${pack.id}\``);
          }
          addPackTerm(pack.id, canon);
          clauses.push({
            expr: displayExpr,
            coverage: isInst ? "installed" : "registry",
            packId: pack.id,
            role: pack.role,
            note: isInst
              ? `พร้อมทำงานทันทีด้วย ${pack.id} (${pack.role})`
              : `รองรับ 100% — ติดตั้ง ${pack.id} (${pack.download_mb} MB)`
          });
          const base = (tk.negated ? "-" : "") + (attrsOk && tk.foldedAttrs ? tk.foldedAttrs.join(" ") + " " : "") + parsed.name + parsed.quantifier;
          detFragments.push(base);
          continue;
        }

        // Uncovered -> VLM / vLLM required!
        const needsBoxes = Boolean(tk.inSpatial || tk.anchors.length || (parsed.quantifier && parsed.quantifier !== "+"));
        const reason = needsBoxes
          ? `\`${parsed.name}\` ไม่อยู่ใน 80 คลาส COCO และต้องการพิกัด Bounding Box (สำหรับ spatial / @anchor / นับจำนวน)`
          : `\`${parsed.name}\` ไม่อยู่ในคำศัพท์ของ Starter Pack แบบ Deterministic (Quality / Color / COCO / OCR)`;
        const recommendation = needsBoxes
          ? `ใช้ Grounding VLM ผ่าน vLLM (เช่น Qwen2.5-VL / Molmo), Tier-2 Grounding DINO plugin, หรือเทรน Custom ONNX Detector เสียบเพิ่ม`
          : `ถ้าเป็นแนวภาพกว้าง ๆ ใช้ \`clip/open\` ได้ แต่ถ้าเป็นกิริยา/สภาพเฉพาะทาง ให้ส่งภาพที่ผ่าน pre-filter ของ picgrep เข้า vLLM (Qwen2.5-VL / Gemma-3)`;
        vlmReqs.set(displayExpr, { term: displayExpr, needsBoxes, reason, recommendation });
        clauses.push({
          expr: displayExpr,
          coverage: "vlm",
          packId: null,
          role: "vlm",
          note: reason
        });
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

    // Recommend install commands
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

    // Funnel stages (crop-only enrichers run right after their detector)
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
        executor: "vLLM / VLM Vision Stage",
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

  // ---------- Render: Use-Case Finder ----------
  function renderUseCases() {
    const grid = document.getElementById("usecase-grid");
    const q = state.ucQuery.trim().toLowerCase();
    const list = DATA.useCases.filter((uc) => {
      if (state.ucFilter !== "all" && uc.category !== state.ucFilter) return false;
      if (!q) return true;
      const hay = [
        uc.title, uc.title_th, uc.query, uc.why_vlm, uc.support_label,
        ...uc.keywords, ...uc.packs
      ].join(" ").toLowerCase();
      return hay.includes(q);
    });

    if (list.length === 0) {
      grid.innerHTML = `<div class="card" style="grid-column:1/-1;text-align:center;color:var(--text-muted)">
        ไม่พบสูตรสำเร็จที่ตรงกับ "${esc(state.ucQuery)}" — ลองพิมพ์คำสั่งลงใน <strong>Interactive Query Planner</strong> ด้านล่างเพื่อเช็กว่าใช้ Pack ไหนหรือต้องใช้ vLLM ได้ทันที!
      </div>`;
      return;
    }

    grid.innerHTML = list.map((uc) => {
      const pillCls = uc.support === "full" ? "pill-ready" : uc.support === "hybrid" ? "pill-vlm" : "pill-info";
      return `
        <article class="card uc-card">
          <div class="uc-top">
            <div>
              <h3 class="uc-title">${esc(uc.title_th)}</h3>
              <div class="uc-sub">${esc(uc.title)}</div>
            </div>
            <span class="pill ${pillCls}">${esc(uc.support_label)}</span>
          </div>
          <div class="uc-query">$ picgrep -r '${esc(uc.query)}' ./images</div>
          <p class="uc-why">${esc(uc.why_vlm)}</p>
          <div class="uc-foot">
            <div class="pack-chips">
              ${uc.packs.map((pid) => `<span class="pill ${pid.startsWith("vllm/") ? "pill-vlm" : "pill-muted"}">${esc(pid)}</span>`).join("")}
            </div>
            <div style="display:flex;gap:6px">
              <button class="btn btn-sm" data-copy="${esc(uc.install_cmd)}">Copy Install</button>
              <button class="btn btn-sm btn-primary" data-plan="${esc(uc.query)}">Open in Planner &rarr;</button>
            </div>
          </div>
        </article>`;
    }).join("");
  }

  // ---------- Render: Bundles & Pack Catalog ----------
  function renderBundles() {
    const el = document.getElementById("bundle-grid");
    el.innerHTML = DATA.bundles.map((b) => `
      <div class="card" style="display:flex;flex-direction:column;gap:10px">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <span class="pill pill-info">@bundle/${esc(b.name)}</span>
          <span class="pill pill-muted">${b.packages.length} packs</span>
        </div>
        <p style="margin:0;font-size:0.9rem;color:var(--text)">${esc(b.description_th)}</p>
        <div class="pack-chips">
          ${b.packages.map((p) => `<span class="vocab-tag">${esc(p)}</span>`).join("")}
        </div>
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
      const hay = [
        p.id, p.role, p.tier, p.license, p.summary, p.summary_th,
        ...p.tags, ...p.classes, ...Object.keys(p.aliases || {}), ...Object.values(p.aliases || {})
      ].join(" ").toLowerCase();
      return hay.includes(q);
    });

    if (list.length === 0) {
      el.innerHTML = `<div class="card" style="grid-column:1/-1;text-align:center;color:var(--text-muted)">
        ไม่พบคำศัพท์หรือ Pack ที่ตรงกับ "${esc(state.packQuery)}" — แปลว่าคำนี้อาจอยู่นอก Starter Pack และควรใช้ <strong>vLLM</strong> หรือ <strong>Custom ONNX</strong> (ลองทดสอบใน Query Planner ด้านบน)
      </div>`;
      return;
    }

    el.innerHTML = list.map((p) => {
      const vocab = p.classes.length ? p.classes : p.tags;
      const matchedVocab = q ? vocab.filter((v) => v.includes(q)) : vocab;
      const preview = (matchedVocab.length ? matchedVocab : vocab).slice(0, 8);
      const extra = vocab.length - preview.length;
      const rolePill = p.role === "vlm" ? "pill-vlm" : p.cost === "very_low" ? "pill-ready" : "pill-info";
      const sizeStr = p.download_mb === 0 ? "0 MB" : `${p.download_mb} MB`;
      const installCmd = p.is_ecosystem ? "vllm serve Qwen/Qwen2.5-VL-7B-Instruct" : `picgrep install ${p.id}`;
      return `
        <article class="card pack-card">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px">
            <div>
              <h3 style="margin:0;font-family:var(--mono)">${esc(p.id)}</h3>
              <div style="font-size:0.78rem;color:var(--text-dim);margin-top:2px">${esc(p.tier)} · ${esc(p.license)}</div>
            </div>
            <span class="pill ${rolePill}">${esc(p.role)}</span>
          </div>
          <p style="margin:0;font-size:0.87rem;color:var(--text-muted)">${esc(p.summary_th)}</p>
          <div style="display:flex;gap:6px;flex-wrap:wrap;font-family:var(--mono);font-size:0.74rem;color:var(--text-dim)">
            <span>cost: <strong style="color:var(--text)">${esc(p.cost)}</strong></span>
            <span>·</span>
            <span>~${p.est_ms}ms</span>
            <span>·</span>
            <span>${sizeStr}</span>
          </div>
          ${preview.length ? `<div class="vocab-preview">
            ${preview.map((v) => `<span class="vocab-tag">${esc(v)}</span>`).join("")}
            ${extra > 0 ? `<span class="vocab-tag">+${extra} more</span>` : ""}
          </div>` : `<div class="vocab-preview"><span class="vocab-tag">text:"..."</span><span class="vocab-tag">text:/regex/</span><span class="vocab-tag">6,623 chars</span></div>`}
          <div style="margin-top:auto;display:flex;gap:8px;padding-top:8px;border-top:1px solid rgba(35,45,66,0.7)">
            <button class="btn btn-sm" style="flex:1;justify-content:center" data-inspect="${esc(p.id)}">Inspect Vocab &amp; Manifest</button>
            <button class="btn btn-sm btn-primary" data-copy="${esc(installCmd)}">Copy</button>
          </div>
        </article>`;
    }).join("");
  }

  // ---------- Render: Live `picgrep plan` Studio ----------
  function renderInstalledToggles() {
    const wrap = document.getElementById("installed-toggles");
    const toggleable = DATA.packs.filter((p) => !p.is_ecosystem);
    wrap.innerHTML = `<span style="color:var(--text-muted);font-weight:600">จำลอง Pack ที่ติดตั้งอยู่ในเครื่องแล้ว:</span>` +
      toggleable.map((p) => `
        <label class="toggle-label">
          <input type="checkbox" data-toggle-pack="${esc(p.id)}" ${state.installed.has(p.id) ? "checked" : ""} />
          <span>${esc(p.id)}</span>
        </label>`).join("") +
      `<button class="btn btn-sm" id="btn-install-none" type="button">เครื่องเปล่า</button>
       <button class="btn btn-sm" id="btn-install-starter" type="button">ลง @bundle/starter ครบ</button>`;
  }

  function renderPlan() {
    const out = document.getElementById("planner-output");
    const report = adviseQueryClient(state.planQuery, state.installed);
    if (!report) {
      out.innerHTML = `<div class="plan-panel" style="color:var(--text-muted)">พิมพ์คิวรี picgrep ด้านบนเพื่อวิเคราะห์ Pack ที่ต้องใช้และจุดที่ต้องใช้ vLLM</div>`;
      return;
    }

    const bannerMeta = {
      ready: { cls: "ready", pill: "pill-ready", title: "READY — รันได้ทันทีแบบ 100% Deterministic ด้วย Pack ที่ติดตั้งไว้แล้ว" },
      install: { cls: "install", pill: "pill-install", title: "INSTALL REQUIRED — รองรับ 100% แบบ Deterministic หลังลง Pack ที่ขาด" },
      vlm: { cls: "vlm", pill: "pill-vlm", title: "HYBRID / vLLM ASSISTED — ใช้ picgrep คัดกรองก่อน แล้วส่งต่อเฉพาะส่วนที่เหลือเข้า vLLM" },
      fix: { cls: "fix", pill: "pill-fix", title: "QUERY FIX NEEDED — พบชื่อคลาสชนกันหรือการใช้ role ผิดประเภท" }
    }[report.readiness];

    const cliCmd = `picgrep plan "${report.query.replace(/"/g, '\\"')}"`;

    let html = `
      <div class="plan-banner ${bannerMeta.cls}">
        <div>
          <div style="font-weight:700;font-size:0.98rem">${bannerMeta.title}</div>
          <div style="font-size:0.83rem;color:var(--text-muted);margin-top:2px">
            Deterministic coverage: <strong style="color:var(--text)">${report.coveragePct}%</strong> ·
            รันคำสั่งเดียวกันใน CLI: <code style="color:var(--text)">${esc(cliCmd)}</code>
          </div>
        </div>
        <button class="btn btn-sm" data-copy="${esc(cliCmd)}">Copy CLI Command</button>
      </div>`;

    if (report.warnings.length) {
      html += `<div class="plan-panel" style="margin-bottom:16px;border-color:rgba(251,113,133,0.45)">
        <h4 style="color:var(--rose)">Warnings / สิ่งที่ต้องแก้ก่อนรัน</h4>
        ${report.warnings.map((w) => `<div style="font-size:0.86rem;margin-bottom:4px">! ${esc(w)}</div>`).join("")}
      </div>`;
    }

    html += `<div class="plan-grid">`;

    // Left panel: Execution Funnel
    html += `<div class="plan-panel">
      <h4>Execution Funnel <span class="pill pill-muted">ถูก &rarr; แพง (Short-Circuit)</span></h4>
      ${report.stages.map((s, i) => `
        ${i > 0 ? `<div class="funnel-arrow">&darr; ผ่านด่านก่อนหน้าค่อยรัน</div>` : ""}
        <div class="funnel-stage ${s.status === "vlm-handoff" ? "vlm-stage" : ""}">
          <div>
            <div style="font-family:var(--mono);font-weight:700;font-size:0.86rem">
              Stage ${s.index}: ${esc(s.executor)}
            </div>
            <div style="font-size:0.78rem;color:var(--text-muted);margin-top:2px">
              ตรวจ: <code>${esc(s.handles.join(", "))}</code>
            </div>
          </div>
          <div style="text-align:right">
            <span class="pill ${s.status === "installed" ? "pill-ready" : s.status === "to-install" ? "pill-install" : "pill-vlm"}">${esc(s.status)}</span>
            <div style="font-family:var(--mono);font-size:0.73rem;color:var(--text-dim);margin-top:4px">
              ${s.est_ms !== null ? `~${s.est_ms}ms/img` : "vLLM API"}
            </div>
          </div>
        </div>
      `).join("")}
    </div>`;

    // Right panel: Packs Used + Install Commands + Clauses
    html += `<div class="plan-panel">
      <h4>Packs ที่ต้องใช้ &amp; คำสั่งติดตั้ง</h4>`;
    if (report.usedInstalled.length) {
      html += `<div style="margin-bottom:10px">
        <div style="font-size:0.78rem;color:var(--emerald);font-weight:700;margin-bottom:4px">INSTALLED (พร้อมใช้แล้ว)</div>
        <div class="pack-chips">${report.usedInstalled.map((p) => `<span class="pill pill-ready">${esc(p.id)}</span>`).join("")}</div>
      </div>`;
    }
    if (report.missingPacks.length) {
      const totalMb = report.missingPacks.reduce((s, p) => s + p.download_mb, 0).toFixed(1);
      html += `<div style="margin-bottom:12px">
        <div style="font-size:0.78rem;color:var(--amber);font-weight:700;margin-bottom:4px">ต้องดาวน์โหลดเพิ่ม (~${totalMb} MB, SHA-256 Verified)</div>
        <div class="pack-chips" style="margin-bottom:8px">${report.missingPacks.map((p) => `<span class="pill pill-install">${esc(p.id)} (${p.download_mb} MB)</span>`).join("")}</div>
        ${report.installCmds.map((cmd) => `
          <div class="install-bar" style="margin-bottom:6px">
            <span><span class="prompt">$</span>${esc(cmd)}</span>
            <button class="btn btn-sm" data-copy="${esc(cmd)}">Copy</button>
          </div>`).join("")}
      </div>`;
    }
    if (!report.missingPacks.length && !report.vlmList.length && !report.warnings.length) {
      html += `<div style="font-size:0.86rem;color:var(--emerald);margin-bottom:10px">
        ไม่ต้องลงอะไรเพิ่มและไม่ต้องใช้ vLLM — รันคิวรีนี้ในเครื่องได้ทันที!
      </div>`;
    }

    html += `<div style="margin-top:10px;border-top:1px solid var(--border);padding-top:10px">
      <div style="font-size:0.78rem;color:var(--text-muted);font-weight:700;margin-bottom:6px">PER-CLAUSE ANALYSIS</div>
      ${report.clauses.map((c) => `
        <div style="display:flex;justify-content:space-between;gap:8px;font-size:0.81rem;padding:4px 0;border-bottom:1px dashed rgba(35,45,66,0.5)">
          <code>${esc(c.expr)}</code>
          <span style="color:var(--text-muted);text-align:right">${esc(c.note)}</span>
        </div>`).join("")}
    </div>`;
    if (report.notes.length) {
      html += `<div style="margin-top:8px;font-size:0.79rem;color:var(--accent)">
        ${report.notes.map((n) => `<div>• ${esc(n)}</div>`).join("")}
      </div>`;
    }
    html += `</div></div>`;

    // VLM / vLLM Handoff Section
    if (report.vlmList.length > 0) {
      const vlmTerms = report.vlmList.map((v) => v.term).join(", ");
      const prefilterCmd = report.prefilter
        ? `picgrep -r --jsonl --contact-sheet candidates.jpg "${report.prefilter}" ./images`
        : `# ไม่มีเงื่อนไข deterministic ให้ pre-filter — ลองเติม -blur หรือคลาส COCO เช่น person/car นำหน้า`;
      html += `<div class="vlm-box">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px">
          <strong style="color:var(--violet);font-size:0.98rem">จุดที่ต้องใช้ VLM / vLLM (${report.vlmList.length} เงื่อนไข)</strong>
          <span class="pill pill-vlm">Hybrid Funnel Saves 70–95% VLM Tokens</span>
        </div>
        ${report.vlmList.map((v) => `
          <div style="margin-bottom:10px;padding:10px 12px;border-radius:9px;background:rgba(8,11,17,0.55);border:1px solid rgba(167,139,250,0.3)">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:4px">
              <code style="color:#fff;font-weight:700">${esc(v.term)}</code>
              <span class="pill pill-vlm">${v.needsBoxes ? "Needs Grounding VLM / Custom Detector" : "Semantic VLM Check"}</span>
            </div>
            <div style="font-size:0.84rem;color:var(--text-muted)"><strong>ทำไม:</strong> ${esc(v.reason)}</div>
            <div style="font-size:0.84rem;color:var(--text);margin-top:2px"><strong>วิธีทำ:</strong> ${esc(v.recommendation)}</div>
          </div>`).join("")}
        <div style="font-size:0.84rem;font-weight:700;margin:10px 0 6px;color:var(--text)">
          แนะนำ Workflow แบบ 2 ขั้นตอน (picgrep Pre-Filter &rarr; vLLM):
        </div>
        <div class="code-box"># 1. คัดภาพเบื้องต้นด้วย picgrep (เร็ว, Deterministic, มี SQLite Cache)
$ ${esc(prefilterCmd)}

# 2. ส่งเฉพาะ Contact Sheet / JSONL ที่รอดด่านแรกเข้า vLLM (OpenAI-compatible)
$ vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8000
# Prompt -> "Inspect candidates.jpg and list filenames satisfying: ${esc(vlmTerms)}"</div>
      </div>`;
    }

    out.innerHTML = html;
  }

  // ---------- Pack Inspector Modal ----------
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
          <h3 style="margin:0;font-family:var(--mono);font-size:1.25rem">${esc(p.id)} <span class="brand-ver">v${esc(p.version)}</span></h3>
          <div style="color:var(--text-muted);font-size:0.86rem;margin-top:4px">${esc(p.summary_th)}</div>
        </div>
        <button class="modal-close" id="modal-close-btn">&times;</button>
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:14px">
        <span class="pill pill-info">role: ${esc(p.role)}</span>
        <span class="pill pill-muted">cost: ${esc(p.cost)} (~${p.est_ms}ms)</span>
        <span class="pill pill-ready">license: ${esc(p.license)}</span>
        <span class="pill pill-muted">runner: ${esc(p.runner)}</span>
      </div>
      ${p.weights.length || p.assets.length ? `
        <h4 style="margin:14px 0 6px;font-size:0.86rem">Verified Weights &amp; Assets (SHA-256)</h4>
        <div class="code-box">${[...p.weights, ...p.assets].map((w) =>
          `${w.name} (${w.size_mb} MB)\n  sha256: ${w.sha256}`
        ).join("\n")}</div>` : ""}
      ${p.preprocess ? `
        <h4 style="margin:14px 0 6px;font-size:0.86rem">Preprocess Config (manifest.yaml)</h4>
        <div class="code-box">${esc(JSON.stringify(p.preprocess, null, 2))}</div>` : ""}
      ${aliases.length ? `
        <h4 style="margin:14px 0 6px;font-size:0.86rem">Aliases (${aliases.length})</h4>
        <div class="vocab-preview">${aliases.map(([k, v]) => `<span class="vocab-tag">${esc(k)} &rarr; ${esc(v)}</span>`).join("")}</div>` : ""}
      ${vocab.length ? `
        <h4 style="margin:14px 0 6px;font-size:0.86rem">Vocabulary (${vocab.length} terms)</h4>
        <div class="vocab-preview">${vocab.map((v) => `<span class="vocab-tag">${esc(v)}</span>`).join("")}</div>` : ""}
      <h4 style="margin:14px 0 6px;font-size:0.86rem">Example Queries</h4>
      <div style="display:flex;flex-wrap:wrap;gap:8px">
        ${p.examples.map((ex) => `<button class="preset-chip" data-plan="${esc(ex)}">${esc(ex)}</button>`).join("")}
      </div>
    `;
    modal.classList.add("open");
    document.getElementById("modal-close-btn").onclick = () => modal.classList.remove("open");
  }

  // ---------- Event Wiring ----------
  function init() {
    renderUseCases();
    renderBundles();
    renderPacks();
    renderInstalledToggles();
    renderPlan();

    const ucInput = document.getElementById("usecase-search");
    ucInput.addEventListener("input", (e) => { state.ucQuery = e.target.value; renderUseCases(); });
    document.querySelectorAll("[data-uc-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-uc-filter]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.ucFilter = btn.dataset.ucFilter;
        renderUseCases();
      });
    });

    const packInput = document.getElementById("pack-search");
    packInput.addEventListener("input", (e) => { state.packQuery = e.target.value; renderPacks(); });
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
