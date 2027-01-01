### One-Line Install or Update (Bundled ONNX Runtime v1.20.1 + `@bundle/starter` included)

**Update existing install:**
```bash
picgrep update
```

**Fresh install — macOS / Linux:**
```bash
curl -fsSL https://sunmodza.github.io/picgrep/install.sh | sh
```

**Fresh install — Windows (PowerShell):**
```powershell
irm https://sunmodza.github.io/picgrep/install.ps1 | iex
```

**AI Coding Agents (Claude Code / Gemini CLI / Codex / Pi / 20+ Harnesses):**
```bash
npx skills add sunmodza/picgrep
```

> Every archive bundles **ONNX Runtime v1.20.1** and `THIRD_PARTY_NOTICES.txt`. Linux needs x86_64 and glibc 2.28 or newer. Set `PICGREP_NO_STARTER=1` for binary-only install, or `--no-auto-install` / `PICGREP_OFFLINE=1` in air-gapped CI.
