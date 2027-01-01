# Using `picgrep` as an AI Coding Agent

The skill that agents load is [`skills/picgrep/SKILL.md`](../skills/picgrep/SKILL.md). It has the working rules and the common commands. Two references go with it:

- [`dsl-and-errors.md`](../skills/picgrep/references/dsl-and-errors.md): query syntax, matching rules, error codes `E001` to `E107`, and the 9 MCP tools.
- [`packs.md`](../skills/picgrep/references/packs.md): all packs and bundles with size and license.

The workflow in short:

1. **See what can be asked.** Call `picgrep_vocab` (or run `picgrep vocab --json`) for the installed classes, tags and aliases.
2. **Check the query.** Call `picgrep_plan` or `picgrep_explain` (or run `picgrep plan --json '<query>'`). They search nothing. `--explain` is different: it searches the images and explains each result.
3. **Search once.** Call `picgrep_search`, or `picgrep_contact_sheet` to get the matches as one labeled image. On an error, follow the code and the `= help:` line.
