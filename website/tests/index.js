// Lets `node --test website/tests/` work on Node 21 and later, which load a directory argument as a module.
const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");

for (const name of fs.readdirSync(__dirname).filter((n) => n.endsWith(".test.mjs"))) {
  import(pathToFileURL(path.join(__dirname, name)).href);
}
