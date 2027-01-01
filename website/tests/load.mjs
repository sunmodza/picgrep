// Loads the site scripts the way a browser does (plain scripts that share `window`), with a minimal fake DOM.
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

export const SITE = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
export const readSite = (file) => fs.readFileSync(path.join(SITE, file), "utf8");
export const PAGES = ["index.html", "packs.html", "planner.html", "benchmarks.html", "submit.html"];

export const decodeHtml = (s) => s
  .replace(/&quot;/g, '"').replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&#39;/g, "'").replace(/&amp;/g, "&");

/** Values of `attr` in an HTML string. */
export const attrValues = (html, attr) =>
  [...html.matchAll(new RegExp(`\\s${attr}=(?:"([^"]*)"|'([^']*)')`, "g"))].map((m) => decodeHtml(m[1] ?? m[2]));

function fakeElement(id) {
  const classes = new Set();
  const attributes = new Map();
  return {
    id, innerHTML: "", textContent: "", value: "", href: undefined, style: {}, dataset: {}, isConnected: true,
    classList: {
      add: (c) => classes.add(c),
      remove: (c) => classes.delete(c),
      contains: (c) => classes.has(c),
      toggle: (c, on) => (on ? classes.add(c) : classes.delete(c))
    },
    setAttribute: (k, v) => attributes.set(k, v),
    removeAttribute(k) { attributes.delete(k); if (k === "href") this.href = undefined; },
    getAttribute: (k) => attributes.get(k) ?? null,
    addEventListener() {}, querySelectorAll: () => [], appendChild() {}, removeChild() {}, select() {}, focus() {}
  };
}

export function loadSite(overrides = {}) {
  const elements = new Map();
  const document = {
    addEventListener() {},
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, fakeElement(id));
      return elements.get(id);
    },
    querySelectorAll: () => [],
    querySelector: () => null,
    createElement: () => fakeElement(""),
    body: fakeElement("body"),
    activeElement: null,
    execCommand: () => true,
    ...overrides.document
  };
  const window = {};
  const context = vm.createContext({
    window, document, navigator: overrides.navigator || { platform: "Linux" }, module: { exports: {} },
    setTimeout: overrides.setTimeout || setTimeout, clearTimeout: overrides.clearTimeout || clearTimeout,
    URL, console
  });
  for (const file of ["data/catalog.js", "app.js"]) {
    vm.runInContext(readSite(file), context, { filename: file });
  }
  return { app: context.module.exports, catalog: window.PICGREP_CATALOG, element: (id) => document.getElementById(id) };
}

/** Objects made inside the vm context have other prototypes, which strict deep equality rejects. */
export const plain = (value) => JSON.parse(JSON.stringify(value));
