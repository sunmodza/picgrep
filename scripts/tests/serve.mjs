// Static file server for the installer tests: node serve.mjs <folder>. Prints its address.
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import path from "node:path";

const root = path.resolve(process.argv[2]);

const server = createServer(async (request, response) => {
  const file = path.join(root, path.normalize(new URL(request.url, "http://localhost").pathname));
  try {
    const body = await readFile(file);
    response.setHeader("content-type", file.endsWith("latest") ? "application/json" : "application/octet-stream");
    response.end(body);
  } catch {
    response.writeHead(404).end("not found");
  }
});
server.listen(0, "127.0.0.1", () => console.log(`http://127.0.0.1:${server.address().port}`));
