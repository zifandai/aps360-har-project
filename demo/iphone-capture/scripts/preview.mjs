import { readFile } from "node:fs/promises";
import { createServer } from "node:http";

const files = new Map([
  ["/", ["index.html", "text/html"]],
  ["/index.html", ["index.html", "text/html"]],
  ["/styles.css", ["styles.css", "text/css"]],
  ["/app.mjs", ["app.mjs", "text/javascript"]],
  ["/signal.mjs", ["signal.mjs", "text/javascript"]],
]);

const host = "127.0.0.1";
const port = Number(process.env.PORT ?? 4173);
const server = createServer(async (request, response) => {
  if (request.method !== "GET" && request.method !== "HEAD") {
    response.writeHead(405, { Allow: "GET, HEAD" }).end();
    return;
  }

  const path = (request.url ?? "").split("?", 1)[0];
  const file = files.get(path);
  if (!file) {
    response.writeHead(404).end();
    return;
  }

  try {
    const [filename, mediaType] = file;
    const bytes = await readFile(new URL(filename, new URL("../dist/", import.meta.url)));
    response.writeHead(200, {
      "Cache-Control": "no-store",
      "Content-Length": bytes.length,
      "Content-Type": mediaType + "; charset=utf-8",
    });
    response.end(request.method === "GET" ? bytes : undefined);
  } catch (error) {
    if (error.code !== "ENOENT") console.error(error);
    response.writeHead(error.code === "ENOENT" ? 404 : 500).end();
  }
});

server.listen(port, host, () => {
  console.log("C192 preview at http://" + host + ":" + server.address().port + "/");
});
