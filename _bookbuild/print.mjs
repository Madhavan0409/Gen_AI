#!/usr/bin/env node
/**
 * Print book.html to PDF with headless Edge (CDP).
 *
 *   node print.mjs book.html dist [port]
 *
 * Produces:
 *   dist/cover.pdf   page 1 only, no header/footer
 *   dist/body.pdf    pages 2..N, with running header and page numbers
 *
 * assemble.py merges the two into the final book.
 */

import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

const EDGE = process.env.EDGE_PATH ||
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe";

const htmlPath = path.resolve(process.argv[2] ?? "book.html");
const outDir = path.resolve(process.argv[3] ?? "dist");
const port = Number(process.argv[4] ?? 9333);

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function waitForEndpoint(port, timeoutMs = 45000) {
  const deadline = Date.now() + timeoutMs;
  let lastError;
  while (Date.now() < deadline) {
    try {
      const response = await fetch(`http://127.0.0.1:${port}/json/version`);
      if (response.ok) return await response.json();
      lastError = new Error(`HTTP ${response.status}`);
    } catch (error) {
      lastError = error;
    }
    await sleep(150);
  }
  throw new Error(`DevTools endpoint on port ${port} did not start: ${lastError}`);
}

async function pageTarget(port) {
  const deadline = Date.now() + 15000;
  while (Date.now() < deadline) {
    try {
      const response = await fetch(`http://127.0.0.1:${port}/json/list`);
      const targets = await response.json();
      const page = targets.find((t) => t.type === "page" && t.webSocketDebuggerUrl);
      if (page) return page;
    } catch {
      /* retry */
    }
    await sleep(120);
  }
  throw new Error("No page target found");
}

class Cdp {
  #socket;
  #nextId = 1;
  #pending = new Map();
  #waiters = new Map();

  constructor(url) {
    this.#socket = new WebSocket(url);
    this.#socket.addEventListener("message", (event) => {
      const message = JSON.parse(event.data);
      if (message.id && this.#pending.has(message.id)) {
        const { resolve, reject } = this.#pending.get(message.id);
        this.#pending.delete(message.id);
        if (message.error) reject(new Error(message.error.message));
        else resolve(message.result);
        return;
      }
      const waiters = this.#waiters.get(message.method);
      if (waiters?.length) waiters.shift()(message.params);
    });
  }

  open() {
    return new Promise((resolve, reject) => {
      this.#socket.addEventListener("open", () => resolve(), { once: true });
      this.#socket.addEventListener("error", () => reject(new Error("WebSocket failed")), { once: true });
    });
  }

  send(method, params = {}) {
    const id = this.#nextId++;
    return new Promise((resolve, reject) => {
      this.#pending.set(id, { resolve, reject });
      this.#socket.send(JSON.stringify({ id, method, params }));
    });
  }

  once(method, timeoutMs = 60000) {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`Timeout waiting for ${method}`)), timeoutMs);
      const list = this.#waiters.get(method) ?? [];
      list.push((params) => {
        clearTimeout(timer);
        resolve(params);
      });
      this.#waiters.set(method, list);
    });
  }

  close() {
    try {
      this.#socket.close();
    } catch {
      /* ignore */
    }
  }
}

const HEADER = `
<div style="width:100%;padding:0 15mm;font-family:'Segoe UI',Arial,sans-serif;
            font-size:7pt;color:#8a97a5;display:flex;justify-content:space-between;">
  <span>Generative AI: From Notebooks to Systems</span>
  <span>gen-ai-work-master</span>
</div>`;

const FOOTER = `
<div style="width:100%;padding:0 15mm;font-family:'Segoe UI',Arial,sans-serif;
            font-size:7.5pt;color:#8a97a5;display:flex;justify-content:space-between;">
  <span>Compiled from the source repository</span>
  <span><span class="pageNumber"></span> / <span class="totalPages"></span></span>
</div>`;

function printSettings({ withChrome, pageRanges }) {
  return {
    printBackground: true,
    paperWidth: 8.27,
    paperHeight: 11.69,
    marginTop: 0.67,
    marginBottom: 0.75,
    marginLeft: 0.59,
    marginRight: 0.59,
    preferCSSPageSize: false,
    displayHeaderFooter: withChrome,
    headerTemplate: withChrome ? HEADER : "<div></div>",
    footerTemplate: withChrome ? FOOTER : "<div></div>",
    pageRanges,
    transferMode: "ReturnAsBase64",
  };
}

async function main() {
  mkdirSync(outDir, { recursive: true });
  const profile = mkdtempSync(path.join(tmpdir(), "edge-cdp-"));
  const edge = spawn(EDGE, [
    "--headless=new",
    `--remote-debugging-port=${port}`,
    `--user-data-dir=${profile}`,
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-extensions",
    "--disable-background-networking",
    "--disable-sync",
    "--disable-gpu",
    "--hide-scrollbars",
    "--mute-audio",
    "about:blank",
  ], { stdio: "ignore", windowsHide: true });

  let cdp;
  try {
    await waitForEndpoint(port);
    const target = await pageTarget(port);
    cdp = new Cdp(target.webSocketDebuggerUrl);
    await cdp.open();

    await cdp.send("Page.enable");
    await cdp.send("Runtime.enable");
    await cdp.send("Emulation.setEmulatedMedia", { media: "print" });

    const loaded = cdp.once("Page.loadEventFired");
    await cdp.send("Page.navigate", { url: pathToFileURL(htmlPath).href });
    await loaded;

    await cdp.send("Runtime.evaluate", {
      expression: `Promise.all([
        document.fonts.ready,
        new Promise((r) => (document.readyState === "complete" ? r() : addEventListener("load", r, { once: true }))),
      ]).then(() => true)`,
      awaitPromise: true,
    });
    await sleep(400);

    const pages = await cdp.send("Runtime.evaluate", {
      expression: "document.querySelectorAll('.pmark').length",
      returnByValue: true,
    });
    console.log(`Document has ${pages.result.value} page markers`);

    const cover = await cdp.send("Page.printToPDF", printSettings({ withChrome: false, pageRanges: "1" }));
    writeFileSync(path.join(outDir, "cover.pdf"), Buffer.from(cover.data, "base64"));

    const body = await cdp.send("Page.printToPDF", printSettings({ withChrome: true, pageRanges: "2-" }));
    writeFileSync(path.join(outDir, "body.pdf"), Buffer.from(body.data, "base64"));

    console.log(`Wrote ${path.join(outDir, "cover.pdf")} and ${path.join(outDir, "body.pdf")}`);
  } finally {
    cdp?.close();
    edge.kill();
    await sleep(300);
    try {
      rmSync(profile, { recursive: true, force: true });
    } catch {
      /* Edge may still hold files; leave the temp dir */
    }
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
