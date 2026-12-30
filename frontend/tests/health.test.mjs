import test, { after } from "node:test";
import assert from "node:assert/strict";
import { createServer } from "vite";

const server = await createServer({
  configFile: false,
  server: { middlewareMode: true, hmr: false, watch: null },
});
after(() => server.close());
const { computeRepoInsights, buildMarkdownReport } = await server.ssrLoadModule("/src/api.ts");

function snapshot(checked, total) {
  const files = Array.from({ length: total }, (_, i) => ({
    path: i + ".kt",
    language: "Kotlin",
    source: true,
    analyzed: i < checked,
    indexed: true,
  }));
  files.push({ path: "README.md", source: false, indexed: true, analyzed: false });
  const nodes = files.slice(0, checked).map((f) => ({
    node_id: f.path,
    name: f.path,
    file_path: f.path,
    is_internal: true,
  }));
  return {
    graph: { nodes, edges: [] },
    cyclic_components: [],
    self_imports: [],
    statistics: { analyzed_files: checked, internal_edges: 0 },
    coverage: { files, source_count: total, analyzed: checked, indexed: files.length },
  };
}

test("vision-box retains the structural score in the UI and export", () => {
  const graph = snapshot(136, 137);
  graph.statistics.internal_edges = 637;
  graph.statistics.cyclic_components = 1;
  const info = computeRepoInsights(graph);
  assert.equal(info.healthScore, 82);
  assert.equal(info.healthLabel, "Healthy");
  assert.equal(info.coveragePercent, "99.27%");
  const report = buildMarkdownReport({ name: "vision-box" }, graph, info, null);
  assert.ok(report.includes("82/100") && report.includes("99.27%"));
});

test("a checked file with no imports is still evidence, even with partial coverage", () => {
  for (const [total, expected] of [
    [1, "100%"],
    [5, "20%"],
  ]) {
    const info = computeRepoInsights(snapshot(1, total));
    assert.equal(info.healthScore, 100);
    assert.equal(info.coveragePercent, expected);
  }
});

test("distinguish no source files from zero import coverage", () => {
  const docs = computeRepoInsights(snapshot(0, 0));
  const unsupported = computeRepoInsights(snapshot(0, 3));
  assert.equal(docs.healthScore, null);
  assert.equal(docs.coveragePercent, null);
  assert.equal(unsupported.healthScore, null);
  assert.equal(unsupported.coveragePercent, "0%");
});

test("legacy analysis can show health without inventing a percentage", () => {
  const graph = snapshot(1, 1);
  delete graph.coverage;
  const info = computeRepoInsights(graph);
  assert.equal(info.healthScore, 100);
  assert.equal(info.coveragePercent, null);
});
