import test from "node:test";
import assert from "node:assert/strict";
import { cycleGroup, traceLoop, cycleMarkdown } from "../src/cycles.ts";

const component = {
  nodes: ["a", "b", "c", "d"],
  edges: [["a", "c"], ["c", "b"], ["b", "a"], ["a", "d"], ["d", "a"]],
};

test("trace actual directed edges, preferring a short return path", () => {
  const group = cycleGroup(component);
  assert.deepEqual(traceLoop(group, "a"), ["a", "d", "a"]);
  assert.deepEqual(traceLoop(group, "b"), ["b", "a", "c", "b"]);
  assert.deepEqual(traceLoop(group, "unknown"), []);
});

test("ignore duplicate, self and out-of-group links without inventing a loop", () => {
  const group = cycleGroup({ nodes: ["a", "b"], edges: [["a", "a"], ["a", "b"], ["a", "b"], ["b", "c"]] });
  assert.equal(group.count, 1);
  assert.deepEqual(traceLoop(group), []);
});

test("Markdown separates the example from other members and independent groups", () => {
  const report = cycleMarkdown([component, { nodes: ["x", "y"], edges: [["x", "y"], ["y", "x"]] }]).join("\n");
  assert.match(report, /Group 2 · 2 modules/);
  assert.match(report, /Other modules in this group \(2\)/);
  assert.ok(!report.includes("⇄"));
});

test("long loops use an iterative traversal", () => {
  const nodes = Array.from({length:10000}, (_,i) => String(i));
  const edges = nodes.map((name,i) => [name,nodes[(i+1)%nodes.length]]);
  assert.deepEqual(traceLoop(cycleGroup({nodes, edges})), [...nodes, "0"]);
});
