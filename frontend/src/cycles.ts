import type { GraphPayload } from "./api";

type Component = GraphPayload["cyclic_components"][number];

export function cycleGroup(component: Component) {
  const links = new Map(component.nodes.map((id) => [id, new Set<string>()]));
  let pair: string | undefined;
  let count = 0;
  for (const [from, to] of component.edges) {
    const targets = links.get(from);
    if (!targets || !links.has(to) || from === to || targets.has(to)) continue;
    targets.add(to);
    count++;
    if (links.get(to)?.has(from)) pair ??= to;
  }
  return { links, count, start: pair ?? component.nodes[0], nodes: component.nodes };
}

export type CycleGroup = ReturnType<typeof cycleGroup>;

// Breadth-first traversal gives a shortest directed loop through the chosen member.
// Component membership alone says nothing about the order of imports.
export function traceLoop(group: CycleGroup, start = group.start): string[] {
  if (!group.links.has(start)) return [];
  const parents = new Map<string, string>([[start, start]]);
  const queue = [start];
  for (let i = 0; i < queue.length; i++) {
    const current = queue[i];
    for (const next of group.links.get(current) ?? []) {
      if (next === start) {
        const path = [start, current];
        while (path[path.length - 1] !== start) path.push(parents.get(path[path.length - 1])!);
        return path.reverse();
      }
      if (!parents.has(next)) {
        parents.set(next, current);
        queue.push(next);
      }
    }
  }
  return [];
}

export const cycleExplanation =
  "A circular dependency means a module depends on itself through other modules. Each arrow means “depends on”. A group can contain several overlapping loops.";

export function cycleMarkdown(components: Component[]) {
  const lines = ["## Circular dependencies", "", cycleExplanation, ""];
  components.forEach((component, index) => {
    const group = cycleGroup(component);
    const path = traceLoop(group);
    lines.push(
      "### Group " + (index + 1) + " · " + group.nodes.length + " modules · " + group.count + " links",
      "",
    );
    if (path.length) {
      const names = path.map((id) => "`" + id.replace(/`/g, "ˋ") + "`");
      if (path.length <= 7) lines.push("Example loop · " + names.join(" → "), "");
      else {
        lines.push("Example loop in dependency order", "");
        names.forEach((name, i) =>
          lines.push(i + 1 + ". " + name + (i === names.length - 1 ? " (back to start)" : "")),
        );
        lines.push("");
      }
    } else lines.push("No complete path available.", "");
    const visited = new Set(path);
    const others = group.nodes.filter((id) => !visited.has(id));
    if (others.length) {
      lines.push("<details>", "<summary>Other modules in this group (" + others.length + ")</summary>", "");
      for (const id of others) lines.push("- `" + id.replace(/`/g, "ˋ") + "`");
      lines.push("", "</details>", "");
    }
  });
  return lines;
}
