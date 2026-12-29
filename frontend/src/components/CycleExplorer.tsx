import { useMemo, useState } from "react";
import { ArrowDown, ArrowUpRight, ChevronDown, RotateCcw } from "lucide-react";
import type { GraphPayload } from "../api";
import { cycleExplanation, cycleGroup, traceLoop } from "../cycles";
import "./CycleExplorer.css";

type Props = {
  graph: GraphPayload;
  inspect: (id: string) => void;
  code: (file: string, line?: number) => void;
};

export function CycleExplorer({ graph, inspect, code }: Props) {
  const groups = useMemo(() => graph.cyclic_components.map(cycleGroup), [graph]);
  const imports = useMemo(() => {
    const bySource = new Map<string, Map<string, GraphPayload["graph"]["edges"][number]>>();
    for (const edge of graph.graph.edges) {
      if (edge.dependency_kind !== "internal") continue;
      const targets = bySource.get(edge.source_id) ?? new Map();
      targets.set(edge.target_id, edge);
      bySource.set(edge.source_id, targets);
    }
    return bySource;
  }, [graph]);
  const [choice, setChoice] = useState<{ group: number; id?: string }>({ group: 0 });
  const [expanded, setExpanded] = useState(false);
  const [query, setQuery] = useState("");
  const [limit, setLimit] = useState(16);
  const groupIndex = groups[choice.group] ? choice.group : 0;
  const group = groups[groupIndex];
  const start = group?.links.has(choice.id ?? "") ? choice.id : group?.start;
  const loop = useMemo(() => (group ? traceLoop(group, start) : []), [group, start]);
  if (!group) return <p>No circular dependencies detected.</p>;
  const matches = expanded
    ? group.nodes.filter((id) => id.toLowerCase().includes(query.trim().toLowerCase()))
    : [];
  function choose(index: number, id?: string) {
    setChoice({ group: index, id });
    setQuery("");
    setLimit(16);
    setExpanded(false);
  }
  return (
    <div className="cycle-explorer">
      <p>{cycleExplanation}</p>
      {groups.length > 1 && (
        <label className="cycle-select no-print">
          Choose a group
          <select value={groupIndex} onChange={(e) => choose(Number(e.target.value))}>
            {groups.map((g, i) => (
              <option key={i} value={i}>
                Group {i + 1} · {g.nodes.length} modules · {g.start}
              </option>
            ))}
          </select>
        </label>
      )}
      <div className="loop-card">
        <div className="loop-head">
          <strong>
            Group {groupIndex + 1} of {groups.length}
          </strong>
          <span>
            {group.nodes.length} modules · {group.count} direct links
          </span>
        </div>
        <div aria-live="polite">
          {loop.length ? (
            <>
              <div className="loop-caption">
                {loop.length === 3
                  ? "Two modules depend on each other"
                  : "Example loop through " + (loop.length - 1) + " modules"}
              </div>
              <ol key={start} className="loop-path">
                {loop.map((id, i) => {
                  const last = i === loop.length - 1;
                  const edge = imports.get(id)?.get(loop[i + 1]);
                  const line = edge?.imports?.[0]?.start_line;
                  const Icon = last ? RotateCcw : ArrowDown;
                  return (
                    <li key={i}>
                      <Icon size={15} aria-hidden />
                      <button className="mono" onClick={() => inspect(id)} title="See module relationships">
                        {id}
                      </button>
                      {last ? (
                        <span>Back to start</span>
                      ) : edge?.source_file && line ? (
                        <button
                          className="loop-line no-print"
                          title={edge.imports?.[0].statement}
                          aria-label={"Open " + edge.source_file + " at line " + line}
                          onClick={() => code(edge.source_file!, line)}
                        >
                          Line {line}
                          <ArrowUpRight size={13} />
                        </button>
                      ) : null}
                    </li>
                  );
                })}
              </ol>
            </>
          ) : (
            <p>No complete path available for this module.</p>
          )}
        </div>
        <div className="no-print">
          <button className="loop-toggle" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
            {expanded ? "Hide modules" : "Explore all " + group.nodes.length + " modules"}
            <ChevronDown size={16} />
          </button>
          {expanded && (
            <div className="loop-picker">
              <input
                type="search"
                aria-label="Search modules in this group"
                placeholder="Find a module to trace its loop"
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                  setLimit(16);
                }}
              />
              {matches.slice(0, limit).map((id) => (
                <button
                  key={id}
                  className="mono"
                  aria-pressed={id === start}
                  onClick={() => choose(groupIndex, id)}
                >
                  {id}
                </button>
              ))}
              {!matches.length && <p>No matching modules in this group.</p>}
              {matches.length > limit && (
                <button className="text-action" onClick={() => setLimit(limit + 16)}>
                  Show more ({matches.length - limit} remaining)
                </button>
              )}
            </div>
          )}
        </div>
      </div>
      {groups.length > 1 && (
        <div className="loop-print">
          Other groups
          {groups.map(
            (g, i) =>
              i !== groupIndex && (
                <p key={i}>
                  Group {i + 1} · {g.nodes.length} modules
                  <br />
                  {traceLoop(g).join(" → ")}
                </p>
              ),
          )}
        </div>
      )}
    </div>
  );
}
