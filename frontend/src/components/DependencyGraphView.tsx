import { memo, useMemo, useState } from "react";
import { GraphCanvas } from "./GraphCanvas";
import { GraphPayload } from "../api";
import { SearchIcon } from "./Icons";

interface Props {
  data: GraphPayload;
  onInspectRelationships?: (nodeId: string) => void;
}

export const DependencyGraphView = memo(function DependencyGraphView({ data, onInspectRelationships }: Props) {
  const [viewMode, setViewMode] = useState<"graph" | "edges">("graph");
  const [showStdlib, setShowStdlib] = useState(false);
  const [showExternal, setShowExternal] = useState(true);
  const [cyclesOnly, setCyclesOnly] = useState(false);
  const [filterText, setFilterText] = useState("");
  const [focused, setFocused] = useState(false);
  const [selection, setSelectedNodeId] = useState<string | null>(null);

  const cycleNodeSet = useMemo(() => {
    const s = new Set<string>();
    for (const c of data.cyclic_components) {
      for (const n of c.nodes) s.add(n);
    }
    return s;
  }, [data.cyclic_components]);

  const selfImportSet = useMemo(() => new Set(data.self_imports), [data.self_imports]);

  const eligible = useMemo(
    () =>
      data.graph.nodes.filter(
        (n) =>
          (showStdlib || n.dependency_kind !== "standard_library") &&
          (showExternal || n.dependency_kind !== "external") &&
          (!cyclesOnly || cycleNodeSet.has(n.node_id)),
      ),
    [data.graph.nodes, showExternal, showStdlib, cyclesOnly, cycleNodeSet],
  );

  const query = filterText.trim().toLowerCase();
  const matches = useMemo(
    () =>
      new Set(
        eligible
          .filter((n) => [n.node_id, n.name, n.file_path].some((value) => value?.toLowerCase().includes(query)))
          .map((n) => n.node_id),
      ),
    [eligible, query],
  );
  const visibleNodes = useMemo(() => {
    if (!query) return eligible;
    const neighbors = new Set(matches);
    for (const e of data.graph.edges) {
      if (matches.has(e.source_id)) neighbors.add(e.target_id);
      if (matches.has(e.target_id)) neighbors.add(e.source_id);
    }
    return eligible.filter((n) => neighbors.has(n.node_id));
  }, [eligible, matches, query, data.graph.edges]);
  const visibleNodeIds = useMemo(() => new Set(visibleNodes.map((n) => n.node_id)), [visibleNodes]);

  const visibleEdges = useMemo(
    () =>
      data.graph.edges.filter(
        (e) =>
          visibleNodeIds.has(e.source_id) &&
          visibleNodeIds.has(e.target_id) &&
          (!query || viewMode === "graph" || matches.has(e.source_id) || matches.has(e.target_id)),
      ),
    [data.graph.edges, visibleNodeIds, query, matches, viewMode],
  );

  const byId = useMemo(() => new Map(visibleNodes.map((n) => [n.node_id, n])), [visibleNodes]);
  const hub = useMemo(() => {
    const degree = new Map<string, number>();
    for (const edge of visibleEdges)
      for (const id of [edge.source_id, edge.target_id]) degree.set(id, (degree.get(id) ?? 0) + 1);
    const candidates = visibleNodes.filter((n) => matches.has(n.node_id));
    const exact = candidates.find(
      (n) => n.node_id.toLowerCase() === query || n.file_path?.toLowerCase() === query,
    );
    if (exact) return exact.node_id;
    const internal = candidates.filter((n) => n.is_internal);
    return (internal.length ? internal : candidates).reduce<string | null>(
      (best, node) => (!best || (degree.get(node.node_id) ?? 0) > (degree.get(best) ?? 0) ? node.node_id : best),
      null,
    );
  }, [visibleNodes, visibleEdges, query, matches]);
  const selectedNodeId = selection && byId.has(selection) ? selection : focused ? hub : null;
  const selectedNode = selectedNodeId ? byId.get(selectedNodeId) : null;
  function choose(id: string | null) {
    setSelectedNodeId(id);
    if (!id) setFocused(false);
  }

  const { outgoing, incoming } = useMemo(() => {
    if (!selectedNodeId) return { outgoing: [] as string[], incoming: [] as string[] };
    const out = visibleEdges.filter((e) => e.source_id === selectedNodeId).map((e) => e.target_id);
    const inc = visibleEdges.filter((e) => e.target_id === selectedNodeId).map((e) => e.source_id);
    return { outgoing: Array.from(new Set(out)), incoming: Array.from(new Set(inc)) };
  }, [selectedNodeId, visibleEdges]);

  return (
    <div className="stack-md">
      <div className="glass-panel toolbar-card">
        <div className="segmented" aria-label="Graph layout">
          <button
            aria-pressed={focused && viewMode === "graph"}
            className={focused && viewMode === "graph" ? "seg active" : "seg"}
            onClick={() => {
              setViewMode("graph");
              setFocused(true);
            }}
          >
            Focus
          </button>
          <button
            aria-pressed={!focused && viewMode === "graph"}
            className={!focused && viewMode === "graph" ? "seg active" : "seg"}
            onClick={() => {
              setViewMode("graph");
              choose(null);
            }}
          >
            Network
          </button>
          <button
            aria-pressed={viewMode === "edges"}
            className={viewMode === "edges" ? "seg active" : "seg"}
            onClick={() => setViewMode("edges")}
          >
            Edge list
          </button>
        </div>
        <div className="search-inline grow">
          <SearchIcon size={14} />
          <input
            placeholder="Find a module or file…"
            aria-label="Find a module or file"
            type="search"
            value={filterText}
            onChange={(e) => {
              setFilterText(e.target.value);
              setSelectedNodeId(null);
              if (e.target.value.trim() && viewMode === "graph") setFocused(true);
            }}
          />
        </div>

        <label className="chip-toggle">
          <input type="checkbox" checked={showExternal} onChange={(e) => setShowExternal(e.target.checked)} />
          External
        </label>
        <label className="chip-toggle">
          <input type="checkbox" checked={showStdlib} onChange={(e) => setShowStdlib(e.target.checked)} />
          Stdlib
        </label>
        <label className="chip-toggle">
          <input type="checkbox" checked={cyclesOnly} onChange={(e) => setCyclesOnly(e.target.checked)} />
          Cycles Only
        </label>
      </div>

      <div className="legend-bar">
        <span>
          <i className="legend-dot" style={{ background: "var(--blue)" }} /> Internal
        </span>
        <span>
          <i className="legend-dot" style={{ background: "var(--danger)" }} /> In Cycle
        </span>
        <span>
          <i className="legend-dot" style={{ background: "var(--violet)" }} /> External
        </span>
        <span>
          <i className="legend-dot" style={{ background: "var(--success)" }} /> Stdlib
        </span>
        <span className="muted small push-right">
          {query && matches.size + " matches · "}
          {focused && viewMode === "graph"
            ? new Set([...incoming, ...outgoing]).size + " connected modules"
            : visibleNodes.length + " nodes · " + visibleEdges.length + " edges"}
        </span>
      </div>

      {viewMode === "graph" ? (
        <div className="split-panel graph-split">
          <GraphCanvas
            nodes={visibleNodes}
            edges={visibleEdges}
            cycles={cycleNodeSet}
            selected={selectedNodeId}
            focus={focused ? selectedNodeId : null}
            choose={choose}
          />
          <aside className="glass-panel detail-pane">
            {!selectedNode ? (
              <div className="empty-inline tall">
                <strong>Node Inspector</strong>
                <p className="muted small">
                  Select a module to highlight its imports and the modules that use it.
                </p>
              </div>
            ) : (
              <div key={selectedNode.node_id} className="stack-md">
                <div className="between">
                  <span className="pill info">{selectedNode.dependency_kind}</span>
                  <button type="button" className="link-btn" onClick={() => choose(null)}>
                    Clear
                  </button>
                </div>

                <div>
                  <h4 className="mono break">{selectedNode.name}</h4>
                  {selectedNode.file_path && <p className="muted mono small break">{selectedNode.file_path}</p>}
                </div>

                {(cycleNodeSet.has(selectedNode.node_id) || selfImportSet.has(selectedNode.node_id)) && (
                  <div className="row-wrap">
                    {cycleNodeSet.has(selectedNode.node_id) && <span className="pill danger">In Cycle</span>}
                    {selfImportSet.has(selectedNode.node_id) && <span className="pill warn">Self-Import</span>}
                  </div>
                )}

                {selectedNode.is_internal && onInspectRelationships && (
                  <button
                    type="button"
                    className="primary-btn compact full"
                    onClick={() => onInspectRelationships(selectedNode.node_id)}
                  >
                    Open Relationships
                  </button>
                )}

                <div className="inspector-group">
                  <h5>
                    <i className="legend-dot" style={{ background: "var(--success)" }} /> Imports (
                    {outgoing.length})
                  </h5>
                  {outgoing.length === 0 ? (
                    <span className="muted small">None</span>
                  ) : (
                    <div className="stack-xs">
                      {outgoing.map((id) => (
                        <button
                          key={`out-${id}`}
                          type="button"
                          className="dep-item mono"
                          onClick={() => byId.has(id) && setSelectedNodeId(id)}
                        >
                          → {id}
                        </button>
                      ))}
                    </div>
                  )}
                </div>

                <div className="inspector-group">
                  <h5>
                    <i className="legend-dot" style={{ background: "var(--signal)" }} /> Imported by (
                    {incoming.length})
                  </h5>
                  {incoming.length === 0 ? (
                    <span className="muted small">None</span>
                  ) : (
                    <div className="stack-xs">
                      {incoming.map((id) => (
                        <button
                          key={`in-${id}`}
                          type="button"
                          className="dep-item mono"
                          onClick={() => byId.has(id) && setSelectedNodeId(id)}
                        >
                          ← {id}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            )}
          </aside>
        </div>
      ) : (
        <div className="glass-panel">
          {visibleEdges.length === 0 ? (
            <div className="empty-inline">
              <strong>No matching edges</strong>
            </div>
          ) : (
            <div className="edge-list">
              <p className="muted small">
                Each row points from the importing module to its dependency. Select a name to focus the graph.
              </p>
              {visibleEdges.map((e, idx) => (
                <div key={`${e.source_id}-${e.target_id}-${idx}`} className="edge-row">
                  <button
                    className="text-action mono"
                    onClick={() => {
                      setViewMode("graph");
                      setFocused(true);
                      setSelectedNodeId(e.source_id);
                    }}
                  >
                    {e.source_id}
                  </button>
                  <span className="edge-arrow">→</span>
                  <button
                    className="text-action mono"
                    onClick={() => {
                      setViewMode("graph");
                      setFocused(true);
                      setSelectedNodeId(e.target_id);
                    }}
                  >
                    {e.target_id}
                  </button>
                  <span className="pill neutral">{e.dependency_kind}</span>
                  {e.is_self_import && <span className="pill warn">self</span>}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
});
