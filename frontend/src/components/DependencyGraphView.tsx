import { useMemo, useState } from "react";
import { GraphNode, GraphPayload } from "../api";
import { SearchIcon } from "./Icons";

interface Props {
  data: GraphPayload;
  onInspectRelationships?: (nodeId: string) => void;
}

interface PositionedNode extends GraphNode {
  x: number;
  y: number;
  inCycle: boolean;
  isSelfImport: boolean;
}

function nodeColor(node: PositionedNode): string {
  if (node.inCycle) return "var(--danger)";
  if (node.dependency_kind === "internal") return "var(--blue)";
  if (node.dependency_kind === "external") return "var(--violet)";
  return "var(--success)";
}

function shortLabel(name: string): string {
  const parts = name.split(".");
  if (parts.length <= 2) return name;
  return `…${parts.slice(-2).join(".")}`;
}

export function DependencyGraphView({ data, onInspectRelationships }: Props) {
  const [viewMode, setViewMode] = useState<"graph" | "edges">("graph");
  const [showStdlib, setShowStdlib] = useState(false);
  const [showExternal, setShowExternal] = useState(true);
  const [cyclesOnly, setCyclesOnly] = useState(false);
  const [filterText, setFilterText] = useState("");
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);

  const cycleNodeSet = useMemo(() => {
    const s = new Set<string>();
    for (const c of data.cyclic_components) {
      for (const n of c.nodes) s.add(n);
    }
    return s;
  }, [data.cyclic_components]);

  const selfImportSet = useMemo(() => new Set(data.self_imports), [data.self_imports]);

  const visibleNodes = useMemo(() => {
    const q = filterText.trim().toLowerCase();
    return data.graph.nodes.filter((n) => {
      if (!showStdlib && n.dependency_kind === "standard_library") return false;
      if (!showExternal && n.dependency_kind === "external") return false;
      if (cyclesOnly && !cycleNodeSet.has(n.node_id)) return false;
      if (q && !n.node_id.toLowerCase().includes(q) && !n.name.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [data.graph.nodes, showStdlib, showExternal, cyclesOnly, filterText, cycleNodeSet]);

  const visibleNodeIds = useMemo(() => new Set(visibleNodes.map((n) => n.node_id)), [visibleNodes]);

  const visibleEdges = useMemo(
    () =>
      data.graph.edges.filter(
        (e) => visibleNodeIds.has(e.source_id) && visibleNodeIds.has(e.target_id)
      ),
    [data.graph.edges, visibleNodeIds]
  );

  const { width, height, positioned, byId } = useMemo(() => {
    const count = Math.max(visibleNodes.length, 1);
    const size = Math.min(1100, Math.max(640, 480 + count * 18));
    const cx = size / 2;
    const cy = size / 2;

    const internal = visibleNodes.filter((n) => n.is_internal);
    const external = visibleNodes.filter((n) => !n.is_internal);

    const innerR = external.length > 0 ? size * 0.27 : size * 0.36;
    const outerR = size * 0.42;

    const place = (list: GraphNode[], radius: number): PositionedNode[] =>
      list.map((n, i) => {
        const angle = (2 * Math.PI * i) / Math.max(list.length, 1) - Math.PI / 2;
        return {
          ...n,
          x: cx + radius * Math.cos(angle),
          y: cy + radius * Math.sin(angle),
          inCycle: cycleNodeSet.has(n.node_id),
          isSelfImport: selfImportSet.has(n.node_id),
        };
      });

    const allPlaced = [...place(internal, innerR), ...place(external, outerR)];
    const map = new Map(allPlaced.map((n) => [n.node_id, n]));
    return { width: size, height: size, positioned: allPlaced, byId: map };
  }, [visibleNodes, cycleNodeSet, selfImportSet]);

  const selectedNode = selectedNodeId ? byId.get(selectedNodeId) || null : null;

  const { outgoing, incoming } = useMemo(() => {
    if (!selectedNodeId) return { outgoing: [] as string[], incoming: [] as string[] };
    const out = data.graph.edges
      .filter((e) => e.source_id === selectedNodeId)
      .map((e) => e.target_id);
    const inc = data.graph.edges
      .filter((e) => e.target_id === selectedNodeId)
      .map((e) => e.source_id);
    return { outgoing: Array.from(new Set(out)), incoming: Array.from(new Set(inc)) };
  }, [selectedNodeId, data.graph.edges]);

  const connectedToSelected = useMemo(() => {
    const s = new Set<string>();
    if (selectedNodeId) {
      s.add(selectedNodeId);
      outgoing.forEach((id) => s.add(id));
      incoming.forEach((id) => s.add(id));
    }
    return s;
  }, [selectedNodeId, outgoing, incoming]);

  return (
    <div className="stack-md">
      <div className="glass-panel toolbar-card">
        <div className="segmented">
          <button
            type="button"
            className={viewMode === "graph" ? "seg active" : "seg"}
            onClick={() => setViewMode("graph")}
          >
            Visual Map
          </button>
          <button
            type="button"
            className={viewMode === "edges" ? "seg active" : "seg"}
            onClick={() => setViewMode("edges")}
          >
            Edge List ({visibleEdges.length})
          </button>
        </div>

        <div className="search-inline grow">
          <SearchIcon size={14} />
          <input
            placeholder="Filter modules..."
            value={filterText}
            onChange={(e) => setFilterText(e.target.value)}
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
        <span><i className="legend-dot" style={{ background: "var(--blue)" }} /> Internal</span>
        <span><i className="legend-dot" style={{ background: "var(--danger)" }} /> In Cycle</span>
        <span><i className="legend-dot" style={{ background: "var(--violet)" }} /> External</span>
        <span><i className="legend-dot" style={{ background: "var(--success)" }} /> Stdlib</span>
        <span className="muted small push-right">
          {visibleNodes.length} nodes · {visibleEdges.length} edges
        </span>
      </div>

      {viewMode === "graph" ? (
        <div className="split-panel graph-split">
          <div className="glass-panel graph-canvas-wrap">
            {positioned.length === 0 ? (
              <div className="empty-inline tall">
                <strong>No matching nodes</strong>
                <p className="muted small">Clear the filter or enable External / Stdlib modules.</p>
              </div>
            ) : (
              <svg viewBox={`0 0 ${width} ${height}`} className="graph-svg">
                <defs>
                  <marker id="rx-arrow" viewBox="0 0 10 10" refX="18" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                    <path d="M 0 0 L 10 5 L 0 10 z" fill="var(--graph-edge)" />
                  </marker>
                  <marker id="rx-arrow-active" viewBox="0 0 10 10" refX="18" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                    <path d="M 0 0 L 10 5 L 0 10 z" fill="var(--indigo)" />
                  </marker>
                </defs>

                {visibleEdges.map((edge, idx) => {
                  const src = byId.get(edge.source_id);
                  const dst = byId.get(edge.target_id);
                  if (!src || !dst) return null;

                  const isHighlighted =
                    !selectedNodeId ||
                    edge.source_id === selectedNodeId ||
                    edge.target_id === selectedNodeId;
                  const isCycleEdge = src.inCycle && dst.inCycle;

                  if (edge.is_self_import) {
                    return (
                      <circle
                        key={`self-${edge.source_id}-${idx}`}
                        cx={src.x + 14}
                        cy={src.y - 14}
                        r={12}
                        fill="none"
                        stroke={isHighlighted ? "var(--amber)" : "var(--graph-edge)"}
                        strokeWidth={isHighlighted ? 2 : 1}
                        opacity={isHighlighted ? 0.95 : 0.25}
                      />
                    );
                  }

                  return (
                    <line
                      key={`${edge.source_id}-${edge.target_id}-${idx}`}
                      x1={src.x}
                      y1={src.y}
                      x2={dst.x}
                      y2={dst.y}
                      stroke={
                        selectedNodeId && isHighlighted
                          ? "var(--indigo)"
                          : isCycleEdge
                          ? "var(--danger)"
                          : "var(--graph-edge)"
                      }
                      strokeWidth={selectedNodeId && isHighlighted ? 2.2 : 1.2}
                      opacity={isHighlighted ? 0.8 : 0.14}
                      markerEnd={
                        selectedNodeId && isHighlighted
                          ? "url(#rx-arrow-active)"
                          : "url(#rx-arrow)"
                      }
                    />
                  );
                })}

                {positioned.map((node) => {
                  const dimmed = Boolean(selectedNodeId && !connectedToSelected.has(node.node_id));
                  const isSelected = node.node_id === selectedNodeId;
                  const fill = nodeColor(node);

                  return (
                    <g
                      key={node.node_id}
                      className="graph-node"
                      opacity={dimmed ? 0.22 : 1}
                      onClick={() => setSelectedNodeId(isSelected ? null : node.node_id)}
                    >
                      <title>{node.node_id}</title>
                      <circle
                        cx={node.x}
                        cy={node.y}
                        r={isSelected ? 12 : node.is_internal ? 9 : 7}
                        fill={fill}
                        stroke={isSelected ? "var(--text)" : "var(--bg)"}
                        strokeWidth={isSelected ? 2.5 : 1.8}
                      />
                      <text x={node.x} y={node.y + 22} textAnchor="middle" className="node-label">
                        {shortLabel(node.name)}
                      </text>
                    </g>
                  );
                })}
              </svg>
            )}
          </div>

          <aside className="glass-panel detail-pane">
            {!selectedNode ? (
              <div className="empty-inline tall">
                <strong>Node Inspector</strong>
                <p className="muted small">
                  Click any node in the graph to highlight incoming dependents, outgoing imports, and cycle membership.
                </p>
              </div>
            ) : (
              <div className="stack-md">
                <div className="between">
                  <span className="pill info">{selectedNode.dependency_kind}</span>
                  <button type="button" className="link-btn" onClick={() => setSelectedNodeId(null)}>
                    Clear
                  </button>
                </div>

                <div>
                  <h4 className="mono break">{selectedNode.name}</h4>
                  {selectedNode.file_path && (
                    <p className="muted mono small break">{selectedNode.file_path}</p>
                  )}
                </div>

                {(selectedNode.inCycle || selectedNode.isSelfImport) && (
                  <div className="row-wrap">
                    {selectedNode.inCycle && <span className="pill danger">In Cycle</span>}
                    {selectedNode.isSelfImport && <span className="pill warn">Self-Import</span>}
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
                  <h5>Depends On ({outgoing.length})</h5>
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
                  <h5>Imported By ({incoming.length})</h5>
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
              {visibleEdges.map((e, idx) => (
                <div key={`${e.source_id}-${e.target_id}-${idx}`} className="edge-row">
                  <span className="mono break">{e.source_id}</span>
                  <span className="edge-arrow">→</span>
                  <span className="mono break">{e.target_id}</span>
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
}

