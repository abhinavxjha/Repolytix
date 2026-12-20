import { useMemo, useState } from "react";
import { GraphNode, GraphPayload } from "./api";

interface Props {
  data: GraphPayload;
}

interface PositionedNode extends GraphNode {
  x: number;
  y: number;
  inCycle: boolean;
  isSelfImport: boolean;
}

function nodeColor(node: PositionedNode): string {
  if (node.inCycle) return "#f85149";
  if (node.dependency_kind === "internal") return "#58a6ff";
  if (node.dependency_kind === "external") return "#a371f7";
  return "#3fb950";
}

function shortLabel(name: string): string {
  const parts = name.split(".");
  if (parts.length <= 2) return name;
  return `…${parts.slice(-2).join(".")}`;
}

export function DependencyGraphView({ data }: Props) {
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

  // Deterministic ring layout separating internal modules (inner ring) from external/stdlib (outer ring).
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
    <div className="graph-shell">
      <div className="toolbar">
        <div className="segmented">
          <button
            className={viewMode === "graph" ? "seg active" : "seg"}
            onClick={() => setViewMode("graph")}
          >
            Visual Map
          </button>
          <button
            className={viewMode === "edges" ? "seg active" : "seg"}
            onClick={() => setViewMode("edges")}
          >
            Edge List ({visibleEdges.length})
          </button>
        </div>

        <input
          className="input filter-input"
          placeholder="Filter modules..."
          value={filterText}
          onChange={(e) => setFilterText(e.target.value)}
        />

        <label className="chip-toggle">
          <input
            type="checkbox"
            checked={showExternal}
            onChange={(e) => setShowExternal(e.target.checked)}
          />
          External
        </label>
        <label className="chip-toggle">
          <input
            type="checkbox"
            checked={showStdlib}
            onChange={(e) => setShowStdlib(e.target.checked)}
          />
          Stdlib
        </label>
        <label className="chip-toggle">
          <input
            type="checkbox"
            checked={cyclesOnly}
            onChange={(e) => setCyclesOnly(e.target.checked)}
          />
          Cycles Only
        </label>
      </div>

      <div className="legend">
        <span><i className="dot" style={{ background: "#58a6ff" }} /> Internal</span>
        <span><i className="dot" style={{ background: "#f85149" }} /> In Cycle</span>
        <span><i className="dot" style={{ background: "#a371f7" }} /> External</span>
        <span><i className="dot" style={{ background: "#3fb950" }} /> Stdlib</span>
        <span className="muted right">
          Showing {visibleNodes.length} nodes · {visibleEdges.length} edges
        </span>
      </div>

      {viewMode === "graph" ? (
        <div className="graph-grid">
          <div className="svg-canvas">
            {positioned.length === 0 ? (
              <div className="empty-state">
                <strong>No matching nodes</strong>
                <p className="muted">Try clearing your filter or enabling Stdlib / External.</p>
              </div>
            ) : (
              <svg viewBox={`0 0 ${width} ${height}`} className="graph-svg">
                <defs>
                  <marker
                    id="arrow"
                    viewBox="0 0 10 10"
                    refX="18"
                    refY="5"
                    markerWidth="6"
                    markerHeight="6"
                    orient="auto-start-reverse"
                  >
                    <path d="M 0 0 L 10 5 L 0 10 z" fill="#4f6079" />
                  </marker>
                  <marker
                    id="arrow-active"
                    viewBox="0 0 10 10"
                    refX="18"
                    refY="5"
                    markerWidth="6"
                    markerHeight="6"
                    orient="auto-start-reverse"
                  >
                    <path d="M 0 0 L 10 5 L 0 10 z" fill="#58a6ff" />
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
                        stroke={isHighlighted ? "#d29922" : "#253041"}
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
                          ? "#58a6ff"
                          : isCycleEdge
                          ? "#f85149"
                          : "#38465a"
                      }
                      strokeWidth={selectedNodeId && isHighlighted ? 2.2 : 1.2}
                      opacity={isHighlighted ? 0.85 : 0.14}
                      markerEnd={
                        selectedNodeId && isHighlighted ? "url(#arrow-active)" : "url(#arrow)"
                      }
                    />
                  );
                })}

                {positioned.map((node) => {
                  const dimmed = selectedNodeId && !connectedToSelected.has(node.node_id);
                  const isSelected = node.node_id === selectedNodeId;
                  const fill = nodeColor(node);

                  return (
                    <g
                      key={node.node_id}
                      className="graph-node"
                      opacity={dimmed ? 0.25 : 1}
                      onClick={() =>
                        setSelectedNodeId(isSelected ? null : node.node_id)
                      }
                    >
                      <title>{node.node_id}</title>
                      <circle
                        cx={node.x}
                        cy={node.y}
                        r={isSelected ? 12 : node.is_internal ? 9 : 7}
                        fill={fill}
                        stroke={isSelected ? "#ffffff" : "#0b0f17"}
                        strokeWidth={isSelected ? 2.5 : 1.5}
                      />
                      <text
                        x={node.x}
                        y={node.y + 22}
                        textAnchor="middle"
                        className="node-label"
                      >
                        {shortLabel(node.name)}
                      </text>
                    </g>
                  );
                })}
              </svg>
            )}
          </div>

          <aside className="inspector-card">
            {!selectedNode ? (
              <div className="inspector-empty">
                <h4>Node Inspector</h4>
                <p className="muted">
                  Click any module node to inspect its incoming dependents, outgoing
                  imports, and cycle membership.
                </p>
              </div>
            ) : (
              <div>
                <div className="inspector-head">
                  <span
                    className="badge"
                    style={{ background: `${nodeColor(selectedNode)}22`, color: nodeColor(selectedNode) }}
                  >
                    {selectedNode.dependency_kind}
                  </span>
                  <button
                    className="link-btn"
                    onClick={() => setSelectedNodeId(null)}
                  >
                    Clear
                  </button>
                </div>
                <h4 className="mono break">{selectedNode.name}</h4>
                {selectedNode.file_path && (
                  <p className="muted mono break">{selectedNode.file_path}</p>
                )}
                <div className="pill-flags">
                  {selectedNode.inCycle && <span className="badge danger">In Cycle</span>}
                  {selectedNode.isSelfImport && <span className="badge warn">Self-Import</span>}
                </div>

                <div className="inspector-section">
                  <h5>Depends On ({outgoing.length})</h5>
                  {outgoing.length === 0 ? (
                    <span className="muted">None</span>
                  ) : (
                    outgoing.map((id) => (
                      <button
                        key={`out-${id}`}
                        className="dep-pill"
                        onClick={() => byId.has(id) && setSelectedNodeId(id)}
                      >
                        → {id}
                      </button>
                    ))
                  )}
                </div>

                <div className="inspector-section">
                  <h5>Imported By ({incoming.length})</h5>
                  {incoming.length === 0 ? (
                    <span className="muted">None</span>
                  ) : (
                    incoming.map((id) => (
                      <button
                        key={`in-${id}`}
                        className="dep-pill"
                        onClick={() => byId.has(id) && setSelectedNodeId(id)}
                      >
                        ← {id}
                      </button>
                    ))
                  )}
                </div>
              </div>
            )}
          </aside>
        </div>
      ) : (
        <div className="card">
          {visibleEdges.length === 0 ? (
            <p className="muted">No edges match the current filters.</p>
          ) : (
            <div className="edge-table">
              {visibleEdges.map((e, idx) => (
                <div key={`${e.source_id}-${e.target_id}-${idx}`} className="edge-row">
                  <span className="mono">{e.source_id}</span>
                  <span className="edge-arrow">→</span>
                  <span className="mono">{e.target_id}</span>
                  <span className="edge-kind">{e.dependency_kind}</span>
                  {e.is_self_import && <span className="badge warn">self</span>}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

