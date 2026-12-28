import { useEffect, useMemo, useState } from "react";
import { api, GraphPayload, RetrievalHit } from "../api";
import { ArrowRightIcon, SearchIcon } from "./Icons";

interface Props {
  repoId: string;
  data: GraphPayload;
  initialNodeId: string | null;
  onOpenCode: (filePath: string, line?: number, chunk?: string) => void;
  onAskRag: (prompt: string) => void;
}

export function RelationshipsView({ repoId, data, initialNodeId, onOpenCode, onAskRag }: Props) {
  const internalNodes = useMemo(
    () => data.graph.nodes.filter((n) => n.is_internal).sort((a, b) => a.node_id.localeCompare(b.node_id)),
    [data.graph.nodes],
  );

  const [selectedId, setSelectedId] = useState<string | null>(initialNodeId || internalNodes[0]?.node_id || null);
  const [symbolError, setSymbolError] = useState("");
  const [filter, setFilter] = useState("");
  const [symbols, setSymbols] = useState<RetrievalHit[]>([]);
  const [loadingSymbols, setLoadingSymbols] = useState(false);

  useEffect(() => {
    if (initialNodeId) setSelectedId(initialNodeId);
    else if (!selectedId && internalNodes[0]) setSelectedId(internalNodes[0].node_id);
  }, [initialNodeId, internalNodes]);

  const selectedNode = useMemo(
    () => internalNodes.find((n) => n.node_id === selectedId) || null,
    [internalNodes, selectedId],
  );

  useEffect(() => {
    setSymbolError("");
    setSymbols([]);
    if (!selectedNode?.file_path) {
      setLoadingSymbols(false);
      setSymbols([]);
      return;
    }
    let cancelled = false;
    setLoadingSymbols(true);
    api
      .fileChunks(repoId, selectedNode.file_path)
      .then(({ hits }) => {
        if (!cancelled) setSymbols(hits.filter((hit) => ["class", "method", "function"].includes(hit.kind)));
      })
      .catch((error) => {
        if (!cancelled) setSymbolError(error.message);
      })
      .finally(() => {
        if (!cancelled) setLoadingSymbols(false);
      });
    return () => {
      cancelled = true;
    };
  }, [repoId, selectedNode?.file_path, selectedNode?.name]);

  const filteredModules = useMemo(() => {
    const q = filter.trim().toLowerCase();
    if (!q) return internalNodes;
    return internalNodes.filter(
      (n) => n.node_id.toLowerCase().includes(q) || (n.file_path || "").toLowerCase().includes(q),
    );
  }, [internalNodes, filter]);

  const outgoingEdges = useMemo(
    () => (selectedId ? data.graph.edges.filter((e) => e.source_id === selectedId) : []),
    [data.graph.edges, selectedId],
  );
  const incomingEdges = useMemo(
    () => (selectedId ? data.graph.edges.filter((e) => e.target_id === selectedId) : []),
    [data.graph.edges, selectedId],
  );

  return (
    <div className="split-panel">
      <div className="glass-panel">
        <div className="panel-toolbar">
          <div className="search-inline grow">
            <SearchIcon size={14} />
            <input
              placeholder="Filter by module or file…"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
            />
          </div>
        </div>
        <div className="tree-scroll">
          {filteredModules.length === 0 ? (
            <div className="empty-inline">
              <strong>No modules match</strong>
            </div>
          ) : (
            filteredModules.map((mod) => (
              <button
                key={mod.node_id}
                type="button"
                className={`module-list-row ${mod.node_id === selectedId ? "selected" : ""}`}
                onClick={() => setSelectedId(mod.node_id)}
              >
                <span className="mono break">{mod.node_id}</span>
                {mod.file_path && <span className="muted small mono break">{mod.file_path}</span>}
              </button>
            ))
          )}
        </div>
      </div>

      <div className="stack-md">
        {!selectedNode ? (
          <div className="glass-panel empty-inline tall">
            <strong>Select a module</strong>
            <p className="muted small">View its classes, functions, imports, and dependents.</p>
          </div>
        ) : (
          <>
            <div className="glass-panel between-wrap" key={selectedNode.node_id}>
              <div>
                <span className="field-label">Selected Module</span>
                <h3 className="mono break">{selectedNode.node_id}</h3>
                {selectedNode.file_path && <p className="muted mono small break">{selectedNode.file_path}</p>}
              </div>
              <div className="row-wrap">
                {selectedNode.file_path && (
                  <button type="button" className="subtle-btn" onClick={() => onOpenCode(selectedNode.file_path!)}>
                    View Code
                  </button>
                )}
                <button
                  type="button"
                  className="primary-btn compact"
                  onClick={() =>
                    onAskRag(
                      `Explain the responsibilities, key classes/functions, and dependencies of ${selectedNode.file_path || selectedNode.node_id}.`,
                    )
                  }
                >
                  Explain with AI
                </button>
              </div>
            </div>

            <div className="glass-panel stack-sm">
              <div className="between">
                <h4>Definitions ({symbols.length})</h4>
                {loadingSymbols && <span className="muted small">Scanning indexed chunks…</span>}
              </div>
              {symbols.length === 0 ? (
                <p className="muted small">
                  {loadingSymbols
                    ? "Loading indexed functions, classes, and methods..."
                    : symbolError || "No indexed functions, classes or methods in this file."}
                </p>
              ) : (
                <div className="symbol-grid">
                  {symbols.map((sym) => (
                    <button
                      key={sym.chunk_id}
                      type="button"
                      className="symbol-card"
                      onClick={() => onOpenCode(sym.file_path, sym.start_line, sym.chunk_id)}
                    >
                      <div className="between">
                        <span className="pill info">{sym.kind}</span>
                        <span className="muted mono small">
                          L{sym.start_line}–{sym.end_line}
                        </span>
                      </div>
                      <strong className="mono break">{sym.qualified_name || sym.file_path}</strong>
                    </button>
                  ))}
                </div>
              )}
            </div>

            <div className="two-col-grid">
              <div className="glass-panel stack-sm">
                <h4>Imports / Depends On ({outgoingEdges.length})</h4>
                {outgoingEdges.length === 0 ? (
                  <p className="muted small">No outgoing dependencies.</p>
                ) : (
                  <div className="stack-xs">
                    {outgoingEdges.map((edge, idx) => (
                      <div key={`o-${edge.target_id}-${idx}`} className="rel-edge-card">
                        <div className="between-wrap">
                          {edge.dependency_kind === "internal" ? (
                            <button
                              type="button"
                              className="link-btn mono break"
                              onClick={() => {
                                setFilter("");
                                setSelectedId(edge.target_id);
                              }}
                            >
                              <ArrowRightIcon size={13} /> {edge.target_id}
                            </button>
                          ) : (
                            <span className="mono break">{edge.target_id}</span>
                          )}
                          <span className="pill neutral">{edge.dependency_kind}</span>
                        </div>
                        {edge.imports && edge.imports.length > 0 && (
                          <div className="mono small muted rel-stmts">
                            {edge.imports.map((imp, i) => (
                              <div key={i}>
                                L{imp.start_line}: {imp.statement}
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="glass-panel stack-sm">
                <h4>Imported By ({incomingEdges.length})</h4>
                {incomingEdges.length === 0 ? (
                  <p className="muted small">No internal modules import this file.</p>
                ) : (
                  <div className="stack-xs">
                    {incomingEdges.map((edge, idx) => (
                      <div key={`i-${edge.source_id}-${idx}`} className="rel-edge-card">
                        <div className="between-wrap">
                          <button
                            type="button"
                            className="link-btn mono break"
                            onClick={() => {
                              setFilter("");
                              setSelectedId(edge.source_id);
                            }}
                          >
                            ← {edge.source_id}
                          </button>
                          {edge.source_file && <span className="muted mono small">{edge.source_file}</span>}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
