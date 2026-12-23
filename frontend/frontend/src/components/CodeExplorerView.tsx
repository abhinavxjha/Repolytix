import React, { useEffect, useState } from "react";
import { api, RetrievalHit, SearchPayload } from "../api";
import { CheckIcon, CopyIcon, SearchIcon } from "./Icons";

interface Props {
  repoId: string;
  initialPathPrefix: string;
  onNotify: (kind: "info" | "ok" | "error", text: string) => void;
  onAskRag: (prompt: string) => void;
}

export function CodeExplorerView({ repoId, initialPathPrefix, onNotify, onAskRag }: Props) {
  const [query, setQuery] = useState(initialPathPrefix ? initialPathPrefix.split("/").pop()?.replace(/\.\w+$/, "") || "" : "");
  const [mode, setMode] = useState<"hybrid" | "semantic" | "keyword">("hybrid");
  const [pathPrefix, setPathPrefix] = useState(initialPathPrefix);
  const [kindFilter, setKindFilter] = useState("");
  const [searching, setSearching] = useState(false);
  const [result, setResult] = useState<SearchPayload | null>(null);
  const [selectedHit, setSelectedHit] = useState<RetrievalHit | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  useEffect(() => {
    setPathPrefix(initialPathPrefix);
    if (initialPathPrefix) {
      const seed = initialPathPrefix.split("/").pop()?.replace(/\.\w+$/, "") || initialPathPrefix;
      setQuery(seed);
      void runSearch(seed, "keyword", initialPathPrefix, "");
    }
  }, [initialPathPrefix, repoId]);

  async function runSearch(
    q: string,
    searchMode: "hybrid" | "semantic" | "keyword",
    prefix: string,
    kind: string
  ) {
    if (!q.trim()) return;
    setSearching(true);
    try {
      const res = await api.search(repoId, q.trim(), {
        mode: searchMode,
        filePathPrefix: prefix.trim(),
        kinds: kind ? [kind] : [],
      });
      setResult(res);
      const first = res.hits[0] || res.context_hits[0] || null;
      setSelectedHit(first);
    } catch (err) {
      onNotify("error", err instanceof Error ? err.message : "Search failed");
    } finally {
      setSearching(false);
    }
  }

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    void runSearch(query, mode, pathPrefix, kindFilter);
  }

  async function copyCode(hit: RetrievalHit) {
    try {
      await navigator.clipboard.writeText(hit.content);
      setCopiedId(hit.chunk_id);
      setTimeout(() => setCopiedId(null), 1500);
    } catch {
      onNotify("error", "Clipboard access denied");
    }
  }

  const allHits = result ? [...result.hits, ...result.context_hits] : [];

  return (
    <div className="stack-md">
      <form className="glass-panel search-form" onSubmit={handleSubmit}>
        <div className="search-primary-row">
          <div className="search-inline grow large">
            <SearchIcon size={16} />
            <input
              placeholder="Search functions, classes, modules, or concepts..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>
          <div className="segmented">
            {(["hybrid", "semantic", "keyword"] as const).map((m) => (
              <button
                key={m}
                type="button"
                className={mode === m ? "seg active" : "seg"}
                onClick={() => setMode(m)}
              >
                {m}
              </button>
            ))}
          </div>
          <button
            type="submit"
            className="primary-btn compact"
            disabled={searching || !query.trim()}
          >
            {searching ? "Searching…" : "Search"}
          </button>
        </div>

        <div className="search-filter-row">
          <input
            className="field-input small grow mono"
            placeholder="Filter by file path prefix (e.g. app/api/)"
            value={pathPrefix}
            onChange={(e) => setPathPrefix(e.target.value)}
          />
          <select
            className="field-input small"
            value={kindFilter}
            onChange={(e) => setKindFilter(e.target.value)}
          >
            <option value="">All symbol kinds</option>
            <option value="function">Function</option>
            <option value="method">Method</option>
            <option value="class">Class</option>
            <option value="module">Module</option>
            <option value="file">File</option>
          </select>
        </div>
      </form>

      {!result ? (
        <div className="glass-panel empty-inline tall">
          <SearchIcon size={22} />
          <strong>Navigate code &amp; inspect symbols</strong>
          <p className="muted small">
            Combine semantic vectors with BM25 precision. Click any result to inspect its source lines, metadata, and dependencies.
          </p>
        </div>
      ) : allHits.length === 0 ? (
        <div className="glass-panel empty-inline tall">
          <strong>No matching code chunks</strong>
          <p className="muted small">Try broadening your query or clearing the path prefix filter.</p>
        </div>
      ) : (
        <>
          <div className="muted small row-wrap">
            <span>
              {result.statistics.primary_hits} primary · {result.statistics.dependency_hits} dependency ·{" "}
              {Math.round(result.statistics.elapsed_ms)}ms
            </span>
            {result.expanded_terms.length > 0 && (
              <span className="mono">Expanded: {result.expanded_terms.slice(0, 6).join(", ")}</span>
            )}
          </div>

          <div className="split-panel code-split">
            <div className="glass-panel tree-scroll hit-list-panel">
              {allHits.map((hit) => (
                <button
                  key={hit.chunk_id}
                  type="button"
                  className={`hit-list-row ${selectedHit?.chunk_id === hit.chunk_id ? "selected" : ""}`}
                  onClick={() => setSelectedHit(hit)}
                >
                  <div className="between">
                    <span className="pill info">{hit.kind}</span>
                    <span className="score-tag mono">{hit.score.toFixed(3)}</span>
                  </div>
                  <strong className="mono break">{hit.qualified_name || hit.file_path}</strong>
                  <span className="muted small mono break">
                    {hit.file_path}:{hit.start_line}-{hit.end_line}
                  </span>
                  {hit.relation_reason && (
                    <span className="pill context">{hit.relation_reason}</span>
                  )}
                </button>
              ))}
            </div>

            <div className="glass-panel code-detail-panel">
              {!selectedHit ? (
                <div className="empty-inline tall">
                  <strong>Select a symbol</strong>
                </div>
              ) : (
                <div className="stack-md">
                  <div className="between-wrap">
                    <div className="stack-xs">
                      <div className="row-wrap">
                        <span className="pill info">{selectedHit.kind}</span>
                        <span className="pill neutral">{selectedHit.retrieval_source}</span>
                        {selectedHit.module_name && (
                          <span className="muted small mono">{selectedHit.module_name}</span>
                        )}
                      </div>
                      <h3 className="mono break">{selectedHit.qualified_name || selectedHit.file_path}</h3>
                      <span className="muted small mono">
                        {selectedHit.file_path}:{selectedHit.start_line}-{selectedHit.end_line}
                      </span>
                    </div>

                    <div className="row-wrap">
                      <button
                        type="button"
                        className="subtle-btn small"
                        onClick={() => void copyCode(selectedHit)}
                      >
                        {copiedId === selectedHit.chunk_id ? (
                          <>
                            <CheckIcon size={13} /> Copied
                          </>
                        ) : (
                          <>
                            <CopyIcon size={13} /> Copy
                          </>
                        )}
                      </button>
                      <button
                        type="button"
                        className="primary-btn compact"
                        onClick={() =>
                          onAskRag(
                            `Explain ${selectedHit.qualified_name || selectedHit.file_path} at ${selectedHit.file_path}:${selectedHit.start_line}-${selectedHit.end_line}.`
                          )
                        }
                      >
                        Ask RAG
                      </button>
                    </div>
                  </div>

                  <pre className="code-viewer mono">
                    {selectedHit.content.split("\n").map((line, i) => (
                      <div key={i} className="code-line">
                        <span className="line-no">{selectedHit.start_line + i}</span>
                        <span>{line}</span>
                      </div>
                    ))}
                  </pre>

                  {(selectedHit.semantic_score !== null || selectedHit.keyword_score !== null) && (
                    <div className="row-wrap muted small mono">
                      <span>Combined: {selectedHit.score.toFixed(4)}</span>
                      {selectedHit.semantic_score !== null && (
                        <span>Semantic: {selectedHit.semantic_score.toFixed(4)}</span>
                      )}
                      {selectedHit.keyword_score !== null && (
                        <span>BM25: {selectedHit.keyword_score.toFixed(4)}</span>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  );
}

