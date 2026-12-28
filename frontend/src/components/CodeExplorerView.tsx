import { SourceLines } from "./SourceLines";
import React, { useEffect, useState } from "react";
import { api, RetrievalHit, SearchPayload } from "../api";
import { CheckIcon, CopyIcon, SearchIcon } from "./Icons";

interface Props {
  repoId: string;
  initialPathPrefix: string;
  targetLine?: number;
  targetChunk?: string;
  onNotify: (kind: "info" | "ok" | "error", text: string) => void;
  onAskRag: (prompt: string) => void;
}

export function CodeExplorerView({
  repoId,
  initialPathPrefix,
  targetLine,
  targetChunk,
  onNotify,
  onAskRag,
}: Props) {
  const [query, setQuery] = useState("");
  const [fileHits, setFileHits] = useState<RetrievalHit[] | null>(null);
  const request = React.useRef(0);
  const [mode, setMode] = useState<"hybrid" | "semantic" | "keyword">("hybrid");
  const [pathPrefix, setPathPrefix] = useState(initialPathPrefix);
  const [kindFilter, setKindFilter] = useState("");
  const [searching, setSearching] = useState(false);
  const [result, setResult] = useState<SearchPayload | null>(null);
  const [selectedHit, setSelectedHit] = useState<RetrievalHit | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  useEffect(() => {
    if (!initialPathPrefix)
      return () => {
        request.current++;
      };
    const id = ++request.current;
    setSearching(true);
    api
      .fileChunks(repoId, initialPathPrefix)
      .then(({ hits }) => {
        if (id !== request.current) return;
        setFileHits(hits);
        const match =
          hits.find((hit) => hit.chunk_id === targetChunk) ??
          hits
            .filter((hit) => targetLine && hit.start_line <= targetLine && hit.end_line >= targetLine)
            .sort((a, b) => a.end_line - a.start_line - (b.end_line - b.start_line))[0];
        if (targetLine && !match)
          onNotify("info", "That line is outside the indexed chunks. Showing the file index.");
        setSelectedHit(match ?? hits[0] ?? null);
      })
      .catch((error) => {
        if (id === request.current) onNotify("error", error.message);
      })
      .finally(() => {
        if (id === request.current) setSearching(false);
      });
    return () => {
      request.current++;
    };
  }, [initialPathPrefix, repoId, targetLine, targetChunk]);

  useEffect(() => {
    if (!fileHits || !selectedHit) return;
    const row = document.querySelector<HTMLElement>(".hit-list-row.selected");
    const list = row?.parentElement;
    if (row && list) list.scrollTop += row.getBoundingClientRect().top - list.getBoundingClientRect().top - 12;
    const cited = document.querySelector<HTMLElement>(".code-line.cited");
    if (cited?.parentElement) cited.parentElement.scrollTop = cited.offsetTop - cited.parentElement.offsetTop - 48;
  }, [fileHits, selectedHit]);

  async function runSearch(
    q: string,
    searchMode: "hybrid" | "semantic" | "keyword",
    prefix: string,
    kind: string,
  ) {
    if (!q.trim() || searching) return;
    const id = ++request.current;
    setFileHits(null);
    setResult(null);
    setSelectedHit(null);
    setSearching(true);
    try {
      const res = await api.search(repoId, q.trim(), {
        mode: searchMode,
        filePathPrefix: prefix.trim(),
        kinds: kind ? [kind] : [],
      });
      if (id !== request.current) return;
      setResult(res);
      const first = res.hits[0] || res.context_hits[0] || null;
      setSelectedHit(first);
    } catch (err) {
      if (id === request.current) onNotify("error", err instanceof Error ? err.message : "Search failed");
    } finally {
      if (id === request.current) setSearching(false);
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

  const allHits =
    fileHits ??
    (result ? [...new Map([...result.hits, ...result.context_hits].map((h) => [h.chunk_id, h])).values()] : []);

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
                aria-pressed={mode === m}
                onClick={() => setMode(m)}
              >
                {m}
              </button>
            ))}
          </div>
          <button type="submit" className="primary-btn compact" disabled={searching || !query.trim()}>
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
          <select className="field-input small" value={kindFilter} onChange={(e) => setKindFilter(e.target.value)}>
            <option value="">All symbol kinds</option>
            <option value="function">Function</option>
            <option value="method">Method</option>
            <option value="class">Class</option>
            <option value="module_header">Module header</option>
            <option value="module_code">Module code</option>
            <option value="class_summary">Class summary</option>
          </select>
        </div>
        <p key={mode} className="search-description muted small">
          {
            {
              hybrid: "Hybrid combines keyword matches with similarity scores.",
              keyword: "Keyword matches names and text in indexed code.",
              semantic:
                "Semantic ranks code by vector similarity. Results depend on the configured embedding model.",
            }[mode]
          }
        </p>
      </form>

      {searching ? (
        <div role="status" className="glass-panel empty-inline">
          Loading code…
        </div>
      ) : !result && !fileHits ? (
        <div className="glass-panel empty-inline tall">
          <SearchIcon size={22} />
          <strong>Search the repository</strong>
          <p className="muted small">Try a function name, an error message, or a question about the code.</p>
        </div>
      ) : allHits.length === 0 ? (
        <div className="glass-panel empty-inline tall">
          <strong>No matching code chunks</strong>
          <p className="muted small">Try broadening your query or clearing the path prefix filter.</p>
        </div>
      ) : (
        <>
          {!result ? (
            <div className="muted small break">
              {allHits.length} indexed chunks in {initialPathPrefix}
            </div>
          ) : (
            <div className="muted small row-wrap">
              <span>
                {result.statistics.primary_hits} primary · {result.statistics.dependency_hits} dependency ·{" "}
                {Math.round(result.statistics.elapsed_ms)}ms
              </span>
              {result.expanded_terms.length > 0 && (
                <span className="mono">Expanded: {result.expanded_terms.slice(0, 6).join(", ")}</span>
              )}
            </div>
          )}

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
                    {result && <span className="score-tag mono">{hit.score.toFixed(3)}</span>}
                  </div>
                  <strong className="mono break">{hit.qualified_name || hit.file_path}</strong>
                  <span className="muted small mono break">
                    {hit.file_path}:{hit.start_line}-{hit.end_line}
                  </span>
                  {hit.relation_reason && <span className="pill context">{hit.relation_reason}</span>}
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
                            `Explain ${selectedHit.qualified_name || selectedHit.file_path} at ${selectedHit.file_path}:${selectedHit.start_line}-${selectedHit.end_line}.`,
                          )
                        }
                      >
                        Ask AI
                      </button>
                    </div>
                  </div>

                  <SourceLines
                    key={selectedHit.chunk_id}
                    hit={selectedHit}
                    line={fileHits ? targetLine : undefined}
                  />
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
