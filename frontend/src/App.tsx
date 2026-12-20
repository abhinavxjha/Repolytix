import React, { useEffect, useState } from "react";
import { api, GraphPayload, RAGResponse, RepositoryRecord, RetrievalHit } from "./api";

type Tab = "chat" | "search" | "graph";

export function App() {
  const [apiKey, setApiKey] = useState("");
  const [repoUrl, setRepoUrl] = useState("");
  const [repos, setRepos] = useState<RepositoryRecord[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("chat");
  const [statusMsg, setStatusMsg] = useState("");
  const [question, setQuestion] = useState("");
  const [ragReply, setRagReply] = useState<RAGResponse | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [hits, setHits] = useState<RetrievalHit[]>([]);
  const [graph, setGraph] = useState<GraphPayload | null>(null);

  async function refreshRepos() {
    try {
      const res = await api.listRepositories(apiKey);
      setRepos(res.repositories);
      if (!selectedId && res.repositories.length > 0) {
        setSelectedId(res.repositories[0].repository_id);
      }
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "Failed to load repositories");
    }
  }

  useEffect(() => {
    refreshRepos();
  }, []);

  async function pollJobUntilDone(jobId: string, repoId: string) {
    for (let attempt = 0; attempt < 120; attempt++) {
      await new Promise((resolve) => setTimeout(resolve, 1500));
      try {
        const job = await api.getJob(jobId, apiKey);
        if (job.status === "succeeded") {
          setStatusMsg("Indexing complete! Ready for search, graph, and AI chat.");
          await refreshRepos();
          setSelectedId(repoId);
          return;
        }
        if (job.status === "failed") {
          setStatusMsg(`Indexing failed: ${job.error || "Unknown error"}`);
          return;
        }
        setStatusMsg(`Indexing ${job.status}... (job ${jobId.slice(0, 8)})`);
      } catch (err) {
        setStatusMsg(err instanceof Error ? err.message : "Failed to poll indexing job");
        return;
      }
    }
  }

  async function handleSubmitRepo(e: React.FormEvent) {
    e.preventDefault();
    if (!repoUrl.trim()) return;
    try {
      setStatusMsg("Cloning and submitting repository...");
      const res = await api.submitRepository(repoUrl.trim(), apiKey);
      setRepoUrl("");
      setSelectedId(res.repository.repository_id);
      await refreshRepos();
      if (res.job) {
        setStatusMsg(`Indexing started (job ${res.job.job_id.slice(0, 8)})...`);
        void pollJobUntilDone(res.job.job_id, res.repository.repository_id);
      } else {
        setStatusMsg("Repository added.");
      }
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "Submission failed");
    }
  }

  async function handleAsk(e: React.FormEvent) {
    e.preventDefault();
    if (!selectedId || !question.trim()) return;
    try {
      setRagReply(await api.queryRag(selectedId, question.trim(), "web-session", apiKey));
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "Query failed");
    }
  }

  async function handleSearch(e: React.FormEvent) {
    e.preventDefault();
    if (!selectedId || !searchQuery.trim()) return;
    try {
      const res = await api.search(selectedId, searchQuery.trim(), "hybrid", apiKey);
      setHits([...res.hits, ...res.context_hits]);
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "Search failed");
    }
  }

  async function loadGraph() {
    if (!selectedId) return;
    try {
      setGraph(await api.getGraph(selectedId, apiKey));
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "Graph load failed");
    }
  }

  return (
    <div className="layout">
      <aside className="sidebar">
        <h1>Repolytix</h1>
        <div className="row">
          <input
            className="input grow"
            placeholder="Optional API Key"
            type="password"
            value={apiKey}
            onChange={(e) => setApiKey(e.target.value)}
          />
          <button className="btn" type="button" onClick={refreshRepos} title="Refresh repositories">
            ↻
          </button>
        </div>
        <form onSubmit={handleSubmitRepo} className="stack">
          <input
            className="input"
            placeholder="https://github.com/owner/repo"
            value={repoUrl}
            onChange={(e) => setRepoUrl(e.target.value)}
          />
          <button className="btn" type="submit">Add Repository</button>
        </form>
        <div className="repo-list">
          {repos.map((r) => (
            <button
              key={r.repository_id}
              className={`repo-item ${selectedId === r.repository_id ? "active" : ""}`}
              onClick={() => setSelectedId(r.repository_id)}
            >
              <strong>{r.name}</strong>
              <span>{r.indexed ? `${r.chunk_count} chunks · ${r.module_count} mods` : "Not indexed"}</span>
            </button>
          ))}
        </div>
      </aside>

      <main className="main">
        <header className="tabs">
          <button className={tab === "chat" ? "tab active" : "tab"} onClick={() => setTab("chat")}>
            AI Chat
          </button>
          <button className={tab === "search" ? "tab active" : "tab"} onClick={() => setTab("search")}>
            Code Search
          </button>
          <button
            className={tab === "graph" ? "tab active" : "tab"}
            onClick={() => {
              setTab("graph");
              loadGraph();
            }}
          >
            Dependencies
          </button>
        </header>

        {statusMsg && <div className="status">{statusMsg}</div>}

        {tab === "chat" && (
          <section className="panel">
            <form onSubmit={handleAsk} className="row">
              <input
                className="input grow"
                placeholder="Ask a question grounded in your codebase..."
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
              />
              <button className="btn" type="submit">Ask</button>
            </form>
            {ragReply && (
              <div className="card">
                <div className="badge-row">
                  <span className={ragReply.grounding.is_grounded ? "badge ok" : "badge warn"}>
                    {ragReply.grounding.is_grounded ? "Grounded" : "Check Citations"} (
                    {Math.round(ragReply.grounding.grounding_score * 100)}%)
                  </span>
                </div>
                <pre className="answer">{ragReply.answer}</pre>
                {ragReply.grounding.citations.length > 0 && (
                  <div className="citations">
                    {ragReply.grounding.citations.map((c) => (
                      <span key={c.raw_text} className={c.is_valid ? "cite ok" : "cite warn"}>
                        {c.raw_text}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            )}
          </section>
        )}

        {tab === "search" && (
          <section className="panel">
            <form onSubmit={handleSearch} className="row">
              <input
                className="input grow"
                placeholder="Hybrid search (symbols, keywords, natural language)..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
              />
              <button className="btn" type="submit">Search</button>
            </form>
            {hits.map((h) => (
              <div key={h.chunk_id} className="card">
                <div className="hit-header">
                  <strong>{h.qualified_name || h.file_path}</strong>
                  <span>
                    {h.file_path}:{h.start_line}-{h.end_line} · {h.retrieval_source}
                  </span>
                </div>
                <pre className="code">{h.content}</pre>
              </div>
            ))}
          </section>
        )}

        {tab === "graph" && (
          <section className="panel">
            {!graph ? (
              <p className="muted">Select an indexed repository to inspect dependencies.</p>
            ) : (
              <div className="card">
                <p>
                  <strong>{graph.graph.nodes.length}</strong> nodes ·{" "}
                  <strong>{graph.graph.edges.length}</strong> edges ·{" "}
                  <strong>{graph.cyclic_components.length}</strong> cycle(s) ·{" "}
                  <strong>{graph.self_imports.length}</strong> self-import(s)
                </p>
                {graph.graph.edges.slice(0, 100).map((e, idx) => (
                  <div key={`${e.source_id}-${e.target_id}-${idx}`} className="edge-row">
                    <span>{e.source_id}</span> → <span>{e.target_id}</span>{" "}
                    <em className="muted">({e.dependency_kind})</em>
                  </div>
                ))}
              </div>
            )}
          </section>
        )}
      </main>
    </div>
  );
}

