import {
  buildMarkdownReport,
  GraphPayload,
  parseRepositoryMeta,
  RepoInsights,
  RepositoryRecord,
} from "../api";
import { FileDownIcon, SparkleIcon } from "./Icons";

interface Props {
  repo: RepositoryRecord;
  graph: GraphPayload | null;
  insights: RepoInsights;
  aiSummary: string | null;
  generatingSummary: boolean;
  llmReady: boolean;
  onGenerateSummary: () => void;
}

export function ReportSummaryView({
  repo,
  graph,
  insights,
  aiSummary,
  generatingSummary,
  llmReady,
  onGenerateSummary,
}: Props) {
  const meta = parseRepositoryMeta(repo);
  const stats = graph?.statistics;

  function downloadMarkdown() {
    const content = buildMarkdownReport(repo, graph, insights, aiSummary);
    const blob = new Blob([content], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${meta.name}-repolytix-summary.md`;
    a.click();
    URL.revokeObjectURL(url);
  }

  function downloadPdf() {
    window.print();
  }

  return (
    <div className="stack-md">
      <div className="glass-panel between-wrap no-print">
        <div>
          <h3>Downloadable Summary Report</h3>
          <p className="muted small">
            Export a clean PDF (via print preview) or Markdown summary containing repository metrics, health indicators, dependency hotspots, and optional AI synthesis.
          </p>
        </div>
        <div className="row-wrap">
          {!aiSummary && (
            <button
              type="button"
              className="subtle-btn"
              onClick={onGenerateSummary}
              disabled={generatingSummary || !llmReady}
              title={llmReady ? "Include a grounded AI summary in the report" : "Configure an LLM key first"}
            >
              <SparkleIcon size={14} />
              {generatingSummary ? "Generating…" : "Include AI Summary"}
            </button>
          )}
          <button type="button" className="subtle-btn" onClick={downloadMarkdown}>
            <FileDownIcon size={14} />
            Export Markdown
          </button>
          <button type="button" className="primary-btn compact" onClick={downloadPdf}>
            <FileDownIcon size={14} />
            Download PDF Summary
          </button>
        </div>
      </div>

      {/* Printable report document surface */}
      <article className="glass-panel report-sheet">
        <header className="report-header">
          <div>
            <span className="field-label">Repolytix Repository Summary</span>
            <h2>
              {meta.owner ? `${meta.owner} / ` : ""}
              {meta.name}
            </h2>
            <p className="muted mono small break">{meta.displayUrl}</p>
          </div>
          <div className="report-score-box">
            <span className="muted small">Health Score</span>
            <strong>{insights.healthScore}/100</strong>
            <span
              className={`pill ${
                insights.healthLabel === "Healthy"
                  ? "ok"
                  : insights.healthLabel === "Moderate"
                  ? "warn"
                  : "danger"
              }`}
            >
              {insights.healthLabel}
            </span>
          </div>
        </header>

        <section className="report-kpi-grid">
          <div>
            <span className="muted small">Files Analyzed</span>
            <strong>{stats?.analyzed_files ?? insights.fileCount}</strong>
          </div>
          <div>
            <span className="muted small">Folders</span>
            <strong>{insights.folderCount}</strong>
          </div>
          <div>
            <span className="muted small">Internal Modules</span>
            <strong>{insights.internalNodes.length}</strong>
          </div>
          <div>
            <span className="muted small">Indexed Chunks</span>
            <strong>{repo.chunk_count}</strong>
          </div>
          <div>
            <span className="muted small">Internal Edges</span>
            <strong>{stats?.internal_edges ?? 0}</strong>
          </div>
          <div>
            <span className="muted small">Complexity</span>
            <strong>{insights.complexityLabel}</strong>
          </div>
        </section>

        {aiSummary && (
          <section className="report-section">
            <h4>AI-Generated Architectural Summary</h4>
            <pre className="chat-text">{aiSummary}</pre>
          </section>
        )}

        <section className="report-section">
          <h4>Architectural Insights</h4>
          <ul className="insight-list">
            {insights.insights.map((item, i) => (
              <li key={i}>{item}</li>
            ))}
          </ul>
        </section>

        {insights.hotspots.length > 0 && (
          <section className="report-section">
            <h4>Key Modules &amp; Hotspots</h4>
            <div className="table-wrap">
              <table className="report-table">
                <thead>
                  <tr>
                    <th>Module</th>
                    <th>File Path</th>
                    <th>In</th>
                    <th>Out</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {insights.hotspots.map((h) => (
                    <tr key={h.nodeId}>
                      <td className="mono">{h.nodeId}</td>
                      <td className="mono muted">{h.filePath || "—"}</td>
                      <td>{h.incoming}</td>
                      <td>{h.outgoing}</td>
                      <td>{h.inCycle ? "In Cycle" : "OK"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {graph && graph.cyclic_components.length > 0 && (
          <section className="report-section">
            <h4>Circular Dependencies</h4>
            <div className="stack-xs">
              {graph.cyclic_components.map((cycle, idx) => (
                <div key={idx} className="cycle-banner mono small">
                  {cycle.nodes.join(" ⇄ ")}
                </div>
              ))}
            </div>
          </section>
        )}
      </article>
    </div>
  );
}

