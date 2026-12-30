import { CycleExplorer } from "./CycleExplorer";
import { AnswerMarkdown } from "./AnswerMarkdown";
import { buildMarkdownReport, GraphPayload, parseRepositoryMeta, RepoInsights, RepositoryRecord } from "../api";
import { FileDownIcon, SparkleIcon } from "./Icons";

interface Props {
  inspect: (id: string) => void;
  repo: RepositoryRecord;
  graph: GraphPayload | null;
  insights: RepoInsights;
  onOpenCitation: (path: string, line?: number) => void;
  receivedAt?: number;
  aiSummary: string | null;
  generatingSummary: boolean;
  llmReady: boolean;
  onGenerateSummary: () => void;
}

export function ReportSummaryView({
  repo,
  inspect,
  graph,
  insights,
  aiSummary,
  receivedAt,
  onOpenCitation,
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
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function downloadPdf() {
    window.print();
  }

  return (
    <div className="stack-md">
      <div className="glass-panel between-wrap no-print">
        <div className="row-wrap">
          {!aiSummary && (
            <button
              type="button"
              className="subtle-btn"
              onClick={onGenerateSummary}
              disabled={generatingSummary}
              title={llmReady ? "Include a grounded AI summary in the report" : "Configure an LLM key first"}
            >
              <SparkleIcon size={14} />
              {generatingSummary ? "Generating…" : llmReady ? "Include AI Summary" : "Set up AI summary"}
            </button>
          )}
          <button type="button" className="subtle-btn" disabled={generatingSummary} onClick={downloadMarkdown}>
            <FileDownIcon size={14} />
            Export Markdown
          </button>
          <button type="button" className="primary-btn compact" disabled={generatingSummary} onClick={downloadPdf}>
            <FileDownIcon size={14} />
            Print / Save PDF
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
            <strong>{insights.healthScore === null ? "N/A" : insights.healthScore + "/100"}</strong>
            <span
              className={`pill ${
                insights.healthLabel === "Healthy"
                  ? "ok"
                  : insights.healthScore === null || insights.healthLabel === "Moderate"
                    ? "warn"
                    : "danger"
              }`}
            >
              {insights.healthLabel}
            </span>
            {insights.coveragePercent && <span className="muted small">{insights.coveragePercent} coverage</span>}
          </div>
        </header>

        <section className="report-kpi-grid">
          <div>
            <span className="muted small">Imports checked</span>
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
            <AnswerMarkdown
              key={receivedAt}
              streaming={generatingSummary && receivedAt === 0}
              receivedAt={receivedAt}
              text={aiSummary}
              nodes={insights.fileNodes}
              onOpen={onOpenCitation}
            />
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
            <CycleExplorer graph={graph} inspect={inspect} code={onOpenCitation} />
          </section>
        )}
      </article>
    </div>
  );
}
