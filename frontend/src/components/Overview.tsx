import { CycleExplorer } from "./CycleExplorer";
import { AnswerMarkdown } from "./AnswerMarkdown";
import {
  ArrowUpRight,
  Files,
  Box,
  Network,
  Activity,
  CircleAlert,
  GitMerge,
  Repeat2,
  ChevronRight,
  BookOpen,
} from "lucide-react";
import type { GraphPayload, RepoInsights } from "../api";

interface Props {
  graph: GraphPayload;
  info: RepoInsights;
  chunks: number;
  open: (view: "structure" | "graph" | "code" | "chat" | "report") => void;
  inspect: (node: string) => void;
  code: (path: string, line?: number) => void;
  receivedAt?: number;
  summary: string | null;
  generate: () => void;
  busy: boolean;
  ready: boolean;
}

export function Overview({
  graph,
  info,
  chunks,
  open,
  inspect,
  code,
  summary,
  receivedAt,
  generate,
  busy,
  ready,
}: Props) {
  const stats = graph.statistics;
  const scope = graph.coverage;
  const missing = graph.unresolved_imports ?? [];
  const cycles = graph.cyclic_components;
  const edges = [
    ["Internal", stats?.internal_edges ?? 0, "var(--blue)"],
    ["External", stats?.external_edges ?? 0, "var(--violet)"],
    ["Standard library", stats?.stdlib_edges ?? 0, "var(--success)"],
  ] as const;
  const count = graph.graph.edges.length;
  const metrics = [
    {
      title: scope ? "Files indexed" : "Files analyzed",
      value: scope?.indexed ?? stats?.analyzed_files ?? info.fileCount,
      meta: scope
        ? "of " + scope.files.length + " files · " + (scope.primary_language ?? "Text")
        : info.folderCount + " folders",
      Icon: Files,
      view: "structure",
    },
    {
      title: "Modules",
      value: info.internalNodes.length,
      meta: chunks.toLocaleString() + " indexed chunks",
      Icon: Box,
      view: "code",
    },
    {
      title: "Dependencies",
      value: count,
      meta: info.avgFanOut + " internal per module",
      Icon: Network,
      view: "graph",
    },
    {
      title: "Health score",
      value: info.healthScore === null ? "N/A" : info.healthScore + "/100",
      meta: info.healthLabel + (info.coveragePercent ? " · " + info.coveragePercent + " coverage" : ""),
      Icon: Activity,
      view: "report",
    },
  ] as const;
  return (
    <div className="digest">
      <div className="kpi-grid">
        {metrics.map(({ title, value, meta, Icon, view }) => (
          <button key={title} className="glass-panel kpi-tile" onClick={() => open(view)}>
            <span>
              <Icon size={16} />
              {title}
              <ArrowUpRight className="push-right" size={15} />
            </span>
            <strong>{value}</strong>
            <small>{meta}</small>
          </button>
        ))}
      </div>
      {scope && (
        <details className="glass-panel scope">
          <summary>
            Analysis coverage {info.coveragePercent} · {scope.analyzed} of {scope.source_count} source files
            checked for imports · {scope.files.length - scope.indexed} skipped during indexing
          </summary>
          <p>
            Search and Ask AI use indexed text. The graph uses detected static imports. Dynamic imports, aliases
            and build rules may be missed.
          </p>
          <p>{info.languages.map((l) => l.name + " (" + l.count + ")").join(" · ")}</p>
          {info.healthScore !== null && scope.analyzed < scope.source_count && (
            <p>The score reflects only the source files checked for imports.</p>
          )}
          {info.healthScore === null && (
            <p>
              {scope.source_count
                ? "Health is unavailable because no source files could be checked for imports."
                : "No source files were detected."}
            </p>
          )}
          {Object.entries(
            scope.files.reduce<Record<string, number>>((reasons, file) => {
              if (file.reason) reasons[file.reason] = (reasons[file.reason] ?? 0) + 1;
              return reasons;
            }, {}),
          ).map(([reason, n]) => (
            <span className="pill neutral" key={reason}>
              {reason} · {n}
            </span>
          ))}
          <p>
            {scope.excluded_directories} excluded directories · {scope.symlinks} skipped links.{" "}
            <button className="text-action" onClick={() => open("structure")}>
              Browse files and skip reasons
            </button>
          </p>
          {scope.manifests.map((m) => (
            <details key={m.path}>
              <summary>
                {m.path} · {m.count} packages detected
              </summary>
              <p>
                {m.packages.join(", ")}
                {m.count > m.packages.length && " …"}
              </p>
            </details>
          ))}
        </details>
      )}
      <div className="overview-columns">
        <section className="glass-panel">
          <div className="between-wrap">
            <h2>Key modules</h2>
            <button className="text-action" onClick={() => open("graph")}>
              View graph <ArrowUpRight size={15} />
            </button>
          </div>
          <p>
            {info.internalNodes.length
              ? "Choose a module to see what it imports and what depends on it."
              : "No dependencies mapped. Browse indexed files in Structure."}
          </p>
          <div className="module-rank rank-head">
            <span>Module</span>
            <span>Used by</span>
            <span>Imports</span>
          </div>
          {info.hotspots.slice(0, 6).map((item, i) => (
            <button
              key={item.nodeId}
              className="module-rank"
              onClick={() => inspect(item.nodeId)}
              style={{ animationDelay: i * 50 + "ms" }}
            >
              <code title={item.filePath ?? item.nodeId}>{item.nodeId}</code>
              <span>{item.incoming}</span>
              <span>{item.outgoing}</span>
              <ChevronRight size={15} />
            </button>
          ))}
        </section>
        <section className="glass-panel review">
          <h2>Dependency checks</h2>
          <p>Expand a check to see the affected code.</p>
          <details>
            <summary>
              <GitMerge size={16} />
              Circular groups <b>{cycles.length}</b>
            </summary>
            <CycleExplorer graph={graph} inspect={inspect} code={code} />
          </details>
          <details>
            <summary>
              <CircleAlert size={16} />
              Imports to review{" "}
              <b>{graph.unresolved_imports ? missing.length : (stats?.unresolved_imports ?? 0)}</b>
            </summary>
            <p>
              {missing.length
                ? "These include unresolved, dynamic or ambiguous imports. Select one to inspect the source."
                : "No unresolved import details available."}
            </p>
            <div className="review-scroll">
              {missing.map((m, i) => (
                <button className="issue" key={i} onClick={() => code(m.source_file, m.start_line)}>
                  <code>
                    {m.source_file}:{m.start_line}
                  </code>
                  <strong>{m.statement}</strong>
                  <small>{m.reason}</small>
                </button>
              ))}
            </div>
          </details>
          <details>
            <summary>
              <Repeat2 size={16} />
              Self-imports <b>{graph.self_imports.length}</b>
            </summary>
            {!graph.self_imports.length && <p>No module imports itself.</p>}
            {graph.self_imports.map((id) => (
              <button key={id} className="text-action mono" onClick={() => inspect(id)}>
                {id}
              </button>
            ))}
          </details>
          <div className="between">
            <h3>Dependency mix</h3>
            <small>{info.complexityLabel} complexity</small>
          </div>
          {count > 0 && (
            <div className="stacked-bar">
              {edges.map(([name, n, color]) => (
                <span key={name} style={{ flex: n, background: color }} />
              ))}
            </div>
          )}
          <div className="row-wrap">
            {edges.map(([name, n, color]) => (
              <small key={name}>
                <i className="legend-dot" style={{ background: color }} /> {name} · {n}
              </small>
            ))}
          </div>
        </section>
      </div>
      <section className="glass-panel">
        <div className="between-wrap">
          <div>
            <h2>Architecture summary</h2>
            <p>Identify entry points and trace how the main modules work together.</p>
          </div>
          <button className="primary-btn compact" onClick={generate} disabled={busy}>
            <BookOpen size={16} />
            {busy ? "Reading code…" : summary ? "Regenerate" : ready ? "Generate summary" : "Connect AI"}
          </button>
        </div>
        {summary && (
          <AnswerMarkdown
            key={receivedAt}
            streaming={busy && receivedAt === 0}
            receivedAt={receivedAt}
            text={summary}
            nodes={info.fileNodes}
            onOpen={code}
          />
        )}
      </section>
      <section className="glass-panel">
        <h2>Analysis scope</h2>
        <p>
          {info.languages.map((l) => l.name + " · " + l.count + " files (" + l.pct + "%)").join("  /  ")} ·{" "}
          {stats?.total_import_records ?? 0} imports inspected
        </p>
        <p>
          Health is a structural estimate. Circular groups, unresolved imports, self-imports and high average
          dependency counts lower the score.
        </p>
        <details>
          <summary>Analysis notes</summary>
          <ul className="insight-list">
            {info.insights.map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
        </details>
      </section>
    </div>
  );
}
