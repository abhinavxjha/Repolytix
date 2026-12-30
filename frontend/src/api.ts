import { sourceCoverage } from "./coverage";
import { cycleMarkdown } from "./cycles";
export interface RepositoryRecord {
  repository_id: string;
  tenant_id: string;
  name: string;
  source_url: string | null;
  local_path: string;
  created_at: string;
  indexed: boolean;
  chunk_count: number;
  module_count: number;
  last_indexed_at: string | null;
}

export interface HealthPayload {
  status: string;
  repositories: number;
  rag_enabled: boolean;
  default_llm_provider?: string | null;
  default_llm_model?: string | null;
  embedding_backend?: string | null;
  vector_store_backend?: string | null;
}

export interface LLMProviderInfo {
  id: string;
  label: string;
  default_model: string;
  key_prefix_hint: string;
  supports_custom_base_url: boolean;
  free_tier: boolean;
  rag_context_tokens: number;
}

export interface LLMProvidersPayload {
  default_configured: boolean;
  default_provider: string | null;
  default_model: string | null;
  providers: LLMProviderInfo[];
}

export interface UserLLMSettings {
  apiKey: string;
  provider: string; // "auto" or provider id
  model: string;
  baseUrl: string;
}

export interface JobRecord {
  progress?: string | null;
  job_id: string;
  repository_id: string;
  status: "queued" | "running" | "succeeded" | "failed";
  error: string | null;
}

export interface RetrievalHit {
  chunk_id: string;
  score: number;
  file_path: string;
  module_name: string | null;
  kind: string;
  start_line: number;
  end_line: number;
  qualified_name: string | null;
  content: string;
  semantic_score: number | null;
  keyword_score: number | null;
  retrieval_source: string;
  relation_reason: string | null;
}

export interface SearchPayload {
  hits: RetrievalHit[];
  context_hits: RetrievalHit[];
  expanded_terms: string[];
  statistics: {
    mode: string;
    primary_hits: number;
    related_symbol_hits: number;
    dependency_hits: number;
    elapsed_ms: number;
  };
}

export interface Citation {
  raw_text: string;
  file_path: string;
  start_line: number | null;
  end_line: number | null;
  is_valid: boolean;
  reason: string | null;
}

export interface RAGResponse {
  answer: string;
  refused: boolean;
  model_name: string;
  provider_name: string;
  key_source?: "user" | "default";
  elapsed_ms: number;
  grounding: {
    citations: Citation[];
    valid_citations: number;
    invalid_citations: number;
    grounding_score: number;
    is_grounded: boolean;
    warnings: string[];
  };
}

export interface GraphNode {
  node_id: string;
  name: string;
  file_path: string | null;
  dependency_kind: string;
  language?: string | null;
  is_internal: boolean;
}

export interface ImportedSymbolRecord {
  name: string;
  alias?: string | null;
}

export interface EdgeImportRecord {
  statement: string;
  start_line: number;
  end_line?: number;
  imported_symbols?: ImportedSymbolRecord[];
  relative_level?: number;
}

export interface GraphEdge {
  source_id: string;
  target_id: string;
  source_file?: string;
  target_file?: string | null;
  dependency_kind: string;
  resolution_status?: string;
  is_self_import: boolean;
  imports?: EdgeImportRecord[];
}

export interface GraphStatistics {
  analyzed_files: number;
  skipped_files: number;
  discovered_modules: number;
  graph_nodes: number;
  graph_edges: number;
  internal_edges: number;
  external_edges: number;
  stdlib_edges: number;
  total_import_records: number;
  internal_imports: number;
  external_imports: number;
  stdlib_imports: number;
  unresolved_imports: number;
  ambiguous_imports: number;
  dynamic_imports: number;
  cyclic_components: number;
  self_imports: number;
}

export interface InventoryFile {
  path: string;
  language: string;
  size: number;
  source: boolean;
  analyzed: boolean;
  indexed: boolean;
  reason?: string;
  redacted?: boolean;
}

export interface GraphPayload {
  coverage?: {
    files: InventoryFile[];
    analyzed: number;
    indexed: number;
    source_count: number;
    primary_language: string | null;
    languages: Record<string, number>;
    symlinks: number;
    excluded_directories: number;
    manifests: { path: string; packages: string[]; count: number }[];
  };
  unresolved_imports?: { source_file: string; start_line: number; statement: string; reason: string }[];
  repository_id: string;
  graph: {
    nodes: GraphNode[];
    edges: GraphEdge[];
  };
  cyclic_components: Array<{ nodes: string[]; edges: string[][] }>;
  self_imports: string[];
  statistics: GraphStatistics | null;
}

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/+$/, "");

export function detectProviderFromKey(apiKey: string): string | null {
  const cleaned = apiKey.trim();
  if (!cleaned) return null;
  if (cleaned.startsWith("AIza")) return "gemini";
  if (cleaned.startsWith("gsk_")) return "groq";
  if (cleaned.startsWith("sk-or-")) return "openrouter";
  if (cleaned.startsWith("sk-ant-")) return "anthropic";
  if (cleaned.startsWith("xai-")) return "xai";
  if (cleaned.startsWith("sk-proj-") || cleaned.startsWith("sk-svcacct-") || cleaned.startsWith("sk-")) {
    return "openai";
  }
  return null;
}

function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

function buildHeaders(llm?: UserLLMSettings | null): HeadersInit {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (llm?.apiKey?.trim()) {
    headers["X-LLM-API-Key"] = llm.apiKey.trim();
    if (llm.provider && llm.provider !== "auto") {
      headers["X-LLM-Provider"] = llm.provider.trim();
    }
    if (llm.model?.trim()) {
      headers["X-LLM-Model"] = llm.model.trim();
    }
    if (llm.baseUrl?.trim()) {
      headers["X-LLM-Base-URL"] = llm.baseUrl.trim();
    }
  }
  return headers;
}

export class TransientApiError extends Error {}

async function request(path: string, options: RequestInit): Promise<Response> {
  let res: Response;
  try {
    res = await fetch(apiUrl(path), {
      ...options,
      signal:
        options.signal ??
        AbortSignal.timeout(
          path === "/api/v1/repositories" && options.method === "POST"
            ? 330000
            : options.method === "POST"
              ? 180000
              : 20000,
        ),
    });
  } catch (e) {
    if (e instanceof DOMException && e.name === "TimeoutError") {
      throw new TransientApiError("Request timed out. Check Repositories before retrying an analysis.");
    }
    throw new TransientApiError("The analysis service did not respond. Please retry shortly.");
  }
  if (!res.ok) {
    if ([502, 503, 504].includes(res.status) && (!options.method || path === "/api/v1/repositories")) {
      throw new TransientApiError("The analysis service is temporarily unavailable.");
    }
    const body = await res.json().catch(() => null);
    const detail = body?.detail;
    if (Array.isArray(detail)) throw new Error(detail.map((item) => item.msg).join(" · "));
    if (typeof detail === "string") {
      // Older hosted APIs can return raw Git diagnostics during a rolling update.
      if (
        /terminal prompts disabled|could not read username|repository not found|authentication failed/i.test(
          detail,
        ) &&
        path === "/api/v1/repositories"
      ) {
        throw new Error(
          "GitHub could not grant public access. Check the URL. For private repositories, use Repolytix on your signed-in computer.",
        );
      }
      if (/^Cloning into/i.test(detail))
        throw new Error("Git could not clone this repository. Check the URL and retry.");
      throw new Error(detail);
    }
    throw new Error(
      res.status === 429
        ? "Too many requests. Try again in a minute."
        : res.status >= 500
          ? "Analysis service unavailable. Check the backend and try again."
          : `Request failed (${res.status})`,
    );
  }
  return res;
}

async function requestJson<T>(path: string, options: RequestInit): Promise<T> {
  const res = await request(path, options);
  try {
    return (await res.json()) as T;
  } catch {
    throw new Error("The API returned an unreadable response. Check the server URL and retry.");
  }
}

export const api = {
  health: () => requestJson<HealthPayload>("/health", {}),

  getLLMProviders: () => requestJson<LLMProvidersPayload>("/api/v1/llm/providers", {}),

  async listRepositories() {
    // A simple GET can wake a sleeping host before the browser sends a POST preflight.
    const load = (timeout: number) =>
      requestJson<{ repositories: RepositoryRecord[]; active_jobs?: JobRecord[] }>("/api/v1/repositories", {
        signal: AbortSignal.timeout(timeout),
      });
    const deadline = Date.now() + 90000;
    for (let attempt = 0; ; attempt++) {
      try {
        return await load(Math.max(1, Math.min(30000, deadline - Date.now())));
      } catch (error) {
        const delay = Math.min(8000, 1500 * 2 ** attempt);
        if (!(error instanceof TransientApiError) || !navigator.onLine || Date.now() + delay >= deadline)
          throw error;
        await new Promise((resolve) => setTimeout(resolve, delay));
      }
    }
  },

  submitRepository: (url: string) =>
    requestJson<{ repository: RepositoryRecord; job: JobRecord | null }>("/api/v1/repositories", {
      method: "POST",
      headers: buildHeaders(),
      body: JSON.stringify({ url, auto_index: true }),
    }),

  submitLocalRepository: (localPath: string, name?: string) =>
    requestJson<{ repository: RepositoryRecord; job: JobRecord | null }>("/api/v1/repositories", {
      method: "POST",
      headers: buildHeaders(),
      body: JSON.stringify({ local_path: localPath, name, auto_index: true }),
    }),

  deleteRepository: (repoId: string) =>
    requestJson<{ deleted: boolean }>(`/api/v1/repositories/${encodeURIComponent(repoId)}`, {
      method: "DELETE",
      headers: buildHeaders(),
    }),

  reindexRepository: (repoId: string, fullRebuild = false) =>
    requestJson<JobRecord>(`/api/v1/repositories/${encodeURIComponent(repoId)}/index`, {
      method: "POST",
      headers: buildHeaders(),
      body: JSON.stringify({ full_rebuild: fullRebuild }),
    }),

  getJob: (jobId: string) =>
    requestJson<JobRecord>(`/api/v1/jobs/${encodeURIComponent(jobId)}`, {
      headers: buildHeaders(),
    }),

  getGraph: (repoId: string) =>
    requestJson<GraphPayload>(`/api/v1/repositories/${encodeURIComponent(repoId)}/graph`, {
      headers: buildHeaders(),
    }),

  fileChunks: (repoId: string, path: string) =>
    requestJson<{ hits: RetrievalHit[] }>(
      `/api/v1/repositories/${encodeURIComponent(repoId)}/chunks?path=${encodeURIComponent(path)}`,
      { headers: buildHeaders() },
    ),

  search: (
    repoId: string,
    query: string,
    options: { mode: string; filePathPrefix?: string; kinds?: string[]; topK?: number },
  ) =>
    requestJson<SearchPayload>(`/api/v1/repositories/${encodeURIComponent(repoId)}/search`, {
      method: "POST",
      headers: buildHeaders(),
      body: JSON.stringify({
        query,
        mode: options.mode,
        top_k: options.topK ?? 12,
        file_path_prefix: options.filePathPrefix || undefined,
        kinds: options.kinds && options.kinds.length > 0 ? options.kinds : undefined,
      }),
    }),

  queryRag: async (
    repoId: string,
    question: string,
    sessionId: string,
    llmSettings: UserLLMSettings | null,
    onProgress: (answer: string) => void,
  ): Promise<RAGResponse> => {
    const res = await request(`/api/v1/repositories/${encodeURIComponent(repoId)}/query`, {
      method: "POST",
      headers: buildHeaders(llmSettings),
      body: JSON.stringify({ question, session_id: sessionId, stream: true }),
    });
    // An older backend can still return the complete JSON answer.
    if (res.headers.get("content-type")?.includes("application/json")) return res.json();
    if (!res.body) throw new Error("No response stream received.");
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    let pending = "",
      answer = "";
    // Show the first delta at once. Coalesce bursts so long Markdown answers
    // aren't parsed again for every token on high refresh-rate displays.
    let frame = 0,
      lastPaint = -Infinity;
    function publish(now: number) {
      if (now - lastPaint < 48) {
        frame = requestAnimationFrame(publish);
        return;
      }
      lastPaint = now;
      frame = 0;
      onProgress(answer);
    }
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) throw new Error("The answer was interrupted. Please retry.");
        const lines = (pending + value).split("\n");
        pending = lines.pop() ?? "";
        for (const line of lines) {
          if (!line.trim()) continue;
          const event = JSON.parse(line);
          if (event.type === "error") throw new Error(event.detail);
          if (event.type === "done" && typeof event.response?.answer === "string") return event.response;
          if (event.type !== "delta" || typeof event.text !== "string")
            throw new Error("Invalid response stream.");
          answer += event.text;
          if (!frame) frame = requestAnimationFrame(publish);
        }
      }
    } catch (error) {
      if (error instanceof SyntaxError || error instanceof TypeError || error instanceof DOMException)
        throw new Error("The response stream was interrupted. Please retry.");
      throw error;
    } finally {
      cancelAnimationFrame(frame);
      void reader.cancel().catch(() => {});
    }
  },
};

// ============================================================
// Client-side Repository Insights & Formatting Helpers
// ============================================================

export interface ParsedRepoMeta {
  owner: string | null;
  name: string;
  branch: string;
  displayUrl: string;
}

export function parseRepositoryMeta(repo: RepositoryRecord): ParsedRepoMeta {
  if (!repo.source_url) {
    return {
      owner: "local",
      name: repo.name,
      branch: "workspace",
      displayUrl: repo.local_path,
    };
  }
  try {
    const parsed = new URL(repo.source_url);
    const parts = parsed.pathname.split("/").filter(Boolean);
    const owner = parts[0] || null;
    const rawName = (parts[1] || repo.name).replace(/\.git$/i, "");
    const treeIdx = parts.indexOf("tree");
    const branch = treeIdx >= 0 && parts[treeIdx + 1] ? parts[treeIdx + 1] : "default";
    return {
      owner,
      name: rawName,
      branch,
      displayUrl: repo.source_url.replace(/\.git$/i, ""),
    };
  } catch {
    return {
      owner: null,
      name: repo.name,
      branch: "default",
      displayUrl: repo.source_url,
    };
  }
}

export interface ModuleHotspot {
  nodeId: string;
  filePath: string | null;
  incoming: number;
  outgoing: number;
  score: number;
  inCycle: boolean;
}

export interface RepoInsights {
  internalNodes: GraphNode[];
  externalNodes: GraphNode[];
  stdlibNodes: GraphNode[];
  fileCount: number;
  folderCount: number;
  languages: Array<{ name: string; count: number; pct: number }>;
  hotspots: ModuleHotspot[];
  fileNodes: GraphNode[];
  coveragePercent: string | null;
  healthScore: number | null;
  healthLabel: "Insufficient data" | "Healthy" | "Moderate" | "Needs Attention";
  complexityLabel: "Low" | "Moderate" | "High";
  avgFanOut: number;
  insights: string[];
}

function inferLanguage(node: GraphNode): string {
  if (node.language === "tsx" || node.language === "typescript") return "TypeScript";
  if (node.language === "javascript") return "JavaScript";
  if (node.language === "python") return "Python";
  if (node.language) return node.language;
  const p = node.file_path?.toLowerCase() || "";
  if (p.endsWith(".py") || p.endsWith(".pyi") || p.endsWith(".pyw")) return "Python";
  if (p.endsWith(".ts") || p.endsWith(".tsx")) return "TypeScript";
  if (p.endsWith(".js") || p.endsWith(".jsx")) return "JavaScript";
  if (p.endsWith(".go")) return "Go";
  if (p.endsWith(".rs")) return "Rust";
  if (p.endsWith(".java")) return "Java";
  return "Python";
}

export function computeRepoInsights(data: GraphPayload | null): RepoInsights {
  if (!data) {
    return {
      internalNodes: [],
      externalNodes: [],
      stdlibNodes: [],
      fileCount: 0,
      folderCount: 0,
      languages: [],
      hotspots: [],
      fileNodes: [],
      coveragePercent: null,
      healthScore: null,
      healthLabel: "Insufficient data",
      complexityLabel: "Low",
      avgFanOut: 0,
      insights: [],
    };
  }

  const internalNodes = data.graph.nodes.filter((n) => n.is_internal);
  const externalNodes = data.graph.nodes.filter((n) => n.dependency_kind === "external");
  const stdlibNodes = data.graph.nodes.filter((n) => n.dependency_kind === "standard_library");

  const files = new Set<string>();
  const folders = new Set<string>();
  const langCounts = new Map<string, number>();

  const coverage = data.coverage;
  const byPath = new Map(internalNodes.map((n) => [n.file_path, n]));
  const fileNodes =
    coverage?.files.map(
      (f) =>
        byPath.get(f.path) ?? {
          node_id: "file:" + f.path,
          file_path: f.path,
          name: f.path,
          language: f.language,
          is_internal: true,
          dependency_kind: f.indexed ? "Searchable" : "Metadata only",
        },
    ) ?? internalNodes;
  const inventory = new Map(coverage?.files.map((f) => [f.path, f]));
  for (const node of fileNodes) {
    if (node.file_path) {
      files.add(node.file_path);
      const segs = node.file_path.split("/").filter(Boolean);
      for (let i = 1; i < segs.length; i++) {
        folders.add(segs.slice(0, i).join("/"));
      }
    }
    if (!node.file_path) continue;
    const item = inventory.get(node.file_path);
    if (item && !item.source) continue;
    const lang = item?.language ?? inferLanguage(node);
    langCounts.set(lang, (langCounts.get(lang) || 0) + 1);
  }

  const langTotal = Math.max(
    Array.from(langCounts.values()).reduce((a, b) => a + b, 0),
    1,
  );
  const languages = Array.from(langCounts.entries())
    .sort((a, b) => b[1] - a[1])
    .map(([name, count]) => ({
      name,
      count,
      pct: Math.round((count / langTotal) * 100),
    }));

  const cycleSet = new Set<string>();
  for (const c of data.cyclic_components) {
    for (const id of c.nodes) cycleSet.add(id);
  }

  const incoming = new Map<string, number>();
  const outgoing = new Map<string, number>();
  for (const edge of data.graph.edges) {
    outgoing.set(edge.source_id, (outgoing.get(edge.source_id) || 0) + 1);
    incoming.set(edge.target_id, (incoming.get(edge.target_id) || 0) + 1);
  }

  const hotspots: ModuleHotspot[] = internalNodes
    .map((n) => {
      const inc = incoming.get(n.node_id) || 0;
      const out = outgoing.get(n.node_id) || 0;
      return {
        nodeId: n.node_id,
        filePath: n.file_path,
        incoming: inc,
        outgoing: out,
        score: inc * 1.4 + out,
        inCycle: cycleSet.has(n.node_id),
      };
    })
    .sort((a, b) => b.score - a.score || a.nodeId.localeCompare(b.nodeId))
    .slice(0, 8);

  const stats = data.statistics;
  const cycles = stats?.cyclic_components ?? data.cyclic_components.length;
  const unresolved = stats?.unresolved_imports ?? 0;
  const selfCount = stats?.self_imports ?? data.self_imports.length;
  const totalImports = Math.max(stats?.total_import_records ?? data.graph.edges.length, 1);
  const internalEdges = stats?.internal_edges ?? 0;
  const avgFanOut = internalNodes.length > 0 ? Number((internalEdges / internalNodes.length).toFixed(1)) : 0;

  // Deterministic structural health score (0-100).
  const cyclePenalty = Math.min(35, cycles * 12);
  const unresolvedPenalty = Math.min(30, Math.round((unresolved / totalImports) * 100));
  const selfPenalty = Math.min(15, selfCount * 5);
  const couplingPenalty = avgFanOut > 6 ? 12 : avgFanOut > 4 ? 6 : 0;
  const { checked, percentage: coveragePercent } = sourceCoverage(data, internalNodes.length);
  const healthScore =
    checked === 0 ? null : Math.max(15, 100 - cyclePenalty - unresolvedPenalty - selfPenalty - couplingPenalty);

  const healthLabel =
    healthScore === null
      ? "Insufficient data"
      : healthScore >= 80
        ? "Healthy"
        : healthScore >= 55
          ? "Moderate"
          : "Needs Attention";
  const complexityLabel =
    avgFanOut >= 4.5 || internalNodes.length >= 80
      ? "High"
      : avgFanOut >= 2 || internalNodes.length >= 25
        ? "Moderate"
        : "Low";

  const insights: string[] = [];
  if (coverage) {
    const detail =
      coverage.source_count === 0
        ? "No source files were detected."
        : !checked
          ? "No source files could be checked for imports."
          : "Health reflects only the " +
            checked +
            " of " +
            coverage.source_count +
            " source files checked for imports.";
    insights.push(coverage.indexed + " of " + coverage.files.length + " files indexed. " + detail);
  }
  if (hotspots.length > 0 && hotspots[0].score > 0) {
    insights.push(
      `Core hub module is ${hotspots[0].nodeId} (${hotspots[0].incoming} incoming, ${hotspots[0].outgoing} outgoing edges).`,
    );
  }
  if (cycles > 0) {
    insights.push(
      `${cycles} circular dependency group${cycles === 1 ? "" : "s"} detected. Review the example loops below to see which imports connect the modules.`,
    );
  } else if (healthScore !== null) {
    insights.push("No cycles found in detected internal imports.");
  }
  if (unresolved > 0) {
    insights.push(
      `${unresolved} import${unresolved === 1 ? "" : "s"} could not be resolved statically (missing local target, optional package, or dynamic import).`,
    );
  }
  if (externalNodes.length > 0) {
    insights.push(
      `Relies on ${externalNodes.length} external package${externalNodes.length === 1 ? "" : "s"} and ${stdlibNodes.length} standard-library module${stdlibNodes.length === 1 ? "" : "s"}.`,
    );
  }

  return {
    internalNodes,
    externalNodes,
    stdlibNodes,
    fileNodes,
    fileCount: files.size || stats?.analyzed_files || internalNodes.length,
    folderCount: folders.size,
    languages,
    hotspots,
    coveragePercent,
    healthScore,
    healthLabel,
    complexityLabel,
    avgFanOut,
    insights,
  };
}

export function buildMarkdownReport(
  repo: RepositoryRecord,
  graph: GraphPayload | null,
  insights: RepoInsights,
  aiSummary: string | null,
): string {
  const meta = parseRepositoryMeta(repo);
  const stats = graph?.statistics;
  const lines: string[] = [
    `# Repolytix Analysis Summary — ${meta.owner ? `${meta.owner}/` : ""}${meta.name}`,
    "",
    `- **Source:** ${meta.displayUrl}`,
    `- **Branch:** ${meta.branch}`,
    `- **Generated:** ${new Date().toISOString()}`,
    `- **Health Score:** ${insights.healthScore === null ? "N/A" : insights.healthScore + "/100"} (${insights.healthLabel})`,
    `- **Analysis coverage:** ${insights.coveragePercent ?? (graph?.coverage ? "No source files" : "Unknown")}`,
    `- **Structural Complexity:** ${insights.complexityLabel} (avg fan-out: ${insights.avgFanOut})`,
    "",
    "## Metrics",
    "",
    `- Internal modules: ${insights.internalNodes.length}`,
    ...(graph?.coverage
      ? [
          "- Primary language: " + (graph.coverage.primary_language ?? "Unknown"),
          "- Files indexed: " + graph.coverage.indexed + " of " + graph.coverage.files.length,
        ]
      : []),
    `- Files checked for imports: ${stats?.analyzed_files ?? insights.fileCount}`,
    `- Folders: ${insights.folderCount}`,
    `- Semantic chunks indexed: ${repo.chunk_count}`,
    `- Internal edges: ${stats?.internal_edges ?? 0}`,
    `- External packages: ${insights.externalNodes.length}`,
    `- Stdlib modules: ${insights.stdlibNodes.length}`,
    `- Circular dependency components: ${stats?.cyclic_components ?? 0}`,
    `- Self-imports: ${stats?.self_imports ?? 0}`,
    `- Unresolved imports: ${stats?.unresolved_imports ?? 0}`,
    "",
  ];

  if (aiSummary) {
    lines.push("## AI-Generated Summary", "", aiSummary, "");
  }

  if (insights.insights.length > 0) {
    lines.push("## Architectural Insights", "");
    for (const item of insights.insights) {
      lines.push(`- ${item}`);
    }
    lines.push("");
  }

  if (insights.hotspots.length > 0) {
    lines.push(
      "## Key Modules & Hotspots",
      "",
      "| Module | File | Incoming | Outgoing | Cycle |",
      "|---|---|---:|---:|---|",
    );
    for (const h of insights.hotspots) {
      lines.push(
        `| \`${h.nodeId}\` | \`${h.filePath || "—"}\` | ${h.incoming} | ${h.outgoing} | ${h.inCycle ? "Yes" : "No"} |`,
      );
    }
    lines.push("");
  }

  if (graph && graph.cyclic_components.length > 0) {
    lines.push(...cycleMarkdown(graph.cyclic_components));
  }

  return lines.join("\n");
}
