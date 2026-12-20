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
  is_internal: boolean;
}

export interface GraphEdge {
  source_id: string;
  target_id: string;
  dependency_kind: string;
  is_self_import: boolean;
  imports?: Array<{ statement: string; start_line: number }>;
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

export interface GraphPayload {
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

async function requestJson<T>(path: string, options: RequestInit): Promise<T> {
  const res = await fetch(apiUrl(path), options);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `Request failed (${res.status})`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => requestJson<HealthPayload>("/health", {}),

  getLLMProviders: () => requestJson<LLMProvidersPayload>("/api/v1/llm/providers", {}),

  listRepositories: () =>
    requestJson<{ repositories: RepositoryRecord[] }>("/api/v1/repositories", {
      headers: buildHeaders(),
    }),

  submitRepository: (url: string) =>
    requestJson<{ repository: RepositoryRecord; job: JobRecord | null }>(
      "/api/v1/repositories",
      {
        method: "POST",
        headers: buildHeaders(),
        body: JSON.stringify({ url, auto_index: true }),
      }
    ),

  submitLocalRepository: (localPath: string, name?: string) =>
    requestJson<{ repository: RepositoryRecord; job: JobRecord | null }>(
      "/api/v1/repositories",
      {
        method: "POST",
        headers: buildHeaders(),
        body: JSON.stringify({ local_path: localPath, name, auto_index: true }),
      }
    ),

  deleteRepository: (repoId: string) =>
    requestJson<{ deleted: boolean }>(
      `/api/v1/repositories/${encodeURIComponent(repoId)}`,
      { method: "DELETE", headers: buildHeaders() }
    ),

  getJob: (jobId: string) =>
    requestJson<JobRecord>(`/api/v1/jobs/${encodeURIComponent(jobId)}`, {
      headers: buildHeaders(),
    }),

  getGraph: (repoId: string) =>
    requestJson<GraphPayload>(
      `/api/v1/repositories/${encodeURIComponent(repoId)}/graph`,
      { headers: buildHeaders() }
    ),

  search: (
    repoId: string,
    query: string,
    options: { mode: string; filePathPrefix?: string; kinds?: string[] }
  ) =>
    requestJson<SearchPayload>(
      `/api/v1/repositories/${encodeURIComponent(repoId)}/search`,
      {
        method: "POST",
        headers: buildHeaders(),
        body: JSON.stringify({
          query,
          mode: options.mode,
          top_k: 10,
          file_path_prefix: options.filePathPrefix || undefined,
          kinds: options.kinds && options.kinds.length > 0 ? options.kinds : undefined,
        }),
      }
    ),

  queryRag: (
    repoId: string,
    question: string,
    sessionId: string,
    llmSettings?: UserLLMSettings | null
  ) =>
    requestJson<RAGResponse>(
      `/api/v1/repositories/${encodeURIComponent(repoId)}/query`,
      {
        method: "POST",
        headers: buildHeaders(llmSettings),
        body: JSON.stringify({ question, session_id: sessionId }),
      }
    ),
};
