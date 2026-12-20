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
  start_line: number;
  end_line: number;
  qualified_name: string | null;
  content: string;
  retrieval_source: string;
  relation_reason: string | null;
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
  grounding: {
    citations: Citation[];
    grounding_score: number;
    is_grounded: boolean;
    warnings: string[];
  };
}

export interface GraphPayload {
  repository_id: string;
  graph: {
    nodes: Array<{ node_id: string; name: string; dependency_kind: string; is_internal: boolean }>;
    edges: Array<{ source_id: string; target_id: string; dependency_kind: string; is_self_import: boolean }>;
  };
  cyclic_components: Array<{ nodes: string[]; edges: string[][] }>;
  self_imports: string[];
}

function buildHeaders(apiKey?: string): HeadersInit {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (apiKey?.trim()) {
    headers["X-API-Key"] = apiKey.trim();
  }
  return headers;
}

async function requestJson<T>(url: string, options: RequestInit): Promise<T> {
  const res = await fetch(url, options);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `Request failed (${res.status})`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  listRepositories: (apiKey?: string) =>
    requestJson<{ repositories: RepositoryRecord[] }>("/api/v1/repositories", {
      headers: buildHeaders(apiKey),
    }),

  submitRepository: (url: string, apiKey?: string) =>
    requestJson<{ repository: RepositoryRecord; job: JobRecord | null }>(
      "/api/v1/repositories",
      {
        method: "POST",
        headers: buildHeaders(apiKey),
        body: JSON.stringify({ url, auto_index: true }),
      }
    ),

  getJob: (jobId: string, apiKey?: string) =>
    requestJson<JobRecord>(`/api/v1/jobs/${encodeURIComponent(jobId)}`, {
      headers: buildHeaders(apiKey),
    }),

  getGraph: (repoId: string, apiKey?: string) =>
    requestJson<GraphPayload>(`/api/v1/repositories/${encodeURIComponent(repoId)}/graph`, {
      headers: buildHeaders(apiKey),
    }),

  search: (repoId: string, query: string, mode = "hybrid", apiKey?: string) =>
    requestJson<{ hits: RetrievalHit[]; context_hits: RetrievalHit[] }>(
      `/api/v1/repositories/${encodeURIComponent(repoId)}/search`,
      {
        method: "POST",
        headers: buildHeaders(apiKey),
        body: JSON.stringify({ query, mode, top_k: 8 }),
      }
    ),

  queryRag: (repoId: string, question: string, sessionId: string, apiKey?: string) =>
    requestJson<RAGResponse>(`/api/v1/repositories/${encodeURIComponent(repoId)}/query`, {
      method: "POST",
      headers: buildHeaders(apiKey),
      body: JSON.stringify({ question, session_id: sessionId }),
    }),
};

