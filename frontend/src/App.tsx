import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  api,
  detectProviderFromKey,
  GraphPayload,
  HealthPayload,
  LLMProviderInfo,
  LLMProvidersPayload,
  RAGResponse,
  RepositoryRecord,
  RetrievalHit,
  SearchPayload,
  UserLLMSettings,
} from "./api";
import { CosmicBackground } from "./CosmicBackground";
import { DependencyGraphView } from "./DependencyGraphView";

type Tab = "overview" | "chat" | "search" | "graph";
type AddMode = "github" | "local";
type Screen = "hero" | "workspace";

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  response?: RAGResponse;
}

const LLM_STORAGE_KEY = "repolytix_user_llm";

const EMPTY_LLM_SETTINGS: UserLLMSettings = {
  apiKey: "",
  provider: "auto",
  model: "",
  baseUrl: "",
};

const FALLBACK_PROVIDERS: LLMProviderInfo[] = [
  { id: "gemini", label: "Google Gemini", default_model: "gemini-2.5-flash", key_prefix_hint: "AIza...", supports_custom_base_url: false, free_tier: true, rag_context_tokens: 8000 },
  { id: "groq", label: "Groq", default_model: "openai/gpt-oss-120b", key_prefix_hint: "gsk_...", supports_custom_base_url: false, free_tier: true, rag_context_tokens: 2200 },
  { id: "openrouter", label: "OpenRouter", default_model: "openrouter/free", key_prefix_hint: "sk-or-...", supports_custom_base_url: false, free_tier: true, rag_context_tokens: 3000 },
  { id: "openai", label: "OpenAI", default_model: "gpt-4o-mini", key_prefix_hint: "sk-proj-... / sk-...", supports_custom_base_url: true, free_tier: false, rag_context_tokens: 4500 },
  { id: "anthropic", label: "Anthropic (Claude)", default_model: "claude-3-5-haiku-latest", key_prefix_hint: "sk-ant-...", supports_custom_base_url: false, free_tier: false, rag_context_tokens: 6000 },
  { id: "deepseek", label: "DeepSeek", default_model: "deepseek-chat", key_prefix_hint: "sk-...", supports_custom_base_url: false, free_tier: false, rag_context_tokens: 4500 },
  { id: "mistral", label: "Mistral AI", default_model: "mistral-small-latest", key_prefix_hint: "", supports_custom_base_url: false, free_tier: false, rag_context_tokens: 4000 },
  { id: "together", label: "Together AI", default_model: "meta-llama/Llama-3.3-70B-Instruct-Turbo", key_prefix_hint: "", supports_custom_base_url: false, free_tier: false, rag_context_tokens: 3500 },
  { id: "xai", label: "xAI (Grok)", default_model: "grok-2-latest", key_prefix_hint: "xai-...", supports_custom_base_url: false, free_tier: false, rag_context_tokens: 4500 },
  { id: "openai-compatible", label: "Custom OpenAI-Compatible", default_model: "gpt-4o-mini", key_prefix_hint: "", supports_custom_base_url: true, free_tier: false, rag_context_tokens: 3500 },
];

function loadSavedLLMSettings(): UserLLMSettings {
  try {
    const raw = sessionStorage.getItem(LLM_STORAGE_KEY);
    if (!raw) return { ...EMPTY_LLM_SETTINGS };
    const parsed = JSON.parse(raw) as Partial<UserLLMSettings>;
    return {
      apiKey: typeof parsed.apiKey === "string" ? parsed.apiKey : "",
      provider: typeof parsed.provider === "string" && parsed.provider ? parsed.provider : "auto",
      model: typeof parsed.model === "string" ? parsed.model : "",
      baseUrl: typeof parsed.baseUrl === "string" ? parsed.baseUrl : "",
    };
  } catch {
    return { ...EMPTY_LLM_SETTINGS };
  }
}

function saveLLMSettings(settings: UserLLMSettings): void {
  try {
    if (!settings.apiKey.trim()) {
      sessionStorage.removeItem(LLM_STORAGE_KEY);
      return;
    }
    sessionStorage.setItem(LLM_STORAGE_KEY, JSON.stringify(settings));
  } catch {
    // Ignore storage errors (private browsing, etc.).
  }
}

const STARTER_PROMPTS = [
  "Summarize the architecture and main entry point of this repository.",
  "Where are errors and exceptions handled?",
  "How do the core modules depend on each other?",
  "Are there any circular dependencies or risky hotspots?",
];

function BrandGlyph({ size = 58 }: { size?: number }) {
  const id = `brandGrad-${size}`;
  return (
    <svg
      viewBox="0 0 96 64"
      width={size}
      height={Math.round(size * 0.67)}
      fill="none"
      className="brand-glyph"
      aria-hidden="true"
    >
      <defs>
        <linearGradient id={id} x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#38bdf8" />
          <stop offset="50%" stopColor="#8b5cf6" />
          <stop offset="100%" stopColor="#e879f9" />
        </linearGradient>
      </defs>
      <path
        d="M28 16L10 32L28 48M68 16L86 32L68 48M54 10L42 54"
        stroke={`url(#${id})`}
        strokeWidth="7.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function App() {
  const [screen, setScreen] = useState<Screen>("hero");
  const [llmSettings, setLlmSettings] = useState<UserLLMSettings>(() => loadSavedLLMSettings());
  const [llmDraft, setLlmDraft] = useState<UserLLMSettings>(() => loadSavedLLMSettings());
  const [showLlmModal, setShowLlmModal] = useState(false);
  const [showRawKey, setShowRawKey] = useState(false);
  const [llmCatalog, setLlmCatalog] = useState<LLMProvidersPayload | null>(null);

  const [health, setHealth] = useState<HealthPayload | null>(null);
  const [repos, setRepos] = useState<RepositoryRecord[]>([]);
  const [repoFilter, setRepoFilter] = useState("");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("overview");

  const [addMode, setAddMode] = useState<AddMode>("github");
  const [repoInput, setRepoInput] = useState("");
  const [repoName, setRepoName] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const [toast, setToast] = useState<{ kind: "info" | "ok" | "error"; text: string } | null>(null);
  const [indexingRepoIds, setIndexingRepoIds] = useState<Record<string, string>>({});

  // Chat state (per repository)
  const [chatByRepo, setChatByRepo] = useState<Record<string, ChatMessage[]>>({});
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const chatEndRef = useRef<HTMLDivElement | null>(null);

  // Search state
  const [searchQuery, setSearchQuery] = useState("");
  const [searchMode, setSearchMode] = useState<"hybrid" | "semantic" | "keyword">("hybrid");
  const [pathPrefix, setPathPrefix] = useState("");
  const [kindFilter, setKindFilter] = useState("");
  const [searching, setSearching] = useState(false);
  const [searchResult, setSearchResult] = useState<SearchPayload | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  // Graph cache per repository
  const [graphByRepo, setGraphByRepo] = useState<Record<string, GraphPayload>>({});
  const [loadingGraph, setLoadingGraph] = useState(false);

  const selectedRepo = useMemo(
    () => repos.find((r) => r.repository_id === selectedId) || null,
    [repos, selectedId]
  );

  const filteredRepos = useMemo(() => {
    const q = repoFilter.trim().toLowerCase();
    if (!q) return repos;
    return repos.filter(
      (r) =>
        r.name.toLowerCase().includes(q) ||
        (r.source_url || r.local_path).toLowerCase().includes(q)
    );
  }, [repos, repoFilter]);

  const activeGraph = selectedId ? graphByRepo[selectedId] || null : null;
  const activeMessages = selectedId ? chatByRepo[selectedId] || [] : [];

  const providers = llmCatalog?.providers?.length ? llmCatalog.providers : FALLBACK_PROVIDERS;
  const detectedDraftProvider = detectProviderFromKey(llmDraft.apiKey);
  const effectiveDraftProviderId =
    llmDraft.provider !== "auto" ? llmDraft.provider : detectedDraftProvider;
  const effectiveDraftProvider = providers.find((p) => p.id === effectiveDraftProviderId) || null;
  const hasUserKey = Boolean(llmSettings.apiKey.trim());
  const activeUserProviderId = hasUserKey
    ? llmSettings.provider !== "auto"
      ? llmSettings.provider
      : detectProviderFromKey(llmSettings.apiKey)
    : null;
  const activeUserProvider = providers.find((p) => p.id === activeUserProviderId) || null;
  const defaultConfigured = Boolean(llmCatalog?.default_configured ?? health?.rag_enabled);
  const defaultProviderLabel =
    llmCatalog?.default_provider || health?.default_llm_provider || null;
  const defaultModelLabel = llmCatalog?.default_model || health?.default_llm_model || null;

  const activeLlmLabel = hasUserKey
    ? `Your Key: ${activeUserProvider?.id || (llmSettings.baseUrl ? "custom" : "auto")}${
        llmSettings.model.trim() ? ` · ${llmSettings.model.trim()}` : activeUserProvider ? ` · ${activeUserProvider.default_model}` : ""
      }`
    : defaultConfigured
    ? `Default: ${defaultProviderLabel || "server"}${defaultModelLabel ? ` · ${defaultModelLabel}` : ""}`
    : "No LLM Key";

  const llmReady = hasUserKey || defaultConfigured;

  function openLlmModal() {
    setLlmDraft({ ...llmSettings });
    setShowRawKey(false);
    setShowLlmModal(true);
  }

  function applyLlmSettings(e: React.FormEvent) {
    e.preventDefault();
    const cleaned: UserLLMSettings = {
      apiKey: llmDraft.apiKey.trim(),
      provider: llmDraft.provider || "auto",
      model: llmDraft.model.trim(),
      baseUrl: llmDraft.baseUrl.trim(),
    };
    if (cleaned.apiKey && cleaned.provider === "auto" && !detectProviderFromKey(cleaned.apiKey) && !cleaned.baseUrl) {
      notify("error", "Could not detect provider from that key. Pick a provider manually.");
      return;
    }
    setLlmSettings(cleaned);
    saveLLMSettings(cleaned);
    setShowLlmModal(false);
    notify(
      "ok",
      cleaned.apiKey
        ? "Using your own LLM API key for RAG Chat (kept only in this browser tab)."
        : defaultConfigured
        ? "Switched back to the server's default LLM."
        : "Cleared custom LLM API key."
    );
  }

  function resetLlmToDefault() {
    setLlmDraft({ ...EMPTY_LLM_SETTINGS });
    setLlmSettings({ ...EMPTY_LLM_SETTINGS });
    saveLLMSettings(EMPTY_LLM_SETTINGS);
    setShowLlmModal(false);
    notify("info", defaultConfigured ? "Using server default LLM." : "Cleared custom LLM API key.");
  }

  function notify(kind: "info" | "ok" | "error", text: string) {
    setToast({ kind, text });
  }

  async function refreshHealth() {
    try {
      const [h, catalog] = await Promise.all([
        api.health(),
        api.getLLMProviders().catch(() => null),
      ]);
      setHealth(h);
      if (catalog) setLlmCatalog(catalog);
    } catch {
      setHealth(null);
    }
  }

  async function refreshRepos() {
    try {
      const res = await api.listRepositories();
      setRepos(res.repositories);
      if (!selectedId && res.repositories.length > 0) {
        setSelectedId(res.repositories[0].repository_id);
      } else if (
        selectedId &&
        !res.repositories.some((r) => r.repository_id === selectedId)
      ) {
        setSelectedId(res.repositories[0]?.repository_id || null);
      }
    } catch (err) {
      notify("error", err instanceof Error ? err.message : "Failed to load repositories");
    }
  }

  async function loadGraph(repoId: string, force = false) {
    if (!force && graphByRepo[repoId]) return;
    setLoadingGraph(true);
    try {
      const payload = await api.getGraph(repoId);
      setGraphByRepo((prev) => ({ ...prev, [repoId]: payload }));
    } catch (err) {
      notify("error", err instanceof Error ? err.message : "Failed to load dependency graph");
    } finally {
      setLoadingGraph(false);
    }
  }

  useEffect(() => {
    void refreshHealth();
    void refreshRepos();
  }, []);

  useEffect(() => {
    if (screen === "workspace" && selectedRepo?.indexed && (tab === "overview" || tab === "graph")) {
      void loadGraph(selectedRepo.repository_id);
    }
  }, [screen, selectedRepo?.repository_id, selectedRepo?.indexed, tab]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeMessages.length, asking]);

  async function pollJobUntilDone(jobId: string, repoId: string) {
    setIndexingRepoIds((prev) => ({ ...prev, [repoId]: jobId }));
    for (let attempt = 0; attempt < 160; attempt++) {
      await new Promise((resolve) => setTimeout(resolve, 1200));
      try {
        const job = await api.getJob(jobId);
        if (job.status === "succeeded") {
          setIndexingRepoIds((prev) => {
            const copy = { ...prev };
            delete copy[repoId];
            return copy;
          });
          notify("ok", "Repository indexed successfully — ready to explore!");
          await refreshRepos();
          await loadGraph(repoId, true);
          return;
        }
        if (job.status === "failed") {
          setIndexingRepoIds((prev) => {
            const copy = { ...prev };
            delete copy[repoId];
            return copy;
          });
          notify("error", `Indexing failed: ${job.error || "Unknown error"}`);
          return;
        }
      } catch (err) {
        notify("error", err instanceof Error ? err.message : "Lost connection while polling job");
        break;
      }
    }
    setIndexingRepoIds((prev) => {
      const copy = { ...prev };
      delete copy[repoId];
      return copy;
    });
  }

  async function handleSubmitRepo(e: React.FormEvent) {
    e.preventDefault();
    if (!repoInput.trim() || submitting) return;
    setSubmitting(true);
    try {
      notify(
        "info",
        addMode === "github" ? "Cloning repository from GitHub..." : "Registering local repository..."
      );
      const res =
        addMode === "github"
          ? await api.submitRepository(repoInput.trim())
          : await api.submitLocalRepository(repoInput.trim(), repoName.trim() || undefined);

      setRepoInput("");
      setRepoName("");
      setSelectedId(res.repository.repository_id);
      setTab("overview");
      setScreen("workspace");
      await refreshRepos();
      await refreshHealth();

      if (res.job) {
        notify("info", `Indexing in progress (job ${res.job.job_id.slice(0, 8)})...`);
        void pollJobUntilDone(res.job.job_id, res.repository.repository_id);
      } else {
        notify("ok", "Repository added.");
      }
    } catch (err) {
      notify("error", err instanceof Error ? err.message : "Submission failed");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleDeleteRepo(repo: RepositoryRecord, e: React.MouseEvent) {
    e.stopPropagation();
    if (!window.confirm(`Remove "${repo.name}" from Repolytix?`)) return;
    try {
      await api.deleteRepository(repo.repository_id);
      setGraphByRepo((prev) => {
        const copy = { ...prev };
        delete copy[repo.repository_id];
        return copy;
      });
      setChatByRepo((prev) => {
        const copy = { ...prev };
        delete copy[repo.repository_id];
        return copy;
      });
      notify("ok", `Removed "${repo.name}".`);
      await refreshRepos();
      await refreshHealth();
    } catch (err) {
      notify("error", err instanceof Error ? err.message : "Delete failed");
    }
  }

  async function sendQuestion(text: string) {
    if (!selectedId || !text.trim() || asking) return;
    const clean = text.trim();
    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: "user",
      content: clean,
    };
    setQuestion("");
    setChatByRepo((prev) => ({
      ...prev,
      [selectedId]: [...(prev[selectedId] || []), userMsg],
    }));
    setAsking(true);

    try {
      const resp = await api.queryRag(selectedId, clean, `web-${selectedId}`, llmSettings);
      const botMsg: ChatMessage = {
        id: `a-${Date.now()}`,
        role: "assistant",
        content: resp.answer,
        response: resp,
      };
      setChatByRepo((prev) => ({
        ...prev,
        [selectedId]: [...(prev[selectedId] || []), botMsg],
      }));
    } catch (err) {
      const errText = err instanceof Error ? err.message : "Query failed";
      notify("error", errText);
      setChatByRepo((prev) => ({
        ...prev,
        [selectedId]: [
          ...(prev[selectedId] || []),
          { id: `e-${Date.now()}`, role: "assistant", content: `Error: ${errText}` },
        ],
      }));
    } finally {
      setAsking(false);
    }
  }

  async function handleSearch(e: React.FormEvent) {
    e.preventDefault();
    if (!selectedId || !searchQuery.trim() || searching) return;
    setSearching(true);
    try {
      const res = await api.search(
        selectedId,
        searchQuery.trim(),
        {
          mode: searchMode,
          filePathPrefix: pathPrefix.trim(),
          kinds: kindFilter ? [kindFilter] : [],
        }
      );
      setSearchResult(res);
    } catch (err) {
      notify("error", err instanceof Error ? err.message : "Search failed");
    } finally {
      setSearching(false);
    }
  }

  async function copyCode(hit: RetrievalHit) {
    try {
      await navigator.clipboard.writeText(hit.content);
      setCopiedId(hit.chunk_id);
      setTimeout(() => setCopiedId(null), 1500);
    } catch {
      notify("error", "Clipboard access denied");
    }
  }

  function openFeature(targetTab: Tab) {
    setTab(targetTab);
    setScreen("workspace");
  }

  const stats = activeGraph?.statistics || null;
  const totalTypedEdges = stats
    ? stats.internal_edges + stats.stdlib_edges + stats.external_edges
    : 0;

  const llmModal = showLlmModal ? (
    <div className="modal-backdrop" onClick={() => setShowLlmModal(false)}>
      <form
        className="llm-modal"
        onClick={(e) => e.stopPropagation()}
        onSubmit={applyLlmSettings}
      >
        <div className="llm-modal-head">
          <div>
            <h3>LLM Provider Settings</h3>
            <p className="muted small">
              Use the site&apos;s default model or paste your own API key from any supported provider.
            </p>
          </div>
          <button
            type="button"
            className="btn ghost icon-btn"
            onClick={() => setShowLlmModal(false)}
            aria-label="Close"
          >
            ×
          </button>
        </div>

        <div className={`llm-status-banner ${llmReady ? "ok" : "warn"}`}>
          <span className="status-dot online" style={{ opacity: llmReady ? 1 : 0.4 }} />
          <div>
            <strong>{activeLlmLabel}</strong>
            <div className="muted small">
              {hasUserKey
                ? "Your key overrides the default for your RAG Chat requests only."
                : defaultConfigured
                ? "Leave API Key empty to keep using the website's default LLM."
                : "No default key is configured on the server. Paste your own free key (Gemini, Groq, or OpenRouter) to chat."}
            </div>
          </div>
        </div>

        <label className="field-group">
          <span className="field-label">Your LLM API Key (optional)</span>
          <div className="row">
            <input
              className="input grow mono"
              type={showRawKey ? "text" : "password"}
              placeholder="Paste AIza..., gsk_..., sk-or-..., sk-ant-..., sk-..."
              value={llmDraft.apiKey}
              onChange={(e) => setLlmDraft((d) => ({ ...d, apiKey: e.target.value }))}
              autoComplete="off"
              spellCheck={false}
            />
            <button
              type="button"
              className="btn ghost small-btn"
              onClick={() => setShowRawKey((v) => !v)}
            >
              {showRawKey ? "Hide" : "Show"}
            </button>
          </div>
          {llmDraft.apiKey.trim() && llmDraft.provider === "auto" && (
            <span className={`detect-note ${detectedDraftProvider ? "ok" : "warn"}`}>
              {detectedDraftProvider
                ? `Auto-detected: ${effectiveDraftProvider?.label || detectedDraftProvider} (RAG budget: ${effectiveDraftProvider?.rag_context_tokens ?? "auto"} tokens)`
                : "Prefix not recognized — select a provider below (e.g. Mistral, Together, or Custom OpenAI-Compatible)."}
            </span>
          )}
        </label>

        <div className="llm-grid">
          <label className="field-group">
            <span className="field-label">Provider</span>
            <select
              className="input"
              value={llmDraft.provider}
              onChange={(e) => setLlmDraft((d) => ({ ...d, provider: e.target.value }))}
            >
              <option value="auto">Auto-detect from key</option>
              {providers.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}{p.free_tier ? " (Free Tier)" : ""}
                </option>
              ))}
            </select>
          </label>

          <label className="field-group">
            <span className="field-label">Model Override (optional)</span>
            <input
              className="input mono"
              type="text"
              placeholder={effectiveDraftProvider?.default_model || "provider default"}
              value={llmDraft.model}
              onChange={(e) => setLlmDraft((d) => ({ ...d, model: e.target.value }))}
            />
          </label>
        </div>

        {(llmDraft.provider === "openai-compatible" ||
          llmDraft.provider === "openai" ||
          Boolean(llmDraft.baseUrl)) && (
          <label className="field-group">
            <span className="field-label">Custom Base URL (HTTPS, optional)</span>
            <input
              className="input mono"
              type="url"
              placeholder="https://api.example.com/v1"
              value={llmDraft.baseUrl}
              onChange={(e) => setLlmDraft((d) => ({ ...d, baseUrl: e.target.value }))}
            />
          </label>
        )}

        <p className="muted small llm-privacy">
          Stored only in this browser tab (<code>sessionStorage</code>), sent per RAG request,
          and never saved or logged on the server. Using <code>sk-...</code> for DeepSeek?
          Pick DeepSeek explicitly above.
        </p>

        <div className="llm-modal-actions">
          <button type="button" className="btn ghost" onClick={resetLlmToDefault}>
            {defaultConfigured ? "Use Server Default" : "Clear Key"}
          </button>
          <button type="submit" className="btn primary">
            Save LLM Settings
          </button>
        </div>
      </form>
    </div>
  ) : null;

  // ============================================================
  // HERO / LANDING VIEW (matches reference image)
  // ============================================================
  if (screen === "hero") {
    return (
      <div className="hero-page">
        <CosmicBackground />

        {/* Minimal floating top nav */}
        <header className="hero-topbar">
          <div className="hero-status">
            <span className={`status-dot ${health ? "online" : "offline"}`} />
            <span>{health ? "API Online" : "API Offline"}</span>
            {health && (
              <span className={`mini-pill ${llmReady ? "ok" : "warn"}`}>
                {hasUserKey ? "Your LLM Key" : defaultConfigured ? "Default LLM" : "No LLM Key"}
              </span>
            )}
          </div>
          <div className="row">
            <button
              type="button"
              className={`glass-btn ${hasUserKey ? "accent" : ""}`}
              onClick={openLlmModal}
            >
              {hasUserKey
                ? `LLM: ${activeUserProvider?.id || "custom"} ✓`
                : defaultConfigured
                ? "LLM Settings"
                : "Add LLM Key"}
            </button>
            {repos.length > 0 && (
              <button
                type="button"
                className="glass-btn accent"
                onClick={() => setScreen("workspace")}
              >
                Workspace ({repos.length}) →
              </button>
            )}
          </div>
        </header>
        {llmModal}

        {/* Floating left tilted code window mockup */}
        <div className="floating-code" aria-hidden="true">
          <div className="code-window-bar">
            <span className="mac-dot red" />
            <span className="mac-dot amber" />
            <span className="mac-dot green" />
          </div>
          <div className="code-window-body">
            <div className="mini-tree">
              <span />
              <span className="w-70" />
              <span className="w-55" />
              <span className="w-80 active-line" />
              <span className="w-60" />
              <span className="w-45" />
              <span className="w-75" />
              <span className="w-50" />
            </div>
            <div className="mini-editor mono">
              <div>
                <em className="ln">1</em>
                <span className="tok-kw">def</span>{" "}
                <span className="tok-fn">analyze_repository</span>():
              </div>
              <div>
                <em className="ln">2</em>
                {"    "}
                <span className="tok-ret">return</span>{" "}
                <span className="tok-id">intelligence</span>
                <span className="caret" />
              </div>
            </div>
          </div>
        </div>

        {/* Floating right constellation network + glass pills */}
        <div className="floating-constellation" aria-hidden="true">
          <svg viewBox="0 0 380 230" className="constellation-svg">
            <g className="constellation-lines">
              <line x1="40" y1="130" x2="115" y2="85" />
              <line x1="115" y1="85" x2="195" y2="110" />
              <line x1="195" y1="110" x2="275" y2="75" />
              <line x1="275" y1="75" x2="340" y2="135" />
              <line x1="40" y1="130" x2="140" y2="165" />
              <line x1="140" y1="165" x2="195" y2="110" />
              <line x1="195" y1="110" x2="255" y2="175" />
              <line x1="255" y1="175" x2="340" y2="135" />
              <line x1="115" y1="85" x2="210" y2="48" />
              <line x1="210" y1="48" x2="275" y2="75" />
              <line x1="140" y1="165" x2="255" y2="175" />
            </g>
            {[
              [40, 130, 5, "#60a5fa"],
              [115, 85, 6, "#818cf8"],
              [195, 110, 7, "#c084fc"],
              [275, 75, 5.5, "#60a5fa"],
              [340, 135, 5.5, "#a78bfa"],
              [140, 165, 5, "#38bdf8"],
              [255, 175, 6, "#c084fc"],
              [210, 48, 4.5, "#38bdf8"],
            ].map(([cx, cy, r, fill], idx) => (
              <circle
                key={idx}
                cx={cx as number}
                cy={cy as number}
                r={r as number}
                fill={fill as string}
                className="constellation-node"
                style={{ animationDelay: `${idx * 0.4}s` }}
              />
            ))}
          </svg>

          <button
            type="button"
            className="float-pill pill-deps"
            onClick={() => openFeature("graph")}
          >
            <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="#c084fc" strokeWidth="2">
              <circle cx="6" cy="12" r="2.5" />
              <circle cx="18" cy="6" r="2.5" />
              <circle cx="18" cy="18" r="2.5" />
              <path d="M8.3 10.9L15.6 7.2M8.3 13.1L15.6 16.8" />
            </svg>
            Dependencies
          </button>

          <button
            type="button"
            className="float-pill pill-insights"
            onClick={() => openFeature("overview")}
          >
            <svg viewBox="0 0 24 24" width="15" height="15" fill="#a78bfa">
              <rect x="4" y="12" width="3.5" height="8" rx="1" />
              <rect x="10.2" y="6" width="3.5" height="14" rx="1" />
              <rect x="16.5" y="10" width="3.5" height="10" rx="1" />
            </svg>
            Insights
          </button>

          <button
            type="button"
            className="float-pill pill-structure"
            onClick={() => openFeature("search")}
          >
            <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="#c084fc" strokeWidth="1.9">
              <path d="M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3z" />
              <path d="M12 12l8-4.5M12 12v9M12 12L4 7.5" />
            </svg>
            Structure
          </button>
        </div>

        {/* Center concentric orbital rings */}
        <div className="orbital-rings" aria-hidden="true">
          <div className="orbit orbit-1">
            <span className="orbit-star" />
          </div>
          <div className="orbit orbit-2" />
        </div>

        {/* Center hero stack */}
        <main className="hero-center">
          <div className="hero-logo-wrap">
            <BrandGlyph size={76} />
          </div>

          <h1 className="hero-wordmark">
            <span className="word-white">Repo</span>
            <span className="word-violet">lytix</span>
          </h1>

          <p className="hero-tagline">
            Analyze <span className="sep-dot">•</span> Understand{" "}
            <span className="sep-dot">•</span> Explore
          </p>

          <form onSubmit={handleSubmitRepo} className="hero-search-pill">
            <span className="link-icon" aria-hidden="true">
              <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71" />
                <path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71" />
              </svg>
            </span>
            <input
              className="hero-input"
              placeholder={
                addMode === "github"
                  ? "Enter the repository link..."
                  : "Enter local repository path (e.g. E:\\Projects\\MyApp)..."
              }
              value={repoInput}
              onChange={(e) => setRepoInput(e.target.value)}
            />
            <span className="pill-divider" />
            <button className="analyze-btn" type="submit" disabled={submitting}>
              <span className="sparkle">✦</span>{" "}
              {submitting ? "Analyzing..." : "Analyze"} <span className="arrow">→</span>
            </button>
          </form>

          <div className="hero-mode-row">
            <button
              type="button"
              className={`mode-link ${addMode === "github" ? "active" : ""}`}
              onClick={() => setAddMode("github")}
            >
              GitHub URL
            </button>
            <span className="sep-dot">·</span>
            <button
              type="button"
              className={`mode-link ${addMode === "local" ? "active" : ""}`}
              onClick={() => setAddMode("local")}
            >
              Local Path
            </button>
          </div>

          {toast && (
            <div className={`hero-toast ${toast.kind}`}>
              <span>{toast.text}</span>
              <button className="link-btn" onClick={() => setToast(null)}>
                ×
              </button>
            </div>
          )}

          {/* 4 bottom feature actions matching the reference */}
          <div className="hero-features">
            <button className="hero-feature" onClick={() => openFeature("overview")}>
              <svg viewBox="0 0 24 24" width="22" height="22" fill="#9f7aea">
                <rect x="4" y="12" width="3.5" height="8" rx="1" />
                <rect x="10.2" y="5" width="3.5" height="15" rx="1" />
                <rect x="16.5" y="9" width="3.5" height="11" rx="1" />
              </svg>
              <span>Deep Analysis</span>
            </button>
            <span className="feat-divider" />
            <button className="hero-feature" onClick={() => openFeature("search")}>
              <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="#a78bfa" strokeWidth="2.1">
                <circle cx="11" cy="11" r="6.5" />
                <path d="M16 16l4.5 4.5" strokeLinecap="round" />
              </svg>
              <span>Smart Search</span>
            </button>
            <span className="feat-divider" />
            <button className="hero-feature" onClick={() => openFeature("chat")}>
              <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="#a78bfa" strokeWidth="2">
                <path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1.1-4.8A8 8 0 1 1 21 12z" strokeLinejoin="round" />
              </svg>
              <span>RAG Chat</span>
            </button>
            <span className="feat-divider" />
            <button className="hero-feature" onClick={() => openFeature("graph")}>
              <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="#a78bfa" strokeWidth="2">
                <path d="M12 3l9 4.5-9 4.5-9-4.5L12 3z" fill="#a78bfa33" />
                <path d="M3 12l9 4.5 9-4.5M3 16.5L12 21l9-4.5" strokeLinecap="round" />
              </svg>
              <span>Visual Insights</span>
            </button>
          </div>
        </main>
      </div>
    );
  }

  // ============================================================
  // WORKSPACE VIEW (same animated cosmic violet glass theme)
  // ============================================================
  return (
    <div className="layout">
      <CosmicBackground subtle />

      {/* Sidebar */}
      <aside className="sidebar">
        <button className="brand brand-btn" onClick={() => setScreen("hero")} title="Back to Home">
          <BrandGlyph size={34} />
          <div>
            <h1>
              <span className="word-white">Repo</span>
              <span className="word-violet">lytix</span>
            </h1>
            <span className="brand-sub">← Back to Hero</span>
          </div>
        </button>

        <div className="conn-bar">
          <span className={`status-dot ${health ? "online" : "offline"}`} />
          <span>{health ? "API Connected" : "API Offline"}</span>
          {health && (
            <span className={`mini-pill ${llmReady ? "ok" : "warn"}`}>
              {hasUserKey ? "Your Key" : defaultConfigured ? "Default LLM" : "No LLM Key"}
            </span>
          )}
        </div>

        <div className="sidebar-section">
          <div className="row">
            <button
              className={`btn ${hasUserKey ? "primary" : "ghost"} grow small-btn`}
              type="button"
              onClick={openLlmModal}
            >
              {hasUserKey
                ? `LLM: ${activeUserProvider?.id || "custom"} ✓`
                : defaultConfigured
                ? `LLM: ${defaultProviderLabel || "Default"}`
                : "Set LLM Key"}
            </button>
            <button
              className="btn ghost icon-btn"
              type="button"
              onClick={() => {
                void refreshHealth();
                void refreshRepos();
              }}
              title="Refresh repositories"
            >
              ↻
            </button>
          </div>
        </div>
        {llmModal}

        <form onSubmit={handleSubmitRepo} className="sidebar-card stack">
          <div className="segmented full">
            <button
              type="button"
              className={addMode === "github" ? "seg active" : "seg"}
              onClick={() => setAddMode("github")}
            >
              GitHub URL
            </button>
            <button
              type="button"
              className={addMode === "local" ? "seg active" : "seg"}
              onClick={() => setAddMode("local")}
            >
              Local Path
            </button>
          </div>
          <input
            className="input"
            placeholder={
              addMode === "github"
                ? "https://github.com/owner/repo"
                : "E:\\Development\\MyProject"
            }
            value={repoInput}
            onChange={(e) => setRepoInput(e.target.value)}
          />
          {addMode === "local" && (
            <input
              className="input"
              placeholder="Display name (optional)"
              value={repoName}
              onChange={(e) => setRepoName(e.target.value)}
            />
          )}
          <button className="btn primary" type="submit" disabled={submitting}>
            {submitting ? "Adding…" : "✦ Analyze & Index"}
          </button>
        </form>

        <div className="sidebar-section grow-section">
          <div className="section-head">
            <span className="field-label">Repositories ({repos.length})</span>
          </div>
          {repos.length > 3 && (
            <input
              className="input"
              placeholder="Search repos..."
              value={repoFilter}
              onChange={(e) => setRepoFilter(e.target.value)}
            />
          )}
          <div className="repo-list">
            {filteredRepos.length === 0 ? (
              <p className="muted empty-hint">
                No repositories yet. Add a GitHub URL or local path above.
              </p>
            ) : (
              filteredRepos.map((r) => {
                const isIndexing = Boolean(indexingRepoIds[r.repository_id]);
                const active = selectedId === r.repository_id;
                return (
                  <div
                    key={r.repository_id}
                    className={`repo-item ${active ? "active" : ""}`}
                    onClick={() => setSelectedId(r.repository_id)}
                  >
                    <div className="repo-top">
                      <span className="repo-name">
                        <span
                          className={`status-dot ${
                            isIndexing ? "indexing" : r.indexed ? "online" : "pending"
                          }`}
                        />
                        {r.name}
                      </span>
                      <button
                        className="delete-btn"
                        type="button"
                        onClick={(e) => handleDeleteRepo(r, e)}
                        title="Delete repository"
                      >
                        ×
                      </button>
                    </div>
                    <span className="repo-meta">
                      {isIndexing
                        ? "Indexing…"
                        : r.indexed
                        ? `${r.module_count} modules · ${r.chunk_count} chunks`
                        : "Waiting to index"}
                    </span>
                  </div>
                );
              })
            )}
          </div>
        </div>
      </aside>

      {/* Main Workspace */}
      <main className="main">
        <header className="topbar">
          <div className="topbar-left">
            <h2>{selectedRepo ? selectedRepo.name : "Workspace"}</h2>
            {selectedRepo && (
              <span className="muted mono small">
                {selectedRepo.source_url || selectedRepo.local_path}
              </span>
            )}
          </div>
          <nav className="tabs">
            {(
              [
                ["overview", "Deep Analysis"],
                ["search", "Smart Search"],
                ["chat", "RAG Chat"],
                ["graph", "Visual Insights"],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                className={tab === key ? "tab active" : "tab"}
                onClick={() => setTab(key)}
              >
                {label}
              </button>
            ))}
          </nav>
        </header>

        {toast && (
          <div className={`toast ${toast.kind}`}>
            <span>{toast.text}</span>
            <button className="link-btn" onClick={() => setToast(null)}>
              ×
            </button>
          </div>
        )}

        {!selectedRepo ? (
          <div className="card">
            <h3>No repository selected</h3>
            <p className="muted">
              Add a GitHub URL or local path from the sidebar, or return to the{" "}
              <button className="inline-link" onClick={() => setScreen("hero")}>
                home screen
              </button>
              .
            </p>
          </div>
        ) : (
          <>
            {tab === "overview" && (
              <section className="panel stack-lg">
                <div className="kpi-grid">
                  <div className="kpi-card">
                    <span className="kpi-label">Modules</span>
                    <strong className="kpi-value">{stats?.discovered_modules ?? selectedRepo.module_count}</strong>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Semantic Chunks</span>
                    <strong className="kpi-value">{selectedRepo.chunk_count}</strong>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Dependency Edges</span>
                    <strong className="kpi-value">{stats?.graph_edges ?? "—"}</strong>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Circular Cycles</span>
                    <strong className={`kpi-value ${(stats?.cyclic_components ?? 0) > 0 ? "danger-text" : "ok-text"}`}>
                      {stats?.cyclic_components ?? "—"}
                    </strong>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Self-Imports</span>
                    <strong className="kpi-value">{stats?.self_imports ?? "—"}</strong>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Unresolved Imports</span>
                    <strong className={`kpi-value ${(stats?.unresolved_imports ?? 0) > 0 ? "warn-text" : "ok-text"}`}>
                      {stats?.unresolved_imports ?? "—"}
                    </strong>
                  </div>
                </div>

                {stats && totalTypedEdges > 0 && (
                  <div className="card">
                    <h3>Dependency Breakdown</h3>
                    <div className="bar-track">
                      <div
                        className="bar-seg internal"
                        style={{ width: `${(stats.internal_edges / totalTypedEdges) * 100}%` }}
                      />
                      <div
                        className="bar-seg external"
                        style={{ width: `${(stats.external_edges / totalTypedEdges) * 100}%` }}
                      />
                      <div
                        className="bar-seg stdlib"
                        style={{ width: `${(stats.stdlib_edges / totalTypedEdges) * 100}%` }}
                      />
                    </div>
                    <div className="legend">
                      <span><i className="dot" style={{ background: "#58a6ff" }} /> Internal ({stats.internal_edges})</span>
                      <span><i className="dot" style={{ background: "#c084fc" }} /> External ({stats.external_edges})</span>
                      <span><i className="dot" style={{ background: "#3fb950" }} /> Stdlib ({stats.stdlib_edges})</span>
                    </div>
                  </div>
                )}

                {activeGraph && activeGraph.cyclic_components.length > 0 && (
                  <div className="card alert-card">
                    <h3>Circular Dependencies Detected</h3>
                    {activeGraph.cyclic_components.map((cycle, idx) => (
                      <div key={idx} className="cycle-row mono">
                        {cycle.nodes.join(" ⇄ ")}
                      </div>
                    ))}
                  </div>
                )}

                <div className="quick-grid">
                  <button className="quick-card" onClick={() => setTab("chat")}>
                    <strong>Ask RAG Chat →</strong>
                    <span className="muted">Multi-turn Q&A with verified file & line citations.</span>
                  </button>
                  <button className="quick-card" onClick={() => setTab("search")}>
                    <strong>Smart Code Search →</strong>
                    <span className="muted">Combine BM25 keyword precision with semantic vectors.</span>
                  </button>
                  <button className="quick-card" onClick={() => setTab("graph")}>
                    <strong>Visual Insights Graph →</strong>
                    <span className="muted">Inspect imports, dependents, and cycles interactively.</span>
                  </button>
                </div>
              </section>
            )}

            {tab === "chat" && (
              <section className="chat-shell">
                <div className="chat-header">
                  <div className="row" style={{ gap: 10 }}>
                    <span className="muted">
                      Grounded conversation for <strong>{selectedRepo.name}</strong>
                    </span>
                    <button
                      type="button"
                      className={`mini-pill clickable-pill ${llmReady ? "ok" : "warn"}`}
                      onClick={openLlmModal}
                      title="Change LLM provider, model, or API key"
                    >
                      {activeLlmLabel}
                    </button>
                  </div>
                  {activeMessages.length > 0 && (
                    <button
                      className="link-btn"
                      onClick={() =>
                        setChatByRepo((prev) => ({ ...prev, [selectedRepo.repository_id]: [] }))
                      }
                    >
                      Clear chat
                    </button>
                  )}
                </div>

                <div className="chat-thread">
                  {activeMessages.length === 0 ? (
                    <div className="starter-box">
                      <h4>Start exploring {selectedRepo.name}</h4>
                      <div className="starter-grid">
                        {STARTER_PROMPTS.map((p) => (
                          <button
                            key={p}
                            className="starter-chip"
                            onClick={() => sendQuestion(p)}
                          >
                            {p}
                          </button>
                        ))}
                      </div>
                    </div>
                  ) : (
                    activeMessages.map((m) => (
                      <div key={m.id} className={`msg ${m.role}`}>
                        <div className="msg-bubble">
                          {m.response && (
                            <div className="badge-row">
                              <span
                                className={`badge ${
                                  m.response.grounding.is_grounded ? "ok" : "warn"
                                }`}
                              >
                                {m.response.refused
                                  ? "Insufficient Context"
                                  : m.response.grounding.is_grounded
                                  ? "Grounded"
                                  : "Verify Citations"}{" "}
                                ({Math.round(m.response.grounding.grounding_score * 100)}%)
                              </span>
                              <span className="muted small mono">
                                {m.response.provider_name} · {m.response.model_name}
                                {m.response.key_source ? ` · ${m.response.key_source === "user" ? "your key" : "default"}` : ""} ·{" "}
                                {Math.round(m.response.elapsed_ms)}ms
                              </span>
                            </div>
                          )}
                          <pre className="answer">{m.content}</pre>
                          {m.response && m.response.grounding.citations.length > 0 && (
                            <div className="citations">
                              {m.response.grounding.citations.map((c) => (
                                <span
                                  key={c.raw_text}
                                  className={`cite ${c.is_valid ? "ok" : "warn"}`}
                                  title={c.reason || ""}
                                >
                                  {c.raw_text}
                                </span>
                              ))}
                            </div>
                          )}
                          {m.response && m.response.grounding.warnings.length > 0 && (
                            <div className="warning-list">
                              {m.response.grounding.warnings.map((w, i) => (
                                <div key={i} className="muted small">⚠ {w}</div>
                              ))}
                            </div>
                          )}
                        </div>
                      </div>
                    ))
                  )}
                  {asking && (
                    <div className="msg assistant">
                      <div className="msg-bubble typing">Analyzing repository & generating grounded answer…</div>
                    </div>
                  )}
                  <div ref={chatEndRef} />
                </div>

                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    void sendQuestion(question);
                  }}
                  className="chat-composer"
                >
                  <input
                    className="input grow"
                    placeholder="Ask anything grounded in this codebase..."
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                    disabled={asking}
                  />
                  <button className="btn primary" type="submit" disabled={asking || !question.trim()}>
                    {asking ? "Thinking…" : "Ask →"}
                  </button>
                </form>
              </section>
            )}

            {tab === "search" && (
              <section className="panel stack-lg">
                <form onSubmit={handleSearch} className="card stack">
                  <div className="row">
                    <input
                      className="input grow"
                      placeholder="Search symbols, functions, errors, or concepts..."
                      value={searchQuery}
                      onChange={(e) => setSearchQuery(e.target.value)}
                    />
                    <button className="btn primary" type="submit" disabled={searching}>
                      {searching ? "Searching…" : "Search"}
                    </button>
                  </div>
                  <div className="filter-bar">
                    <div className="segmented">
                      {(["hybrid", "semantic", "keyword"] as const).map((m) => (
                        <button
                          key={m}
                          type="button"
                          className={searchMode === m ? "seg active" : "seg"}
                          onClick={() => setSearchMode(m)}
                        >
                          {m[0].toUpperCase() + m.slice(1)}
                        </button>
                      ))}
                    </div>
                    <input
                      className="input filter-input"
                      placeholder="Path prefix (e.g. app/)"
                      value={pathPrefix}
                      onChange={(e) => setPathPrefix(e.target.value)}
                    />
                    <select
                      className="input filter-input"
                      value={kindFilter}
                      onChange={(e) => setKindFilter(e.target.value)}
                    >
                      <option value="">All kinds</option>
                      <option value="function">Function</option>
                      <option value="method">Method</option>
                      <option value="class">Class</option>
                      <option value="class_summary">Class Summary</option>
                      <option value="module_header">Module Header</option>
                      <option value="module_code">Module Code</option>
                    </select>
                  </div>
                </form>

                {searchResult && (
                  <div className="stack">
                    <div className="result-meta muted small">
                      {searchResult.hits.length} primary match(es) ·{" "}
                      {searchResult.context_hits.length} expanded context ·{" "}
                      {searchResult.statistics.elapsed_ms.toFixed(1)}ms
                      {searchResult.expanded_terms.length > 0 && (
                        <> · Expanded: {searchResult.expanded_terms.join(", ")}</>
                      )}
                    </div>

                    {[...searchResult.hits, ...searchResult.context_hits].map((hit) => (
                      <div
                        key={hit.chunk_id}
                        className={`card hit-card ${
                          hit.retrieval_source !== "primary" ? "context-hit" : ""
                        }`}
                      >
                        <div className="hit-header">
                          <div className="hit-title">
                            <span className="badge info">{hit.kind}</span>
                            <strong className="mono">{hit.qualified_name || hit.file_path}</strong>
                            {hit.relation_reason && (
                              <span className="badge context">{hit.relation_reason}</span>
                            )}
                          </div>
                          <div className="hit-actions">
                            <span className="muted mono small">
                              {hit.file_path}:{hit.start_line}-{hit.end_line}
                            </span>
                            <span className="score-pill">{hit.score.toFixed(3)}</span>
                            <button
                              className="btn ghost small-btn"
                              type="button"
                              onClick={() => copyCode(hit)}
                            >
                              {copiedId === hit.chunk_id ? "Copied" : "Copy"}
                            </button>
                          </div>
                        </div>
                        <pre className="code">
                          {hit.content.split("\n").map((line, i) => (
                            <div key={i} className="code-line">
                              <span className="line-no">{hit.start_line + i}</span>
                              <span>{line}</span>
                            </div>
                          ))}
                        </pre>
                      </div>
                    ))}
                  </div>
                )}
              </section>
            )}

            {tab === "graph" && (
              <section className="panel">
                {loadingGraph ? (
                  <div className="card muted">Loading dependency graph…</div>
                ) : !activeGraph ? (
                  <div className="card muted">
                    Select an indexed repository to visualize its dependency graph.
                  </div>
                ) : (
                  <DependencyGraphView data={activeGraph} />
                )}
              </section>
            )}
          </>
        )}
      </main>
    </div>
  );
}
