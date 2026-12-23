import React, { useEffect, useMemo, useState } from "react";
import {
  api,
  computeRepoInsights,
  detectProviderFromKey,
  GraphPayload,
  HealthPayload,
  LLMProviderInfo,
  LLMProvidersPayload,
  parseRepositoryMeta,
  RepositoryRecord,
  UserLLMSettings,
} from "./api";
import { AmbientBackground } from "./components/AmbientBackground";
import { CodeExplorerView } from "./components/CodeExplorerView";
import { DependencyGraphView } from "./components/DependencyGraphView";
import {
  ArrowRightIcon,
  BrandGlyph,
  ChatIcon,
  CloseIcon,
  FileCodeIcon,
  FileDownIcon,
  FolderIcon,
  GitBranchIcon,
  GraphIcon,
  KeyIcon,
  LayersIcon,
  LinkIcon,
  MoonIcon,
  RefreshIcon,
  SparkleIcon,
  SunIcon,
  TrashIcon,
} from "./components/Icons";
import { LLMSettingsModal } from "./components/LLMSettingsModal";
import { ChatMessage, RagChatView } from "./components/RagChatView";
import { RelationshipsView } from "./components/RelationshipsView";
import { ReportSummaryView } from "./components/ReportSummaryView";
import { StructureExplorer } from "./components/StructureExplorer";

type Theme = "dark" | "light";
type Screen = "hero" | "workspace" | "not_found";
type Tab = "overview" | "structure" | "graph" | "relationships" | "code" | "chat" | "report";
type AddMode = "github" | "local";

const THEME_STORAGE_KEY = "repolytix_theme";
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

const TAB_ITEMS: Array<{ id: Tab; label: string; icon: JSX.Element }> = [
  { id: "overview", label: "Overview", icon: <LayersIcon size={14} /> },
  { id: "structure", label: "Structure", icon: <FolderIcon size={14} /> },
  { id: "graph", label: "Graph", icon: <GraphIcon size={14} /> },
  { id: "relationships", label: "Relationships", icon: <LinkIcon size={14} /> },
  { id: "code", label: "Code", icon: <FileCodeIcon size={14} /> },
  { id: "chat", label: "RAG Chat", icon: <ChatIcon size={14} /> },
  { id: "report", label: "PDF Report", icon: <FileDownIcon size={14} /> },
];

const INDEXING_STAGES = [
  "Cloning repository snapshot",
  "Parsing AST & extracting symbols",
  "Resolving imports & dependency graph",
  "Building hybrid search index",
];

function loadInitialTheme(): Theme {
  try {
    const saved = localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === "light" || saved === "dark") return saved;
    if (window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches) {
      return "light";
    }
  } catch {
    // Ignore storage access errors.
  }
  return "dark";
}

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
    // Ignore storage errors.
  }
}

export function App() {
  const [theme, setTheme] = useState<Theme>(() => loadInitialTheme());
  const [screen, setScreen] = useState<Screen>("hero");
  const [tab, setTab] = useState<Tab>("overview");

  const [llmSettings, setLlmSettings] = useState<UserLLMSettings>(() => loadSavedLLMSettings());
  const [llmDraft, setLlmDraft] = useState<UserLLMSettings>(() => loadSavedLLMSettings());
  const [showLlmModal, setShowLlmModal] = useState(false);
  const [llmCatalog, setLlmCatalog] = useState<LLMProvidersPayload | null>(null);

  const [health, setHealth] = useState<HealthPayload | null>(null);
  const [repos, setRepos] = useState<RepositoryRecord[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const [addMode, setAddMode] = useState<AddMode>("github");
  const [repoInput, setRepoInput] = useState("");
  const [repoName, setRepoName] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [showRepoDrawer, setShowRepoDrawer] = useState(false);

  const [toast, setToast] = useState<{ kind: "info" | "ok" | "error"; text: string } | null>(null);
  const [indexingState, setIndexingState] = useState<Record<string, { jobId: string; stage: number }>>({});

  const [graphByRepo, setGraphByRepo] = useState<Record<string, GraphPayload>>({});
  const [loadingGraph, setLoadingGraph] = useState(false);

  const [chatByRepo, setChatByRepo] = useState<Record<string, ChatMessage[]>>({});
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);

  const [summaryByRepo, setSummaryByRepo] = useState<Record<string, string>>({});
  const [generatingSummary, setGeneratingSummary] = useState(false);

  const [relationshipTarget, setRelationshipTarget] = useState<string | null>(null);
  const [codePathSeed, setCodePathSeed] = useState("");

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Ignore storage access errors.
    }
  }, [theme]);

  const providers = llmCatalog?.providers?.length ? llmCatalog.providers : FALLBACK_PROVIDERS;
  const hasUserKey = Boolean(llmSettings.apiKey.trim());
  const activeUserProviderId = hasUserKey
    ? llmSettings.provider !== "auto"
      ? llmSettings.provider
      : detectProviderFromKey(llmSettings.apiKey)
    : null;
  const activeUserProvider = providers.find((p) => p.id === activeUserProviderId) || null;
  const defaultConfigured = Boolean(llmCatalog?.default_configured ?? health?.rag_enabled);
  const defaultProviderLabel = llmCatalog?.default_provider || health?.default_llm_provider || null;
  const defaultModelLabel = llmCatalog?.default_model || health?.default_llm_model || null;

  const activeLlmLabel = hasUserKey
    ? `Your Key · ${activeUserProvider?.id || (llmSettings.baseUrl ? "custom" : "auto")}`
    : defaultConfigured
    ? `Default · ${defaultProviderLabel || "server"}${defaultModelLabel ? ` (${defaultModelLabel})` : ""}`
    : "No LLM Key";
  const llmReady = hasUserKey || defaultConfigured;

  const selectedRepo = useMemo(
    () => repos.find((r) => r.repository_id === selectedId) || null,
    [repos, selectedId]
  );
  const repoMeta = useMemo(
    () => (selectedRepo ? parseRepositoryMeta(selectedRepo) : null),
    [selectedRepo]
  );
  const activeGraph = selectedId ? graphByRepo[selectedId] || null : null;
  const insights = useMemo(() => computeRepoInsights(activeGraph), [activeGraph]);
  const activeMessages = selectedId ? chatByRepo[selectedId] || [] : [];
  const activeIndexing = selectedId ? indexingState[selectedId] || null : null;
  const activeSummary = selectedId ? summaryByRepo[selectedId] || null : null;

  function notify(kind: "info" | "ok" | "error", text: string) {
    setToast({ kind, text });
  }

  function toggleTheme() {
    setTheme((prev) => (prev === "dark" ? "light" : "dark"));
  }

  function openLlmModal() {
    setLlmDraft({ ...llmSettings });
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
    if (
      cleaned.apiKey &&
      cleaned.provider === "auto" &&
      !detectProviderFromKey(cleaned.apiKey) &&
      !cleaned.baseUrl
    ) {
      notify("error", "Could not detect provider from that key. Pick a provider manually.");
      return;
    }
    setLlmSettings(cleaned);
    saveLLMSettings(cleaned);
    setShowLlmModal(false);
    notify(
      "ok",
      cleaned.apiKey
        ? "Using your own LLM API key for RAG Chat (stored only in this tab)."
        : defaultConfigured
        ? "Switched back to the server default LLM."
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
      if (selectedId && !res.repositories.some((r) => r.repository_id === selectedId)) {
        const next = res.repositories[0]?.repository_id || null;
        setSelectedId(next);
        if (!next && screen === "workspace") setScreen("not_found");
      } else if (!selectedId && res.repositories.length > 0) {
        setSelectedId(res.repositories[0].repository_id);
      }
      return res.repositories;
    } catch (err) {
      notify("error", err instanceof Error ? err.message : "Failed to load repositories");
      return [];
    }
  }

  async function loadGraph(repoId: string, force = false) {
    if (!force && graphByRepo[repoId]) return;
    setLoadingGraph(true);
    try {
      const payload = await api.getGraph(repoId);
      setGraphByRepo((prev) => ({ ...prev, [repoId]: payload }));
    } catch (err) {
      notify("error", err instanceof Error ? err.message : "Failed to load analysis graph");
    } finally {
      setLoadingGraph(false);
    }
  }

  useEffect(() => {
    void refreshHealth();
    void refreshRepos();
  }, []);

  useEffect(() => {
    if (screen === "workspace" && selectedRepo?.indexed) {
      void loadGraph(selectedRepo.repository_id);
    }
  }, [screen, selectedRepo?.repository_id, selectedRepo?.indexed]);

  async function pollJobUntilDone(jobId: string, repoId: string) {
    setIndexingState((prev) => ({ ...prev, [repoId]: { jobId, stage: 1 } }));
    for (let attempt = 0; attempt < 160; attempt++) {
      await new Promise((resolve) => setTimeout(resolve, 1200));
      const stage = Math.min(3, 1 + Math.floor(attempt / 3));
      setIndexingState((prev) => ({ ...prev, [repoId]: { jobId, stage } }));
      try {
        const job = await api.getJob(jobId);
        if (job.status === "succeeded") {
          setIndexingState((prev) => {
            const copy = { ...prev };
            delete copy[repoId];
            return copy;
          });
          notify("ok", "Repository analyzed and indexed — explore insights below.");
          await refreshRepos();
          await loadGraph(repoId, true);
          return;
        }
        if (job.status === "failed") {
          setIndexingState((prev) => {
            const copy = { ...prev };
            delete copy[repoId];
            return copy;
          });
          notify("error", `Analysis failed: ${job.error || "Unknown error"}`);
          return;
        }
      } catch (err) {
        notify(
          "error",
          err instanceof Error
            ? err.message
            : "Connection lost while indexing. The backend may have restarted."
        );
        break;
      }
    }
    setIndexingState((prev) => {
      const copy = { ...prev };
      delete copy[repoId];
      return copy;
    });
  }

  async function handleSubmitRepo(e: React.FormEvent) {
    e.preventDefault();
    const cleaned = repoInput.trim();
    if (!cleaned || submitting) return;
    setSubmitting(true);
    try {
      notify(
        "info",
        addMode === "github"
          ? "Validating & cloning repository..."
          : "Registering local repository..."
      );
      const res =
        addMode === "github"
          ? await api.submitRepository(cleaned)
          : await api.submitLocalRepository(cleaned, repoName.trim() || undefined);

      setRepoInput("");
      setRepoName("");
      setShowRepoDrawer(false);
      setSelectedId(res.repository.repository_id);
      setRelationshipTarget(null);
      setCodePathSeed("");
      setTab("overview");
      setScreen("workspace");
      await refreshRepos();
      await refreshHealth();

      if (res.job) {
        void pollJobUntilDone(res.job.job_id, res.repository.repository_id);
      } else {
        notify("ok", "Repository registered.");
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Repository submission failed";
      notify("error", msg);
    } finally {
      setSubmitting(false);
    }
  }

  async function handleReindex() {
    if (!selectedRepo || activeIndexing) return;
    try {
      const job = await api.reindexRepository(selectedRepo.repository_id, true);
      notify("info", "Re-indexing repository...");
      void pollJobUntilDone(job.job_id, selectedRepo.repository_id);
    } catch (err) {
      notify("error", err instanceof Error ? err.message : "Failed to start re-indexing");
    }
  }

  async function handleDeleteRepo(repo: RepositoryRecord) {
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
      setSummaryByRepo((prev) => {
        const copy = { ...prev };
        delete copy[repo.repository_id];
        return copy;
      });
      notify("ok", `Removed "${repo.name}".`);
      const remaining = await refreshRepos();
      await refreshHealth();
      if (remaining.length === 0) {
        setScreen("hero");
      }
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

  async function generateAiSummary() {
    if (!selectedId || generatingSummary) return;
    setGeneratingSummary(true);
    try {
      const resp = await api.queryRag(
        selectedId,
        "Provide a concise architectural summary covering the repository's purpose, main entry point, key modules, and important dependency patterns.",
        `summary-${selectedId}`,
        llmSettings
      );
      setSummaryByRepo((prev) => ({ ...prev, [selectedId]: resp.answer }));
      notify("ok", "AI summary generated.");
    } catch (err) {
      notify("error", err instanceof Error ? err.message : "Could not generate AI summary");
    } finally {
      setGeneratingSummary(false);
    }
  }

  function jumpToRelationships(nodeId: string) {
    setRelationshipTarget(nodeId);
    setTab("relationships");
  }

  function jumpToCode(filePath: string) {
    setCodePathSeed(filePath);
    setTab("code");
  }

  function jumpToRag(prompt: string) {
    setTab("chat");
    setQuestion(prompt);
    void sendQuestion(prompt);
  }

  const themeToggleBtn = (
    <button
      type="button"
      className="glass-icon-btn"
      onClick={toggleTheme}
      title={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
      aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
    >
      {theme === "dark" ? <SunIcon size={16} /> : <MoonIcon size={16} />}
    </button>
  );

  const llmModal = (
    <LLMSettingsModal
      open={showLlmModal}
      draft={llmDraft}
      onDraftChange={setLlmDraft}
      providers={providers}
      hasUserKey={hasUserKey}
      defaultConfigured={defaultConfigured}
      activeLlmLabel={activeLlmLabel}
      llmReady={llmReady}
      onClose={() => setShowLlmModal(false)}
      onSave={applyLlmSettings}
      onReset={resetLlmToDefault}
    />
  );

  const repoDrawer = showRepoDrawer ? (
    <div className="modal-backdrop" onClick={() => setShowRepoDrawer(false)}>
      <div className="glass-modal narrow-modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <div>
            <h3>Repositories</h3>
            <p className="muted small">Switch between analyzed repositories or add a new one.</p>
          </div>
          <button
            type="button"
            className="icon-ghost-btn"
            onClick={() => setShowRepoDrawer(false)}
            aria-label="Close"
          >
            <CloseIcon size={16} />
          </button>
        </div>

        <form className="stack-sm" onSubmit={handleSubmitRepo}>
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
            className="field-input"
            placeholder={
              addMode === "github"
                ? "Paste a GitHub repository URL to begin analysis"
                : "E:\\path\\to\\repository"
            }
            value={repoInput}
            onChange={(e) => setRepoInput(e.target.value)}
            required
          />
          {addMode === "local" && (
            <input
              className="field-input"
              placeholder="Display name (optional)"
              value={repoName}
              onChange={(e) => setRepoName(e.target.value)}
            />
          )}
          <button type="submit" className="primary-btn compact full" disabled={submitting}>
            {submitting ? "Starting Analysis…" : "Analyze Repository"}
          </button>
        </form>

        {repos.length > 0 && (
          <div className="stack-xs drawer-list">
            <span className="field-label">Indexed &amp; Recent ({repos.length})</span>
            {repos.map((r) => {
              const m = parseRepositoryMeta(r);
              return (
                <div
                  key={r.repository_id}
                  className={`drawer-repo-row ${r.repository_id === selectedId ? "active" : ""}`}
                >
                  <button
                    type="button"
                    className="drawer-repo-main"
                    onClick={() => {
                      setSelectedId(r.repository_id);
                      setShowRepoDrawer(false);
                      setScreen("workspace");
                      setTab("overview");
                    }}
                  >
                    <span className={`dot-indicator ${r.indexed ? "online" : "warn"}`} />
                    <div>
                      <strong>
                        {m.owner ? `${m.owner}/` : ""}
                        {m.name}
                      </strong>
                      <div className="muted small">
                        {r.indexed ? `${r.module_count} modules · ${r.chunk_count} chunks` : "Pending indexing"}
                      </div>
                    </div>
                  </button>
                  <button
                    type="button"
                    className="icon-ghost-btn danger-hover"
                    onClick={() => void handleDeleteRepo(r)}
                    title={`Remove ${r.name}`}
                    aria-label={`Remove ${r.name}`}
                  >
                    <TrashIcon size={14} />
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  ) : null;

  const toastBanner = toast ? (
    <div className={`toast-bar ${toast.kind} no-print`} role="status">
      <span>{toast.text}</span>
      <button type="button" className="icon-ghost-btn" onClick={() => setToast(null)} aria-label="Dismiss">
        <CloseIcon size={14} />
      </button>
    </div>
  ) : null;

  const totalTypedEdges = activeGraph?.statistics
    ? activeGraph.statistics.internal_edges +
      activeGraph.statistics.external_edges +
      activeGraph.statistics.stdlib_edges
    : 0;

  // ============================================================
  // 1. HERO / LANDING VIEW (Reference-inspired frosted card)
  // ============================================================
  if (screen === "hero") {
    return (
      <div className="hero-page">
        <AmbientBackground theme={theme} />

        {/* Ultra-minimal floating corner controls (no navbar/sidebar) */}
        <header className="hero-corners no-print">
          <div className="status-chip">
            <span className={`dot-indicator ${health ? "online" : "offline"}`} />
            <span>{health ? "API Ready" : "API Offline"}</span>
          </div>

          <div className="hero-corner-actions">
            <button type="button" className="glass-pill-btn" onClick={openLlmModal}>
              <KeyIcon size={14} />
              <span>{hasUserKey ? `LLM: ${activeUserProvider?.id || "custom"}` : defaultConfigured ? "LLM Ready" : "LLM Key"}</span>
            </button>
            {themeToggleBtn}
          </div>
        </header>

        <main className="hero-stage">
          {toastBanner}

          <div className="hero-badge">
            <BrandGlyph size={18} />
            <span>Repolytix</span>
          </div>

          <h1 className="hero-display">Understand Any Repository</h1>

          {/* Signature centered frosted glass card */}
          <section className="hero-glass-card">
            <h2 className="hero-card-title">Turn Complex Codebases Into Clear Insights</h2>
            <p className="hero-card-copy">
              Submit a GitHub repository to explore its architecture, dependency graph, symbol
              relationships, grounded RAG answers, and downloadable PDF summaries.
            </p>

            <form className="hero-input-form" onSubmit={handleSubmitRepo}>
              <div className="hero-pill-field">
                <input
                  type={addMode === "github" ? "url" : "text"}
                  placeholder={
                    addMode === "github"
                      ? "Paste a GitHub repository URL to begin analysis"
                      : "Enter a local repository path"
                  }
                  value={repoInput}
                  onChange={(e) => setRepoInput(e.target.value)}
                  aria-label="Repository URL"
                  required
                />
              </div>
              <button type="submit" className="primary-btn hero-cta" disabled={submitting}>
                <span>{submitting ? "Analyzing…" : "Analyze Repository"}</span>
                {!submitting && <ArrowRightIcon size={15} />}
              </button>
            </form>

            {addMode === "local" && (
              <div className="hero-local-extra">
                <input
                  className="field-input small"
                  placeholder="Optional display name"
                  value={repoName}
                  onChange={(e) => setRepoName(e.target.value)}
                />
              </div>
            )}

            <div className="hero-card-foot">
              <button
                type="button"
                className="link-btn small"
                onClick={() => {
                  setAddMode((m) => (m === "github" ? "local" : "github"));
                  setRepoInput("");
                }}
              >
                {addMode === "github" ? "Use a local folder path instead" : "Use a GitHub URL instead"}
              </button>
              {health && !llmReady && (
                <button type="button" className="link-btn small warn-link" onClick={openLlmModal}>
                  Optional: Add your LLM key for RAG Chat
                </button>
              )}
            </div>
          </section>

          {/* Minimal floating glass icon dock below the hero card */}
          <nav className="hero-dock" aria-label="Quick actions">
            <button
              type="button"
              className="dock-btn"
              onClick={() => setShowRepoDrawer(true)}
              title="Repositories"
              aria-label="Open repositories"
            >
              <FolderIcon size={16} />
              {repos.length > 0 && <span className="dock-count">{repos.length}</span>}
            </button>
            <button
              type="button"
              className="dock-btn"
              onClick={openLlmModal}
              title="LLM Provider Settings"
              aria-label="LLM Provider Settings"
            >
              <KeyIcon size={16} />
            </button>
            <button
              type="button"
              className="dock-btn"
              onClick={() => {
                if (selectedRepo) {
                  setScreen("workspace");
                  setTab("graph");
                } else {
                  setShowRepoDrawer(true);
                }
              }}
              title="Dependency Graph"
              aria-label="Open dependency graph"
            >
              <GraphIcon size={16} />
            </button>
            <button
              type="button"
              className="dock-btn"
              onClick={toggleTheme}
              title="Toggle theme"
              aria-label="Toggle theme"
            >
              {theme === "dark" ? <SunIcon size={16} /> : <MoonIcon size={16} />}
            </button>
          </nav>

          {repos.length > 0 && (
            <button
              type="button"
              className="resume-link"
              onClick={() => {
                setScreen("workspace");
                setTab("overview");
              }}
            >
              Continue with <strong>{repoMeta?.name || repos[0].name}</strong>
              <ArrowRightIcon size={13} />
            </button>
          )}
        </main>

        {/* Subtle giant cropped watermark echoing the reference architecture */}
        <div className="hero-watermark" aria-hidden="true">
          Repolytix
        </div>

        <footer className="hero-footer no-print">
          <span>Repolytix</span>
          <span>·</span>
          <span>Static AST Analysis · Dependency Graphs · Grounded RAG</span>
        </footer>

        {llmModal}
        {repoDrawer}
      </div>
    );
  }

  // ============================================================
  // 2. REPOSITORY NOT FOUND STATE
  // ============================================================
  if (screen === "not_found" || !selectedRepo) {
    return (
      <div className="workspace-page">
        <AmbientBackground theme={theme} subtle />
        <main className="centered-shell">
          <div className="hero-corners static-strip no-print">
            <button type="button" className="brand-inline" onClick={() => setScreen("hero")}>
              <BrandGlyph size={22} />
              <span>Repolytix</span>
            </button>
            <div className="hero-corner-actions">
              {themeToggleBtn}
            </div>
          </div>

          <section className="glass-panel empty-hero-card">
            <div className="hero-badge inline-badge">404 · Not Found</div>
            <h2>Repository not found</h2>
            <p className="muted">
              The selected repository is unavailable or may have been cleared after a server restart.
              Submit a GitHub repository URL to analyze it again.
            </p>
            <div className="row-wrap center">
              <button type="button" className="primary-btn compact" onClick={() => setScreen("hero")}>
                Analyze a Repository
              </button>
              <button type="button" className="subtle-btn" onClick={() => void refreshRepos()}>
                <RefreshIcon size={14} /> Refresh List
              </button>
            </div>
          </section>
        </main>
        {llmModal}
        {repoDrawer}
      </div>
    );
  }

  // ============================================================
  // 3. CENTERED ANALYSIS WORKSPACE (NO SIDEBAR)
  // ============================================================
  return (
    <div className="workspace-page">
      <AmbientBackground theme={theme} subtle />

      <div className="centered-shell">
        {/* Minimal single-line floating top strip */}
        <header className="workspace-topbar no-print">
          <button type="button" className="brand-inline" onClick={() => setScreen("hero")}>
            <BrandGlyph size={22} />
            <span>Repolytix</span>
          </button>

          <div className="hero-corner-actions">
            <button
              type="button"
              className="glass-pill-btn"
              onClick={() => setShowRepoDrawer(true)}
            >
              <FolderIcon size={14} />
              <span>Repositories ({repos.length})</span>
            </button>
            <button type="button" className="glass-pill-btn" onClick={openLlmModal}>
              <KeyIcon size={14} />
              <span>{hasUserKey ? activeUserProvider?.id || "BYOK" : defaultConfigured ? "LLM Ready" : "LLM Key"}</span>
            </button>
            <button
              type="button"
              className="glass-pill-btn accent-subtle"
              onClick={() => setTab("report")}
            >
              <FileDownIcon size={14} />
              <span className="hide-mobile">PDF Summary</span>
            </button>
            {themeToggleBtn}
          </div>
        </header>

        {toastBanner}

        {/* Centered repository identity header */}
        <section className="glass-panel repo-banner no-print">
          <div className="repo-banner-main">
            <div className="row-wrap">
              <span className="pill neutral mono">
                <GitBranchIcon size={12} /> {repoMeta?.branch || "default"}
              </span>
              <span
                className={`pill ${
                  activeIndexing ? "info" : selectedRepo.indexed ? "ok" : "warn"
                }`}
              >
                {activeIndexing
                  ? "Analyzing…"
                  : selectedRepo.indexed
                  ? "Analysis Ready"
                  : "Pending Index"}
              </span>
              <span className="muted small mono">
                {health?.embedding_backend === "lightweight"
                  ? "low-memory mode"
                  : health?.embedding_backend || ""}
              </span>
            </div>

            <h1 className="repo-title">
              {repoMeta?.owner && <span className="repo-owner">{repoMeta.owner} / </span>}
              {repoMeta?.name || selectedRepo.name}
            </h1>
            <p className="muted mono small break repo-url">{repoMeta?.displayUrl}</p>
          </div>

          <div className="repo-banner-actions">
            <button
              type="button"
              className="subtle-btn"
              onClick={() => void handleReindex()}
              disabled={Boolean(activeIndexing)}
            >
              <RefreshIcon size={14} />
              <span>Re-analyze</span>
            </button>
            <button
              type="button"
              className="primary-btn compact"
              onClick={() => setShowRepoDrawer(true)}
            >
              New Repo
            </button>
          </div>
        </section>

        {/* Centered floating tab bar */}
        <nav className="tab-rail no-print" aria-label="Analysis views">
          {TAB_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              className={`tab-pill ${tab === item.id ? "active" : ""}`}
              onClick={() => setTab(item.id)}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          ))}
        </nav>

        {/* Processing / Indexing state */}
        {activeIndexing ? (
          <section className="glass-panel processing-card">
            <div className="processing-head">
              <div className="spinner-ring" />
              <div>
                <h3>Analyzing {repoMeta?.name || selectedRepo.name}</h3>
                <p className="muted small">
                  Repolytix is building structural, symbol, dependency, and search intelligence.
                </p>
              </div>
            </div>
            <div className="stage-list">
              {INDEXING_STAGES.map((label, idx) => {
                const state =
                  idx < activeIndexing.stage
                    ? "done"
                    : idx === activeIndexing.stage
                    ? "active"
                    : "pending";
                return (
                  <div key={label} className={`stage-row ${state}`}>
                    <span className="stage-dot" />
                    <span>{label}</span>
                  </div>
                );
              })}
            </div>
          </section>
        ) : !selectedRepo.indexed ? (
          <section className="glass-panel empty-hero-card">
            <h3>Waiting to index</h3>
            <p className="muted small">
              This repository hasn&apos;t completed indexing yet. Trigger analysis to unlock structure, graphs, code search, and RAG chat.
            </p>
            <button type="button" className="primary-btn compact" onClick={() => void handleReindex()}>
              Analyze Repository
            </button>
          </section>
        ) : (
          <main className="tab-content">
            {tab === "overview" && (
              <div className="stack-lg">
                {/* Key KPI cards */}
                <section className="kpi-grid">
                  <div className="glass-panel kpi-tile">
                    <span className="muted small">Files Analyzed</span>
                    <strong>{activeGraph?.statistics?.analyzed_files ?? insights.fileCount}</strong>
                    <span className="muted small">{insights.folderCount} folders</span>
                  </div>
                  <div className="glass-panel kpi-tile">
                    <span className="muted small">Internal Modules</span>
                    <strong>{insights.internalNodes.length}</strong>
                    <span className="muted small">{selectedRepo.chunk_count} indexed chunks</span>
                  </div>
                  <div className="glass-panel kpi-tile">
                    <span className="muted small">Health Score</span>
                    <strong
                      className={
                        insights.healthLabel === "Healthy"
                          ? "tone-ok"
                          : insights.healthLabel === "Moderate"
                          ? "tone-warn"
                          : "tone-danger"
                      }
                    >
                      {insights.healthScore}
                    </strong>
                    <span className="muted small">{insights.healthLabel}</span>
                  </div>
                  <div className="glass-panel kpi-tile">
                    <span className="muted small">Complexity</span>
                    <strong>{insights.complexityLabel}</strong>
                    <span className="muted small">avg fan-out {insights.avgFanOut}</span>
                  </div>
                  <div className="glass-panel kpi-tile">
                    <span className="muted small">Circular Cycles</span>
                    <strong
                      className={
                        (activeGraph?.statistics?.cyclic_components ?? 0) > 0
                          ? "tone-danger"
                          : "tone-ok"
                      }
                    >
                      {activeGraph?.statistics?.cyclic_components ?? 0}
                    </strong>
                    <span className="muted small">
                      {activeGraph?.statistics?.self_imports ?? 0} self-imports
                    </span>
                  </div>
                  <div className="glass-panel kpi-tile">
                    <span className="muted small">Unresolved</span>
                    <strong
                      className={
                        (activeGraph?.statistics?.unresolved_imports ?? 0) > 0
                          ? "tone-warn"
                          : "tone-ok"
                      }
                    >
                      {activeGraph?.statistics?.unresolved_imports ?? 0}
                    </strong>
                    <span className="muted small">
                      of {activeGraph?.statistics?.total_import_records ?? 0} imports
                    </span>
                  </div>
                </section>

                {/* AI Summary Card */}
                <section className="glass-panel stack-sm">
                  <div className="between-wrap">
                    <div>
                      <h3>AI-Generated Summary</h3>
                      <p className="muted small">
                        Synthesized strictly from indexed repository code with grounded citations.
                      </p>
                    </div>
                    <button
                      type="button"
                      className={activeSummary ? "subtle-btn" : "primary-btn compact"}
                      onClick={() => void generateAiSummary()}
                      disabled={generatingSummary || !llmReady}
                      title={llmReady ? "Generate summary using active LLM" : "Add an LLM key first"}
                    >
                      <SparkleIcon size={14} />
                      <span>
                        {generatingSummary
                          ? "Summarizing…"
                          : activeSummary
                          ? "Regenerate"
                          : llmReady
                          ? "Generate Summary"
                          : "Add LLM Key"}
                      </span>
                    </button>
                  </div>
                  {activeSummary ? (
                    <pre className="chat-text summary-text">{activeSummary}</pre>
                  ) : !llmReady ? (
                    <div className="callout-inline">
                      <span className="muted small">
                        No LLM key is currently active. Click{" "}
                        <button type="button" className="link-btn small" onClick={openLlmModal}>
                          LLM Key
                        </button>{" "}
                        to use your own key for AI summaries and RAG Q&amp;A.
                      </span>
                    </div>
                  ) : (
                    <p className="muted small">
                      Click <strong>Generate Summary</strong> to produce a grounded architectural overview you can also include in the PDF report.
                    </p>
                  )}
                </section>

                {/* Insights + Language/Dependency Breakdown */}
                <div className="two-col-grid wide-split">
                  <section className="glass-panel stack-sm">
                    <h3>Architectural Insights</h3>
                    {loadingGraph && !activeGraph ? (
                      <div className="skeleton-lines">
                        <div className="skeleton-bar" />
                        <div className="skeleton-bar short" />
                        <div className="skeleton-bar" />
                      </div>
                    ) : (
                      <ul className="insight-list">
                        {insights.insights.map((line, i) => (
                          <li key={i}>{line}</li>
                        ))}
                      </ul>
                    )}

                    {activeGraph && activeGraph.cyclic_components.length > 0 && (
                      <div className="stack-xs">
                        <span className="field-label tone-danger">Circular Dependencies</span>
                        {activeGraph.cyclic_components.map((cycle, idx) => (
                          <div key={idx} className="cycle-banner mono small">
                            {cycle.nodes.join(" ⇄ ")}
                          </div>
                        ))}
                      </div>
                    )}
                  </section>

                  <section className="glass-panel stack-md">
                    <div>
                      <h3>Languages &amp; Dependencies</h3>
                      <p className="muted small">Detected module breakdown across analyzed files.</p>
                    </div>

                    {insights.languages.length > 0 && (
                      <div className="stack-xs">
                        {insights.languages.map((lang) => (
                          <div key={lang.name} className="meter-row">
                            <div className="between small">
                              <span>{lang.name}</span>
                              <span className="muted mono">
                                {lang.count} ({lang.pct}%)
                              </span>
                            </div>
                            <div className="meter-track">
                              <div className="meter-fill" style={{ width: `${lang.pct}%` }} />
                            </div>
                          </div>
                        ))}
                      </div>
                    )}

                    {activeGraph?.statistics && totalTypedEdges > 0 && (
                      <div className="stack-xs">
                        <span className="field-label">Dependency Composition</span>
                        <div className="stacked-bar">
                          <div
                            className="seg-internal"
                            style={{ width: `${(activeGraph.statistics.internal_edges / totalTypedEdges) * 100}%` }}
                          />
                          <div
                            className="seg-external"
                            style={{ width: `${(activeGraph.statistics.external_edges / totalTypedEdges) * 100}%` }}
                          />
                          <div
                            className="seg-stdlib"
                            style={{ width: `${(activeGraph.statistics.stdlib_edges / totalTypedEdges) * 100}%` }}
                          />
                        </div>
                        <div className="legend-bar compact">
                          <span><i className="legend-dot" style={{ background: "var(--blue)" }} /> Internal ({activeGraph.statistics.internal_edges})</span>
                          <span><i className="legend-dot" style={{ background: "var(--violet)" }} /> External ({activeGraph.statistics.external_edges})</span>
                          <span><i className="legend-dot" style={{ background: "var(--success)" }} /> Stdlib ({activeGraph.statistics.stdlib_edges})</span>
                        </div>
                      </div>
                    )}
                  </section>
                </div>

                {/* Important files & symbol hotspots */}
                {insights.hotspots.length > 0 && (
                  <section className="glass-panel stack-sm">
                    <div className="between-wrap">
                      <h3>Important Files &amp; Architectural Hotspots</h3>
                      <button type="button" className="link-btn small" onClick={() => setTab("graph")}>
                        Open Graph →
                      </button>
                    </div>
                    <div className="hotspot-grid">
                      {insights.hotspots.slice(0, 6).map((h) => (
                        <button
                          key={h.nodeId}
                          type="button"
                          className="hotspot-card"
                          onClick={() => jumpToRelationships(h.nodeId)}
                        >
                          <div className="between">
                            <span className="mono break hotspot-name">{h.nodeId}</span>
                            {h.inCycle && <span className="pill danger">cycle</span>}
                          </div>
                          <span className="muted small mono">
                            {h.incoming} incoming · {h.outgoing} outgoing
                          </span>
                        </button>
                      ))}
                    </div>
                  </section>
                )}

                {/* Quick entry cards */}
                <section className="quick-three">
                  <button type="button" className="glass-panel quick-tile" onClick={() => setTab("structure")}>
                    <FolderIcon size={18} />
                    <strong>Structure Explorer</strong>
                    <span className="muted small">Browse folders, modules, and import activity.</span>
                  </button>
                  <button type="button" className="glass-panel quick-tile" onClick={() => setTab("chat")}>
                    <ChatIcon size={18} />
                    <strong>Grounded RAG Chat</strong>
                    <span className="muted small">Ask questions backed by exact file:line citations.</span>
                  </button>
                  <button type="button" className="glass-panel quick-tile" onClick={() => setTab("report")}>
                    <FileDownIcon size={18} />
                    <strong>PDF Summary Report</strong>
                    <span className="muted small">Download a polished summary as PDF or Markdown.</span>
                  </button>
                </section>
              </div>
            )}

            {tab === "structure" &&
              (loadingGraph && !activeGraph ? (
                <div className="glass-panel empty-inline tall">Loading repository structure…</div>
              ) : !activeGraph ? (
                <div className="glass-panel empty-inline tall">No structure data available yet.</div>
              ) : (
                <StructureExplorer
                  data={activeGraph}
                  onInspectRelationships={jumpToRelationships}
                  onOpenCode={jumpToCode}
                />
              ))}

            {tab === "graph" &&
              (loadingGraph && !activeGraph ? (
                <div className="glass-panel empty-inline tall">Loading dependency graph…</div>
              ) : !activeGraph ? (
                <div className="glass-panel empty-inline tall">No dependency graph available yet.</div>
              ) : (
                <DependencyGraphView
                  data={activeGraph}
                  onInspectRelationships={jumpToRelationships}
                />
              ))}

            {tab === "relationships" &&
              (loadingGraph && !activeGraph ? (
                <div className="glass-panel empty-inline tall">Loading relationships…</div>
              ) : !activeGraph ? (
                <div className="glass-panel empty-inline tall">No relationship data available yet.</div>
              ) : (
                <RelationshipsView
                  repoId={selectedRepo.repository_id}
                  data={activeGraph}
                  initialNodeId={relationshipTarget}
                  onOpenCode={jumpToCode}
                  onAskRag={jumpToRag}
                />
              ))}

            {tab === "code" && (
              <CodeExplorerView
                repoId={selectedRepo.repository_id}
                initialPathPrefix={codePathSeed}
                onNotify={notify}
                onAskRag={jumpToRag}
              />
            )}

            {tab === "chat" && (
              <RagChatView
                repoName={repoMeta?.name || selectedRepo.name}
                messages={activeMessages}
                question={question}
                asking={asking}
                llmReady={llmReady}
                activeLlmLabel={activeLlmLabel}
                onQuestionChange={setQuestion}
                onSend={(t) => void sendQuestion(t)}
                onClear={() =>
                  setChatByRepo((prev) => ({ ...prev, [selectedRepo.repository_id]: [] }))
                }
                onOpenLlmSettings={openLlmModal}
                onOpenCitation={jumpToCode}
              />
            )}

            {tab === "report" && (
              <ReportSummaryView
                repo={selectedRepo}
                graph={activeGraph}
                insights={insights}
                aiSummary={activeSummary}
                generatingSummary={generatingSummary}
                llmReady={llmReady}
                onGenerateSummary={() => void generateAiSummary()}
              />
            )}
          </main>
        )}
      </div>

      {llmModal}
      {repoDrawer}
    </div>
  );
}
