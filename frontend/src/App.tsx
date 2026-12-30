import { CreatorCredit, GithubMark } from "./components/CreatorCredit";
import { GlassRail } from "./components/GlassRail";
import { Overview } from "./components/Overview";
import { History, SlidersHorizontal, ArrowUpRight, FolderOpen, Shuffle, LoaderCircle } from "lucide-react";
import React, { useEffect, useMemo, useState } from "react";
import {
  api,
  TransientApiError,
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
  {
    id: "gemini",
    label: "Google Gemini",
    default_model: "gemini-2.5-flash",
    key_prefix_hint: "AIza...",
    supports_custom_base_url: false,
    free_tier: true,
    rag_context_tokens: 8000,
  },
  {
    id: "groq",
    label: "Groq",
    default_model: "openai/gpt-oss-120b",
    key_prefix_hint: "gsk_...",
    supports_custom_base_url: false,
    free_tier: true,
    rag_context_tokens: 2200,
  },
  {
    id: "openrouter",
    label: "OpenRouter",
    default_model: "openrouter/free",
    key_prefix_hint: "sk-or-...",
    supports_custom_base_url: false,
    free_tier: true,
    rag_context_tokens: 3000,
  },
  {
    id: "openai",
    label: "OpenAI",
    default_model: "gpt-4o-mini",
    key_prefix_hint: "sk-proj-... / sk-...",
    supports_custom_base_url: true,
    free_tier: false,
    rag_context_tokens: 4500,
  },
  {
    id: "anthropic",
    label: "Anthropic (Claude)",
    default_model: "claude-3-5-haiku-latest",
    key_prefix_hint: "sk-ant-...",
    supports_custom_base_url: false,
    free_tier: false,
    rag_context_tokens: 6000,
  },
  {
    id: "deepseek",
    label: "DeepSeek",
    default_model: "deepseek-chat",
    key_prefix_hint: "sk-...",
    supports_custom_base_url: false,
    free_tier: false,
    rag_context_tokens: 4500,
  },
  {
    id: "mistral",
    label: "Mistral AI",
    default_model: "mistral-small-latest",
    key_prefix_hint: "",
    supports_custom_base_url: false,
    free_tier: false,
    rag_context_tokens: 4000,
  },
  {
    id: "together",
    label: "Together AI",
    default_model: "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    key_prefix_hint: "",
    supports_custom_base_url: false,
    free_tier: false,
    rag_context_tokens: 3500,
  },
  {
    id: "xai",
    label: "xAI (Grok)",
    default_model: "grok-2-latest",
    key_prefix_hint: "xai-...",
    supports_custom_base_url: false,
    free_tier: false,
    rag_context_tokens: 4500,
  },
  {
    id: "openai-compatible",
    label: "Custom OpenAI-Compatible",
    default_model: "gpt-4o-mini",
    key_prefix_hint: "",
    supports_custom_base_url: true,
    free_tier: false,
    rag_context_tokens: 3500,
  },
];

const TAB_ITEMS: Array<{ id: Tab; label: string; icon: JSX.Element }> = [
  { id: "overview", label: "Overview", icon: <LayersIcon size={14} /> },
  { id: "structure", label: "Structure", icon: <FolderIcon size={14} /> },
  { id: "graph", label: "Graph", icon: <GraphIcon size={14} /> },
  { id: "relationships", label: "Relationships", icon: <LinkIcon size={14} /> },
  { id: "code", label: "Code", icon: <FileCodeIcon size={14} /> },
  { id: "chat", label: "Ask AI", icon: <ChatIcon size={14} /> },
  { id: "report", label: "Report", icon: <FileDownIcon size={14} /> },
];

function useRepositoryBusy(id: string | null) {
  const [pending, setPending] = useState<Record<string, boolean>>({});
  return [
    !!id && !!pending[id],
    (busy: boolean) => {
      if (id) setPending((prev) => ({ ...prev, [id]: busy }));
    },
  ] as const;
}

function loadInitialTheme(): Theme {
  try {
    const saved = localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === "light" || saved === "dark") return saved;
  } catch {
    // Ignore storage access errors.
  }
  return "light";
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
  const desktopUrl = "http://localhost:5173";
  const [inputs, setInputs] = useState(() => {
    // A hosted import can prefill a local form. Never submit from a link.
    const match = window.location.hash.match(/^#import=([\w-]+\/[\w.-]+)$/);
    return { github: match?.[1] ?? "", local: "" };
  });
  const [localImport, setLocalImport] = useState("");
  const repoInput = inputs[addMode];
  function setRepoInput(value: string) {
    setLocalImport("");
    setToast((prev) => (prev?.kind === "error" ? null : prev));
    setInputs((prev) => ({ ...prev, [addMode]: value }));
  }
  const [repoName, setRepoName] = useState("");
  const [submission, setSubmission] = useState("");
  const submitting = Boolean(submission);
  const [restarting, setRestarting] = useRepositoryBusy(selectedId);
  const [showRepoDrawer, setShowRepoDrawer] = useState(false);

  const [toast, setToast] = useState<{ kind: "info" | "ok" | "error"; text: string } | null>(null);
  const [indexingState, setIndexingState] = useState<Record<string, { jobId: string; status: string }>>({});

  const [graphByRepo, setGraphByRepo] = useState<Record<string, GraphPayload>>({});
  const [graphPending, setGraphPending] = useState<Record<string, boolean>>({});
  const loadingGraph = Boolean(selectedId && graphPending[selectedId]);

  const [chatByRepo, setChatByRepo] = useState<Record<string, ChatMessage[]>>({});
  const [question, setQuestion] = useState("");
  const [chatDraft, setChatDraft] = useState<Record<string, string>>({});
  const [summaryDraft, setSummaryDraft] = useState<Record<string, string>>({});
  const [asking, setAsking] = useRepositoryBusy(selectedId);

  const [summaryByRepo, setSummaryByRepo] = useState<Record<string, { text: string; receivedAt: number }>>({});
  const [generatingSummary, setGeneratingSummary] = useRepositoryBusy(selectedId);

  const [relationshipTarget, setRelationshipTarget] = useState<string | null>(null);
  const [targetLine, setTargetLine] = useState<number>();
  const [targetChunk, setTargetChunk] = useState<string>();
  const sessions = React.useRef(new Map<string, string>());
  const listVersion = React.useRef(0);
  const listRequest = React.useRef<Promise<RepositoryRecord[] | null> | null>(null);
  const [listStatus, setListStatus] = useState<"loading" | "ready" | "failed">("loading");
  const watching = React.useRef(new Set<string>());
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
    [repos, selectedId],
  );
  const repoMeta = useMemo(() => (selectedRepo ? parseRepositoryMeta(selectedRepo) : null), [selectedRepo]);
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
    if (cleaned.baseUrl && !/^https:\/\//i.test(cleaned.baseUrl)) {
      notify("error", "Custom model endpoints must use HTTPS.");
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
          : "Cleared custom LLM API key.",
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
      const [h, catalog] = await Promise.all([api.health(), api.getLLMProviders().catch(() => null)]);
      setHealth(h);
      if (catalog) setLlmCatalog(catalog);
    } catch {
      setHealth(null);
    }
  }

  function refreshRepos(force = false) {
    // The initial load and drawer share a request. Mutations need a newer snapshot.
    if (!force && listRequest.current) return listRequest.current;
    const version = ++listVersion.current;
    setListStatus("loading");
    const pending = api
      .listRepositories()
      .then((res) => {
        if (version !== listVersion.current) return null;
        setListStatus("ready");
        setRepos(res.repositories);
        setSelectedId((current) =>
          res.repositories.some((repo) => repo.repository_id === current)
            ? current
            : (res.repositories[0]?.repository_id ?? null),
        );
        for (const job of res.active_jobs ?? []) {
          if (res.repositories.some((repo) => repo.repository_id === job.repository_id)) {
            void pollJobUntilDone(job.job_id, job.repository_id);
          }
        }
        return res.repositories;
      })
      .catch(() => {
        if (version === listVersion.current) setListStatus("failed");
        return null;
      })
      .finally(() => {
        if (version === listVersion.current) listRequest.current = null;
      });
    listRequest.current = pending;
    return pending;
  }

  async function loadGraph(repoId: string, force = false) {
    if (!force && graphByRepo[repoId]) return;
    setGraphPending((prev) => ({ ...prev, [repoId]: true }));
    try {
      const payload = await api.getGraph(repoId);
      setGraphByRepo((prev) => ({ ...prev, [repoId]: payload }));
    } catch (err) {
      notify("error", err instanceof Error ? err.message : "Failed to load analysis graph");
    } finally {
      setGraphPending((prev) => ({ ...prev, [repoId]: false }));
    }
  }

  useEffect(() => {
    void refreshRepos().then(() => refreshHealth());
    const reconnect = () => {
      void refreshRepos().then(() => refreshHealth());
    };
    window.addEventListener("online", reconnect);
    return () => window.removeEventListener("online", reconnect);
  }, []);

  useEffect(() => {
    if (screen === "workspace" && selectedRepo?.indexed) {
      void loadGraph(selectedRepo.repository_id);
    }
  }, [screen, selectedRepo?.repository_id, selectedRepo?.indexed]);

  async function pollJobUntilDone(jobId: string, repoId: string) {
    if (watching.current.has(jobId)) return;
    watching.current.add(jobId);
    const update = (status: string) => setIndexingState((prev) => ({ ...prev, [repoId]: { jobId, status } }));
    update("queued");
    let failures = 0;
    try {
      for (let attempt = 0; attempt < 160; attempt++) {
        await new Promise((resolve) => setTimeout(resolve, Math.min(5000, 1000 + attempt * 250)));
        try {
          const job = await api.getJob(jobId);
          failures = 0;
          if (job.status === "failed") {
            notify("error", job.error || "Analysis failed. Try re-analyzing this repository.");
            return;
          }
          if (job.status === "succeeded") {
            setSummaryByRepo((prev) => ({ ...prev, [repoId]: { text: "", receivedAt: 0 } }));
            setGraphByRepo((prev) => {
              const copy = { ...prev };
              delete copy[repoId];
              return copy;
            });
            await loadGraph(repoId, true);
            const updated = (await refreshRepos(true))?.find((r) => r.repository_id === repoId);
            if (updated) {
              if (updated.chunk_count) notify("ok", "Analysis complete.");
              else notify("info", "No searchable text found. See Structure for skipped files.");
            }
            return;
          }
          update(job.progress || job.status);
        } catch (err) {
          if (++failures < 3) continue;
          notify("error", "Lost contact with the indexing job. Open Repositories to reconnect.");
          return;
        }
      }
      notify("error", "Analysis is taking longer than expected. Open Repositories to reconnect.");
    } finally {
      watching.current.delete(jobId);
      setIndexingState((prev) => {
        if (prev[repoId]?.jobId !== jobId) return prev;
        const copy = { ...prev };
        delete copy[repoId];
        return copy;
      });
    }
  }

  async function handleSubmitRepo(e: React.FormEvent) {
    e.preventDefault();
    let cleaned = repoInput.trim();
    if (submitting) return;
    setLocalImport("");
    if (addMode === "github") {
      const match = cleaned.match(/^(?:(?:https:\/\/)?github\.com\/|git@github\.com:)?([\w-]+)\/([\w.-]+)\/?$/i);
      if (!match || /^\.+$/.test(match[2])) {
        notify("error", "Enter owner/repository or the GitHub URL of the repository root.");
        return;
      }
      cleaned = "https://github.com/" + match[1] + "/" + match[2];
    } else {
      cleaned = cleaned.replace(/^"(.+)"$/, "$1");
      if (!cleaned.trim()) return notify("error", "Enter a folder path on the server.");
    }
    setSubmission("Connecting");
    setToast(null);
    try {
      let res: Awaited<ReturnType<typeof api.submitRepository>>;
      if (addMode === "github") {
        const githubId = (url: string) => url.replace(/\.git$/i, "").toLowerCase();
        // Join the initial GET before issuing a cross-origin POST. A lost
        // response can mean the server already accepted and started the job.
        for (let attempt = 0; ; attempt++) {
          if (attempt) {
            setSubmission("Reconnecting");
            await new Promise((resolve) => setTimeout(resolve, 2000 * attempt));
          }
          const current = await refreshRepos(attempt > 0);
          if (!current) {
            throw new Error(
              navigator.onLine
                ? "The analysis service is unavailable. Your link is still in the field. Retry shortly."
                : "You appear to be offline. Reconnect and press Analyze again.",
            );
          }
          const known = current.find((repo) => repo.source_url && githubId(repo.source_url) === githubId(cleaned));
          if (known) {
            setSelectedId(known.repository_id);
            setShowRepoDrawer(false);
            setScreen("workspace");
            setTab("overview");
            if (known.indexed) notify("info", "Opened the existing snapshot. Re-analyze to rebuild its index.");
            return;
          }
          if (attempt === 3)
            throw new Error("Could not confirm the analysis. Check Repositories before retrying.");
          setSubmission("Cloning");
          try {
            res = await api.submitRepository(cleaned);
            break;
          } catch (err) {
            if (!(err instanceof TransientApiError) || !navigator.onLine) throw err;
          }
        }
      } else {
        res = await api.submitLocalRepository(cleaned, repoName.trim() || undefined);
      }

      setRepoInput("");
      setRepoName("");
      setShowRepoDrawer(false);
      listVersion.current++;
      listRequest.current = null;
      setListStatus("ready");
      setRepos((prev) => [
        res.repository,
        ...prev.filter((r) => r.repository_id !== res.repository.repository_id),
      ]);
      setSelectedId(res.repository.repository_id);
      setRelationshipTarget(null);
      setCodePathSeed("");
      setTab("overview");
      setScreen("workspace");
      void refreshHealth();

      if (res.job) {
        void pollJobUntilDone(res.job.job_id, res.repository.repository_id);
      } else {
        notify("ok", "Repository registered.");
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Repository submission failed";
      if (
        addMode === "github" &&
        msg.includes("public access") &&
        !["localhost", "127.0.0.1"].includes(window.location.hostname)
      ) {
        setLocalImport(cleaned.slice("https://github.com/".length));
      }
      notify("error", msg);
    } finally {
      setSubmission("");
    }
  }

  async function handleReindex() {
    if (!selectedRepo || activeIndexing || restarting) return;
    setRestarting(true);
    try {
      const job = await api.reindexRepository(selectedRepo.repository_id, false);
      notify("info", "Re-indexing repository...");
      void pollJobUntilDone(job.job_id, selectedRepo.repository_id);
    } catch (err) {
      notify("error", err instanceof Error ? err.message : "Failed to start re-indexing");
    } finally {
      setRestarting(false);
    }
  }

  async function handleDeleteRepo(repo: RepositoryRecord) {
    if (!window.confirm(`Remove "${repo.name}" from Repolytix?`)) return;
    try {
      await api.deleteRepository(repo.repository_id);
      sessions.current.delete(repo.repository_id);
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
      const kept = repos.filter((r) => r.repository_id !== repo.repository_id);
      setRepos(kept);
      setSelectedId((current) => (current === repo.repository_id ? (kept[0]?.repository_id ?? null) : current));
      const remaining = (await refreshRepos(true)) ?? kept;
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
    if (!llmReady) {
      setQuestion(text);
      openLlmModal();
      return;
    }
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
      const session = sessions.current.get(selectedId) ?? crypto.randomUUID();
      sessions.current.set(selectedId, session);
      let live = false;
      const resp = await api.queryRag(selectedId, clean, session, llmSettings, (text) => {
        live = true;
        setChatDraft((prev) => ({ ...prev, [selectedId]: text }));
      });
      const botMsg: ChatMessage = {
        id: `a-${Date.now()}`,
        role: "assistant",
        content: resp.answer,
        response: resp,
        receivedAt: live ? undefined : Date.now(),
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
      setChatDraft((prev) => ({ ...prev, [selectedId]: "" }));
      setAsking(false);
    }
  }

  async function generateAiSummary() {
    if (!selectedId || generatingSummary) return;
    if (!llmReady) return openLlmModal();
    setGeneratingSummary(true);
    try {
      let live = false;
      const resp = await api.queryRag(
        selectedId,
        "Provide a concise architectural summary covering the repository's purpose, main entry point, key modules, and important dependency patterns.",
        crypto.randomUUID(),
        llmSettings,
        (text) => {
          live = true;
          setSummaryDraft((prev) => ({ ...prev, [selectedId]: text }));
        },
      );
      const summary = { text: resp.answer, receivedAt: live ? 0 : Date.now() };
      setSummaryByRepo((prev) => ({ ...prev, [selectedId]: summary }));
      notify("ok", "AI summary generated.");
    } catch (err) {
      notify("error", err instanceof Error ? err.message : "Could not generate AI summary");
    } finally {
      setSummaryDraft((prev) => ({ ...prev, [selectedId]: "" }));
      setGeneratingSummary(false);
    }
  }

  const jumpToRelationships = React.useCallback((nodeId: string) => {
    setRelationshipTarget(nodeId);
    setTab("relationships");
  }, []);

  const jumpToCode = React.useCallback(function jumpToCode(filePath: string, line?: number, chunk?: string) {
    setTargetLine(line);
    setTargetChunk(chunk);
    setCodePathSeed(filePath);
    setTab("code");
  }, []);

  function jumpToRag(prompt: string) {
    setTab("chat");
    setQuestion(prompt);
    if (llmReady && !asking) void sendQuestion(prompt);
    else if (!llmReady) openLlmModal();
  }

  useEffect(() => {
    if (!toast || toast.kind === "error") return;
    const timer = window.setTimeout(() => setToast(null), 2600);
    return () => window.clearTimeout(timer);
  }, [toast]);

  useEffect(() => {
    setQuestion("");
    setRelationshipTarget(null);
    setCodePathSeed("");
  }, [selectedId]);

  useEffect(() => {
    if (!showRepoDrawer && !showLlmModal) return;
    const previous = document.activeElement as HTMLElement | null;
    const modal = document.querySelector<HTMLElement>(".glass-modal");
    modal?.querySelector("input")?.focus();
    function onKey(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setShowRepoDrawer(false);
        setShowLlmModal(false);
      }
      if (event.key !== "Tab" || !modal) return;
      const items = modal.querySelectorAll<HTMLElement>("button:enabled,input:enabled,select:enabled,a[href]");
      const first = items[0],
        last = items[items.length - 1];
      if (document.activeElement === (event.shiftKey ? first : last)) {
        event.preventDefault();
        (event.shiftKey ? last : first)?.focus();
      }
    }
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onKey);
      previous?.focus();
    };
  }, [showRepoDrawer, showLlmModal]);

  useEffect(() => {
    window.scrollTo({ top: 0 });
  }, [screen, selectedId]);
  React.useLayoutEffect(() => {
    const rail = document.querySelector<HTMLElement>(".tab-rail");
    if (rail && window.scrollY > 0 && rail.getBoundingClientRect().top <= 12) {
      rail.scrollIntoView({ block: "start" });
    }
  }, [tab]);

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
      key={String(showLlmModal)}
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
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Repositories"
      onClick={() => setShowRepoDrawer(false)}
    >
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
              addMode === "github" ? "Paste a GitHub repository URL to begin analysis" : "E:\\path\\to\\repository"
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
            {submitting ? submission + "…" : "Analyze Repository"}
          </button>
        </form>

        {listStatus === "loading" && (
          <div role="status" className="row-wrap muted small">
            <LoaderCircle size={14} className="spin" />{" "}
            {repos.length ? "Refreshing repositories…" : "Loading repositories…"}
          </div>
        )}
        {listStatus === "failed" && (
          <div role="status" className="between-wrap muted small">
            <span>{repos.length ? "Showing the last available list." : "Couldn’t load repositories."}</span>
            <button type="button" className="subtle-btn small" onClick={() => void refreshRepos()}>
              <RefreshIcon size={14} /> Retry
            </button>
          </div>
        )}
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
                    disabled={!!indexingState[r.repository_id]}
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
      <span>
        {toast.text}{" "}
        {localImport && toast.text.includes("public access") && (
          <a
            href={desktopUrl + "/#import=" + localImport}
            target="_blank"
            rel="noreferrer"
            style={{ pointerEvents: "auto", color: "inherit", textDecoration: "underline" }}
          >
            Open local app
          </a>
        )}
      </span>
      <button type="button" className="icon-ghost-btn" onClick={() => setToast(null)} aria-label="Dismiss">
        <CloseIcon size={14} />
      </button>
    </div>
  ) : null;

  const tilt = React.useRef<HTMLDivElement>(null);
  const entry = React.useRef<HTMLDivElement>(null);
  if (screen === "hero") {
    const local = addMode === "local";
    return (
      <div
        className="landing"
        onPointerMove={(event) => {
          if (event.pointerType !== "mouse") return;
          const x = event.clientX / window.innerWidth - 0.5;
          const y = event.clientY / window.innerHeight - 0.5;
          tilt.current?.style.setProperty("--tilt-x", `${-y * 22}deg`);
          tilt.current?.style.setProperty("--tilt-y", `${x * 28}deg`);
          entry.current?.style.setProperty("--reflection", `${50 + x * 115}%`);
        }}
        onPointerLeave={() => {
          tilt.current?.style.removeProperty("--tilt-x");
          tilt.current?.style.removeProperty("--tilt-y");
          entry.current?.style.removeProperty("--reflection");
        }}
      >
        <AmbientBackground />
        <header className="tools">
          <button
            className="lens"
            aria-label="Repositories"
            onClick={() => {
              setShowRepoDrawer(true);
              void refreshRepos();
            }}
          >
            <History size={17} /> Repositories {repos.length > 0 && <small>{repos.length}</small>}
          </button>
          <div>
            <button className="lens" aria-label="AI settings" title="AI settings" onClick={openLlmModal}>
              <SlidersHorizontal size={17} /> <span>AI settings</span>
            </button>
            {themeToggleBtn}
          </div>
        </header>
        <main className="intro">
          <div className="signature">
            <div ref={tilt} className="tilt">
              <BrandGlyph size={128} />
            </div>
          </div>
          <h1>Repolytix</h1>
          <p>Map dependencies, explore code, and ask questions about your repository.</p>
          <form onSubmit={handleSubmitRepo}>
            <div ref={entry} className="lens entry">
              {local ? <FolderOpen size={23} /> : <GithubMark size={25} />}
              <input
                key={addMode}
                aria-label={local ? "Local repository path" : "GitHub repository URL"}
                placeholder={local ? "Folder path on the server" : "Paste a GitHub repository URL"}
                autoComplete="off"
                spellCheck={false}
                value={repoInput}
                required
                disabled={submitting}
                onChange={(e) => setRepoInput(e.target.value)}
              />
              <button disabled={submitting} type="submit">
                {submitting ? (
                  <>
                    {submission} <LoaderCircle className="spin" size={18} />
                  </>
                ) : (
                  <>
                    Analyze <ArrowUpRight size={20} />
                  </>
                )}
              </button>
            </div>
            {local && (
              <input
                className="field-input optional"
                aria-label="Display name"
                placeholder="Display name (optional)"
                value={repoName}
                onChange={(e) => setRepoName(e.target.value)}
              />
            )}
          </form>
          <div className="shortcuts">
            <button disabled={submitting} onClick={() => setAddMode(local ? "github" : "local")}>
              {local ? <LinkIcon size={16} /> : <FolderOpen size={16} />}{" "}
              {local ? "Use GitHub URL" : "Local folder"}
            </button>
            {!local && (
              <>
                <i />
                <button
                  disabled={submitting}
                  onClick={() => {
                    setRepoInput("https://github.com/pallets/flask");
                    document.querySelector<HTMLInputElement>(".entry input")?.focus();
                  }}
                >
                  <Shuffle size={15} /> Try an example
                </button>
              </>
            )}
          </div>
        </main>
        <CreatorCredit />
        {toastBanner}
        {llmModal}
        {repoDrawer}
      </div>
    );
  }

  // 2. REPOSITORY NOT FOUND STATE
  // ============================================================
  if (screen === "not_found" || !selectedRepo) {
    return (
      <div className="workspace-page">
        <AmbientBackground subtle />
        <main className="centered-shell">
          <div className="hero-corners static-strip no-print">
            <button type="button" className="brand-inline" onClick={() => setScreen("hero")}>
              <BrandGlyph size={22} />
              <span>Repolytix</span>
            </button>
            <div className="hero-corner-actions">{themeToggleBtn}</div>
          </div>

          <section className="glass-panel empty-hero-card">
            <div className="hero-badge inline-badge">404 · Not Found</div>
            <h2>Repository not found</h2>
            <p className="muted">
              The selected repository is unavailable or may have been cleared after a server restart. Submit a
              GitHub repository URL to analyze it again.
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
          <CreatorCredit />
        </main>
        {toastBanner}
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
      <AmbientBackground subtle />

      {toastBanner}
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
              aria-label="Repositories"
              onClick={() => {
                setShowRepoDrawer(true);
                void refreshRepos();
              }}
            >
              <FolderIcon size={14} />
              <span>Repositories ({repos.length})</span>
            </button>
            <button type="button" className="glass-pill-btn" aria-label="AI settings" onClick={openLlmModal}>
              <KeyIcon size={14} />
              <span>{hasUserKey ? activeUserProvider?.id || "BYOK" : "AI settings"}</span>
            </button>
            {themeToggleBtn}
          </div>
        </header>

        {/* Centered repository identity header */}
        <section className="glass-panel repo-banner no-print">
          <div className="repo-banner-main">
            <div className="row-wrap">
              <span className="pill neutral mono">
                <GitBranchIcon size={12} /> {repoMeta?.branch || "default"}
              </span>
              <span className={`pill ${activeIndexing ? "info" : selectedRepo.indexed ? "ok" : "warn"}`}>
                {activeIndexing ? "Analyzing…" : selectedRepo.indexed ? "Analysis Ready" : "Pending Index"}
              </span>
              {selectedRepo.last_indexed_at && (
                <time className="muted small" dateTime={selectedRepo.last_indexed_at}>
                  Indexed {new Date(selectedRepo.last_indexed_at).toLocaleString()}
                </time>
              )}
            </div>

            <h1 className="repo-title">
              {repoMeta?.owner && <span className="repo-owner">{repoMeta.owner} / </span>}
              {repoMeta?.name || selectedRepo.name}
            </h1>
            {selectedRepo.source_url ? (
              <a className="repo-link" href={repoMeta?.displayUrl} target="_blank" rel="noreferrer">
                View on GitHub <ArrowUpRight size={14} />
              </a>
            ) : (
              <p className="muted mono small break repo-url">{repoMeta?.displayUrl}</p>
            )}
          </div>

          <div className="repo-banner-actions">
            <button
              type="button"
              className="subtle-btn"
              onClick={() => void handleReindex()}
              disabled={Boolean(activeIndexing) || restarting}
            >
              <RefreshIcon size={14} />
              <span>Re-analyze</span>
            </button>
            <button
              type="button"
              className="primary-btn compact"
              aria-label="Repositories"
              onClick={() => {
                setShowRepoDrawer(true);
                void refreshRepos();
              }}
            >
              Add repository
            </button>
          </div>
        </section>

        {/* Centered floating tab bar */}
        <GlassRail current={tab} label="Analysis views">
          {TAB_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              className={`tab-pill ${tab === item.id ? "active" : ""}`}
              aria-current={tab === item.id ? "page" : undefined}
              onClick={() => {
                if (item.id === "code" && tab !== "code") setCodePathSeed("");
                setTab(item.id);
              }}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          ))}
        </GlassRail>

        {/* Processing / Indexing state */}
        {activeIndexing ? (
          <section className="glass-panel processing-card">
            <div className="processing-head">
              <div className="spinner-ring" />
              <div>
                <h3>Analyzing {repoMeta?.name || selectedRepo.name}</h3>
                <p className="muted small">You can open another repository while this runs.</p>
              </div>
            </div>
            <p role="status" className="muted small">
              {activeIndexing.status === "queued"
                ? "Waiting for an analysis worker…"
                : activeIndexing.status === "running"
                  ? "Indexing files and resolving dependencies…"
                  : activeIndexing.status}
            </p>
          </section>
        ) : !selectedRepo.indexed ? (
          <section className="glass-panel empty-hero-card">
            <h3>Waiting to index</h3>
            <p className="muted small">
              This repository hasn&apos;t completed indexing yet. Trigger analysis to unlock structure, graphs,
              code search, and RAG chat.
            </p>
            <button type="button" className="primary-btn compact" onClick={() => void handleReindex()}>
              Analyze Repository
            </button>
          </section>
        ) : !activeGraph && tab !== "code" && tab !== "chat" ? (
          <section className="glass-panel empty-hero-card">
            {loadingGraph ? (
              "Loading analysis…"
            ) : (
              <>
                <h3>Analysis unavailable</h3>
                <button className="subtle-btn" onClick={() => void loadGraph(selectedRepo.repository_id, true)}>
                  Retry
                </button>
              </>
            )}
          </section>
        ) : (
          <main key={selectedId + tab} className="tab-content">
            {tab !== "overview" && (
              <header className="view-intro no-print">
                <h2>
                  {
                    {
                      structure: "File tree",
                      graph: "Dependency graph",
                      relationships: "Module relationships",
                      code: "Code search",
                      chat: "Ask about the code",
                      report: "Repository report",
                    }[tab]
                  }
                </h2>
                <p>
                  {
                    {
                      structure: "Select a file to inspect imports or read its code.",
                      graph:
                        "Drag nodes to arrange them. Click a module to trace its imports and dependents. Drag open space to pan, scroll or pinch to zoom.",
                      relationships: "Choose a module to explore its definitions, imports and dependents.",
                      code: "Search by name or concept. Narrow results by path or symbol type.",
                      chat: "Follow the citations in each answer to check the source.",
                      report: "Review the results, then export Markdown or save a PDF through print preview.",
                    }[tab]
                  }
                </p>
              </header>
            )}
            {tab === "overview" && activeGraph && (
              <Overview
                graph={activeGraph}
                info={insights}
                chunks={selectedRepo.chunk_count}
                open={(view) => {
                  if (view === "code") setCodePathSeed("");
                  setTab(view);
                }}
                inspect={jumpToRelationships}
                code={jumpToCode}
                summary={summaryDraft[selectedRepo.repository_id] || activeSummary?.text || null}
                receivedAt={summaryDraft[selectedRepo.repository_id] ? 0 : activeSummary?.receivedAt}
                generate={() => void generateAiSummary()}
                busy={generatingSummary}
                ready={llmReady}
              />
            )}
            {tab === "structure" &&
              (loadingGraph && !activeGraph ? (
                <div className="glass-panel empty-inline tall">Loading repository structure…</div>
              ) : !activeGraph ? (
                <div className="glass-panel empty-inline tall">No structure data available yet.</div>
              ) : (
                <StructureExplorer
                  files={insights.fileNodes}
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
                <DependencyGraphView data={activeGraph} onInspectRelationships={jumpToRelationships} />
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
                targetLine={targetLine}
                targetChunk={targetChunk}
                onNotify={notify}
                onAskRag={jumpToRag}
              />
            )}

            {tab === "chat" && (
              <RagChatView
                nodes={insights.fileNodes}
                repoName={repoMeta?.name || selectedRepo.name}
                draft={chatDraft[selectedRepo.repository_id]}
                messages={activeMessages}
                question={question}
                asking={asking}
                llmReady={llmReady}
                activeLlmLabel={activeLlmLabel}
                onQuestionChange={setQuestion}
                onSend={(t) => void sendQuestion(t)}
                onClear={() => {
                  sessions.current.delete(selectedRepo.repository_id);
                  setChatByRepo((prev) => ({ ...prev, [selectedRepo.repository_id]: [] }));
                }}
                onOpenLlmSettings={openLlmModal}
                onOpenCitation={jumpToCode}
              />
            )}

            {tab === "report" && (
              <ReportSummaryView
                inspect={jumpToRelationships}
                onOpenCitation={jumpToCode}
                repo={selectedRepo}
                graph={activeGraph}
                insights={insights}
                aiSummary={summaryDraft[selectedRepo.repository_id] || activeSummary?.text || null}
                receivedAt={summaryDraft[selectedRepo.repository_id] ? 0 : activeSummary?.receivedAt}
                generatingSummary={generatingSummary}
                llmReady={llmReady}
                onGenerateSummary={() => void generateAiSummary()}
              />
            )}
          </main>
        )}
        <CreatorCredit />
      </div>

      {llmModal}
      {repoDrawer}
    </div>
  );
}
