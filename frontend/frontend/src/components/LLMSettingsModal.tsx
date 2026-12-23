import React, { useState } from "react";
import { detectProviderFromKey, LLMProviderInfo, UserLLMSettings } from "../api";
import { CloseIcon } from "./Icons";

interface Props {
  open: boolean;
  draft: UserLLMSettings;
  onDraftChange: React.Dispatch<React.SetStateAction<UserLLMSettings>>;
  providers: LLMProviderInfo[];
  hasUserKey: boolean;
  defaultConfigured: boolean;
  activeLlmLabel: string;
  llmReady: boolean;
  onClose: () => void;
  onSave: (e: React.FormEvent) => void;
  onReset: () => void;
}

export function LLMSettingsModal({
  open,
  draft,
  onDraftChange,
  providers,
  hasUserKey,
  defaultConfigured,
  activeLlmLabel,
  llmReady,
  onClose,
  onSave,
  onReset,
}: Props) {
  const [showRawKey, setShowRawKey] = useState(false);
  if (!open) return null;

  const detectedProvider = detectProviderFromKey(draft.apiKey);
  const effectiveProviderId = draft.provider !== "auto" ? draft.provider : detectedProvider;
  const effectiveProvider = providers.find((p) => p.id === effectiveProviderId) || null;

  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-labelledby="llm-modal-title">
      <form className="glass-modal" onClick={(e) => e.stopPropagation()} onSubmit={onSave}>
        <div className="modal-head">
          <div>
            <h3 id="llm-modal-title">LLM Provider Settings</h3>
            <p className="muted small">
              Use the configured server default or enter your own API key from any supported provider.
            </p>
          </div>
          <button type="button" className="icon-ghost-btn" onClick={onClose} aria-label="Close settings">
            <CloseIcon size={16} />
          </button>
        </div>

        <div className={`status-banner ${llmReady ? "ok" : "warn"}`}>
          <span className={`dot-indicator ${llmReady ? "online" : "warn"}`} />
          <div>
            <strong>{activeLlmLabel}</strong>
            <div className="muted small">
              {hasUserKey
                ? "Your key overrides the default for RAG Q&A requests only."
                : defaultConfigured
                ? "Leave API Key blank to keep using the website's default LLM."
                : "No server default is configured. Paste your own API key to enable RAG Q&A."}
            </div>
          </div>
        </div>

        <label className="field-group">
          <span className="field-label">Your LLM API Key (optional)</span>
          <div className="input-row">
            <input
              className="field-input grow mono"
              type={showRawKey ? "text" : "password"}
              placeholder="Paste AIza..., gsk_..., sk-or-..., sk-ant-..., sk-..."
              value={draft.apiKey}
              onChange={(e) => onDraftChange((d) => ({ ...d, apiKey: e.target.value }))}
              autoComplete="off"
              spellCheck={false}
            />
            <button
              type="button"
              className="subtle-btn"
              onClick={() => setShowRawKey((v) => !v)}
            >
              {showRawKey ? "Hide" : "Show"}
            </button>
          </div>
          {draft.apiKey.trim() && draft.provider === "auto" && (
            <span className={`detect-note ${detectedProvider ? "ok" : "warn"}`}>
              {detectedProvider
                ? `Auto-detected: ${effectiveProvider?.label || detectedProvider} (RAG budget: ${effectiveProvider?.rag_context_tokens ?? "auto"} tokens)`
                : "Prefix not recognized — select a provider manually below."}
            </span>
          )}
        </label>

        <div className="two-col-grid">
          <label className="field-group">
            <span className="field-label">Provider</span>
            <select
              className="field-input"
              value={draft.provider}
              onChange={(e) => onDraftChange((d) => ({ ...d, provider: e.target.value }))}
            >
              <option value="auto">Auto-detect from key</option>
              {providers.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}
                  {p.free_tier ? " (Free Tier)" : ""}
                </option>
              ))}
            </select>
          </label>

          <label className="field-group">
            <span className="field-label">Model Override (optional)</span>
            <input
              className="field-input mono"
              type="text"
              placeholder={effectiveProvider?.default_model || "provider default"}
              value={draft.model}
              onChange={(e) => onDraftChange((d) => ({ ...d, model: e.target.value }))}
            />
          </label>
        </div>

        {(draft.provider === "openai-compatible" ||
          draft.provider === "openai" ||
          Boolean(draft.baseUrl)) && (
          <label className="field-group">
            <span className="field-label">Custom Base URL (HTTPS, optional)</span>
            <input
              className="field-input mono"
              type="url"
              placeholder="https://api.example.com/v1"
              value={draft.baseUrl}
              onChange={(e) => onDraftChange((d) => ({ ...d, baseUrl: e.target.value }))}
            />
          </label>
        )}

        <p className="muted small privacy-note">
          Stored only in this browser tab (<code>sessionStorage</code>), sent per chat request,
          and never persisted or logged on the server. Using <code>sk-...</code> for DeepSeek?
          Pick DeepSeek explicitly above.
        </p>

        <div className="modal-actions">
          <button type="button" className="subtle-btn" onClick={onReset}>
            {defaultConfigured ? "Use Server Default" : "Clear Key"}
          </button>
          <button type="submit" className="primary-btn compact">
            Save Settings
          </button>
        </div>
      </form>
    </div>
  );
}

