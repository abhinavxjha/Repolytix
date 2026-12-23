import React, { useEffect, useRef } from "react";
import { RAGResponse } from "../api";
import { ArrowRightIcon, KeyIcon, SparkleIcon } from "./Icons";

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  response?: RAGResponse;
}

const STARTER_PROMPTS = [
  "Summarize the architecture and main entry point of this repository.",
  "Where are errors and exceptions handled?",
  "How do the core modules depend on each other?",
  "Are there any circular dependencies or risky hotspots?",
];

interface Props {
  repoName: string;
  messages: ChatMessage[];
  question: string;
  asking: boolean;
  llmReady: boolean;
  activeLlmLabel: string;
  onQuestionChange: (v: string) => void;
  onSend: (text: string) => void;
  onClear: () => void;
  onOpenLlmSettings: () => void;
  onOpenCitation: (filePath: string) => void;
}

export function RagChatView({
  repoName,
  messages,
  question,
  asking,
  llmReady,
  activeLlmLabel,
  onQuestionChange,
  onSend,
  onClear,
  onOpenLlmSettings,
  onOpenCitation,
}: Props) {
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, asking]);

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    onSend(question);
  }

  return (
    <div className="glass-panel chat-container">
      <div className="chat-top">
        <div className="row-wrap">
          <span className="muted small">
            Grounded Q&amp;A for <strong className="text-main">{repoName}</strong>
          </span>
          <button
            type="button"
            className={`status-pill clickable ${llmReady ? "ok" : "warn"}`}
            onClick={onOpenLlmSettings}
            title="Configure default or bring-your-own LLM API key"
          >
            <KeyIcon size={12} />
            {activeLlmLabel}
          </button>
        </div>
        {messages.length > 0 && (
          <button type="button" className="link-btn small" onClick={onClear}>
            Clear chat
          </button>
        )}
      </div>

      <div className="chat-scroll">
        {messages.length === 0 ? (
          <div className="chat-empty">
            <div className="hero-badge inline-badge">
              <SparkleIcon size={13} /> Citation-Verified RAG
            </div>
            <h3>Ask anything about {repoName}</h3>
            <p className="muted small">
              Answers are grounded strictly in indexed repository code with clickable file and line citations.
            </p>
            <div className="starter-grid">
              {STARTER_PROMPTS.map((p) => (
                <button
                  key={p}
                  type="button"
                  className="starter-card"
                  onClick={() => onSend(p)}
                >
                  {p}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((m) => (
            <div key={m.id} className={`chat-msg ${m.role}`}>
              <div className="chat-bubble">
                {m.response && (
                  <div className="row-wrap badge-bar">
                    <span className={`pill ${m.response.grounding.is_grounded ? "ok" : "warn"}`}>
                      {m.response.refused
                        ? "Insufficient Context"
                        : m.response.grounding.is_grounded
                        ? "Grounded"
                        : "Verify Citations"}{" "}
                      ({Math.round(m.response.grounding.grounding_score * 100)}%)
                    </span>
                    <span className="muted small mono">
                      {m.response.provider_name} · {m.response.model_name}
                      {m.response.key_source
                        ? ` · ${m.response.key_source === "user" ? "your key" : "default"}`
                        : ""}{" "}
                      · {Math.round(m.response.elapsed_ms)}ms
                    </span>
                  </div>
                )}

                <pre className="chat-text">{m.content}</pre>

                {m.response && m.response.grounding.citations.length > 0 && (
                  <div className="citation-list">
                    {m.response.grounding.citations.map((c) => (
                      <button
                        key={c.raw_text}
                        type="button"
                        className={`cite-pill mono ${c.is_valid ? "ok" : "warn"}`}
                        title={c.reason || `Open ${c.file_path} in Code Navigation`}
                        onClick={() => onOpenCitation(c.file_path)}
                      >
                        {c.raw_text}
                      </button>
                    ))}
                  </div>
                )}

                {m.response && m.response.grounding.warnings.length > 0 && (
                  <div className="warn-notes">
                    {m.response.grounding.warnings.map((w, i) => (
                      <div key={i} className="muted small">
                        ⚠ {w}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          ))
        )}

        {asking && (
          <div className="chat-msg assistant">
            <div className="chat-bubble typing-bubble">
              <span className="pulse-dot" /> Retrieving context &amp; composing grounded answer…
            </div>
          </div>
        )}
        <div ref={endRef} />
      </div>

      <form className="chat-composer" onSubmit={handleSubmit}>
        <input
          className="field-input grow"
          placeholder={
            llmReady
              ? "Ask a grounded question about this codebase..."
              : "Set an LLM API key first, or ask once configured..."
          }
          value={question}
          onChange={(e) => onQuestionChange(e.target.value)}
          disabled={asking}
        />
        <button
          type="submit"
          className="primary-btn compact"
          disabled={asking || !question.trim()}
        >
          <span>{asking ? "Thinking" : "Ask"}</span>
          <ArrowRightIcon size={14} />
        </button>
      </form>
    </div>
  );
}

