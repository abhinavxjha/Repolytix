import { Check, Copy, FastForward } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";

export function CopyButton({ label, read }: { label: string; read: () => string }) {
  const [status, setStatus] = useState("");
  useEffect(() => {
    if (!status) return;
    const timer = window.setTimeout(() => setStatus(""), 2000);
    return () => clearTimeout(timer);
  }, [status]);

  async function copy() {
    try {
      await navigator.clipboard.writeText(read());
      setStatus("Copied");
    } catch {
      setStatus("Copy failed");
    }
  }

  return (
    <button className="answer-action" type="button" onClick={copy} aria-live="polite">
      {status === "Copied" ? <Check size={14} /> : <Copy size={14} />}
      {status || label}
    </button>
  );
}

export function CodeBlock({ children }: { children?: ReactNode }) {
  const pre = useRef<HTMLPreElement>(null);
  return (
    <div className="answer-block">
      <div className="answer-tools no-print">
        <CopyButton label="Copy code" read={() => pre.current?.textContent ?? ""} />
      </div>
      <pre ref={pre}>{children}</pre>
    </div>
  );
}

// Reveal an already parsed answer so incomplete Markdown never flashes on screen.
export function AnswerFrame({
  text,
  receivedAt,
  streaming,
  children,
}: {
  text: string;
  receivedAt?: number;
  streaming?: boolean;
  children: ReactNode;
}) {
  const root = useRef<HTMLDivElement>(null);
  const [playing, setPlaying] = useState(
    () =>
      !!receivedAt &&
      Date.now() - receivedAt < 500 &&
      !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  );

  useLayoutEffect(() => {
    if (!playing || !receivedAt || !root.current) return;
    const words = root.current.querySelectorAll<HTMLElement>("[data-word]");
    const list = root.current.closest(".chat-scroll");
    const interval = Math.min(40, 12000 / Math.max(1, words.length));
    let shown = 0;
    let frame = 0;
    const started = receivedAt;
    function reveal() {
      const end = Math.min(words.length, Math.floor((Date.now() - started) / interval) + 1);
      if (shown < end) {
        const follow = list && list.scrollHeight - list.scrollTop - list.clientHeight < 48;
        for (; shown < end; shown++) words[shown].classList.add("revealed");
        if (follow && list) list.scrollTop = list.scrollHeight;
      }
      if (Date.now() - started >= words.length * interval + 180) setPlaying(false);
      else frame = requestAnimationFrame(reveal);
    }
    reveal();
    const finish = () => setPlaying(false);
    window.addEventListener("beforeprint", finish);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("beforeprint", finish);
    };
  }, [playing, receivedAt, children]);

  return (
    <div className={streaming ? "answer-frame live-answer" : "answer-frame"}>
      <div className="answer-tools no-print">
        {streaming && (
          <span className="answer-live">
            <span className="pulse-dot" /> Generating…
          </span>
        )}
        {playing && (
          <button type="button" className="answer-action" onClick={() => setPlaying(false)}>
            <FastForward size={14} /> Show all
          </button>
        )}
        <CopyButton label="Copy response" read={() => text} />
      </div>
      <div
        ref={root}
        className={playing ? "answer-markdown revealing" : "answer-markdown"}
        aria-busy={playing || !!streaming}
      >
        {children}
      </div>
    </div>
  );
}
