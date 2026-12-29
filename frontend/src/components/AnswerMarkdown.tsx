import { Children, type ReactNode, useMemo } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { GraphNode } from "../api";
import "./AnswerMarkdown.css";

interface Props {
  text: string;
  nodes: GraphNode[];
  onOpen: (path: string, line?: number) => void;
}

export function AnswerMarkdown({ text, nodes, onOpen }: Props) {
  const files = useMemo(() => new Set(nodes.map((node) => node.file_path).filter(Boolean)), [nodes]);

  // Only link known repository paths in prose. Leave examples and code blocks literal.
  function withSources(children: ReactNode) {
    return Children.map(children, (child) => {
      if (typeof child !== "string") return child;
      return child.split(/(\[[^\[\]\n]+\])/g).map((part, i) => {
        if (i % 2 === 0) return part;
        const refs = part.slice(1, -1).split(/(,\s*)/);
        return (
          <span key={i}>
            [
            {refs.map((ref, j) => {
              if (j % 2 === 1) return ref;
              const match = ref.match(/^(.+?):L?(\d+)(?:[-–]L?\d+)?$/);
              const path = match?.[1].replace(/^\.\//, "");
              const line = Number(match?.[2]);
              return (
                <span key={j}>
                  {path && files.has(path) && line > 0 ? (
                    <button
                      type="button"
                      className="answer-source"
                      title={`Open ${path} at line ${line}`}
                      onClick={() => onOpen(path, line)}
                    >
                      {ref}
                    </button>
                  ) : (
                    ref
                  )}
                </span>
              );
            })}
            ]
          </span>
        );
      });
    });
  }

  return (
    <div className="answer-markdown">
      <Markdown
        skipHtml
        remarkPlugins={[remarkGfm]}
        components={{
          p: ({ children }) => <p>{withSources(children)}</p>,
          li: ({ children }) => <li>{withSources(children)}</li>,
          td: ({ children }) => <td>{withSources(children)}</td>,
          table: ({ children }) => (
            <div className="answer-table">
              <table>{children}</table>
            </div>
          ),
          a: ({ href, children }) =>
            href && /^https?:\/\//i.test(href) ? (
              <a href={href} target="_blank" rel="noopener noreferrer">
                {children}
              </a>
            ) : (
              <>{children}</>
            ),
          img: ({ alt }) => <>{alt}</>,
        }}
      >
        {text}
      </Markdown>
    </div>
  );
}
