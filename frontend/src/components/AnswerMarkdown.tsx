import { memo, Children, type ReactNode, useMemo } from "react";
import Markdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import type { GraphNode } from "../api";
import { AnswerFrame, CodeBlock } from "./AnswerFrame";
import "./AnswerMarkdown.css";

interface Props {
  text: string;
  receivedAt?: number;
  streaming?: boolean;
  nodes: GraphNode[];
  onOpen: (path: string, line?: number) => void;
}

export const AnswerMarkdown = memo(function AnswerMarkdown({ text, nodes, onOpen, receivedAt, streaming }: Props) {
  const files = useMemo(
    () =>
      new Set(
        nodes
          .filter((node) => node.dependency_kind !== "Metadata only")
          .map((node) => node.file_path)
          .filter(Boolean),
      ),
    [nodes],
  );

  // Completed streams and old messages only need ordinary text nodes.
  const animateWords = streaming || !!receivedAt;
  const components = useMemo<Components>(() => {
    function words(value: string) {
      if (!animateWords) return value;
      return value.match(/\s*\S+\s*|\s+/g)?.map((token, i) => (
        <span key={i} data-word="">
          {token}
        </span>
      ));
    }

    function tokens(children: ReactNode) {
      return Children.map(children, (child) => (typeof child === "string" ? words(child) : child));
    }

    // Only link known repository paths in prose. Leave examples and code blocks literal.
    function withSources(children: ReactNode) {
      return Children.map(children, (child) => {
        if (typeof child !== "string") return child;
        return child.split(/(\[[^\[\]\n]+\])/g).map((part, i) => {
          if (i % 2 === 0) return <span key={i}>{words(part)}</span>;
          const refs = part.slice(1, -1).split(/(,\s*)/);
          return (
            <span key={i} data-word="">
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

    return {
      pre: CodeBlock,
      code: ({ children, className }) => <code className={className}>{tokens(children)}</code>,
      strong: ({ children }) => <strong>{tokens(children)}</strong>,
      em: ({ children }) => <em>{tokens(children)}</em>,
      del: ({ children }) => <del>{tokens(children)}</del>,
      th: ({ children }) => <th>{tokens(children)}</th>,
      h1: ({ children }) => <h1>{tokens(children)}</h1>,
      h2: ({ children }) => <h2>{tokens(children)}</h2>,
      h3: ({ children }) => <h3>{tokens(children)}</h3>,
      h4: ({ children }) => <h4>{tokens(children)}</h4>,
      h5: ({ children }) => <h5>{tokens(children)}</h5>,
      h6: ({ children }) => <h6>{tokens(children)}</h6>,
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
            {tokens(children)}
          </a>
        ) : (
          <>{tokens(children)}</>
        ),
      img: ({ alt }) => <>{alt}</>,
    };
  }, [files, onOpen, animateWords]);
  return (
    <AnswerFrame text={text} receivedAt={receivedAt} streaming={streaming}>
      <Markdown skipHtml remarkPlugins={[remarkGfm]} components={components}>
        {text}
      </Markdown>
    </AnswerFrame>
  );
});
