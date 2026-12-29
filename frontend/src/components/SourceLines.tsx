import { useMemo, memo, type ReactNode } from "react";
import Prism from "prismjs";
import "prismjs/components/prism-python";
import "prismjs/components/prism-typescript";
import "prismjs/components/prism-rust";
import "prismjs/components/prism-go";
import "prismjs/components/prism-java";
import "prismjs/components/prism-c";
import "prismjs/components/prism-cpp";
import "prismjs/components/prism-csharp";
import "prismjs/components/prism-sql";
import "prismjs/components/prism-toml";
import "prismjs/components/prism-yaml";
import "prismjs/components/prism-json";
import "prismjs/components/prism-bash";
import "prismjs/components/prism-ruby";
import "prismjs/components/prism-kotlin";
import type { RetrievalHit } from "../api";

const grammars: Record<string, string> = {
  rs: "rust",
  go: "go",
  java: "java",
  c: "c",
  h: "c",
  cpp: "cpp",
  hpp: "cpp",
  cc: "cpp",
  cs: "csharp",
  sql: "sql",
  toml: "toml",
  yml: "yaml",
  yaml: "yaml",
  json: "json",
  sh: "bash",
  bash: "bash",
  rb: "ruby",
  kt: "kotlin",
  kts: "kotlin",
  py: "python",
  pyi: "python",
  js: "javascript",
  jsx: "javascript",
  ts: "typescript",
  tsx: "typescript",
  css: "css",
  html: "markup",
};

// Tokenize the whole chunk first to preserve multi-line strings and indentation.
// React renders the source as text even when the repository contains HTML.
function highlight(hit: RetrievalHit) {
  const grammar = Prism.languages[grammars[hit.file_path.split(".").pop() ?? ""]];
  const lines: ReactNode[][] = [[]];
  function append(token: Prism.TokenStream, kind = "") {
    if (Array.isArray(token)) {
      token.forEach((part) => append(part, kind));
      return;
    }
    if (typeof token !== "string") {
      append(token.content, token.type);
      return;
    }
    token.split("\n").forEach((part, i) => {
      if (i) lines.push([]);
      const row = lines[lines.length - 1];
      if (part)
        row.push(
          kind ? (
            <span key={row.length} className={"token " + kind}>
              {part}
            </span>
          ) : (
            part
          ),
        );
    });
  }
  append(grammar && hit.content.length < 64000 ? Prism.tokenize(hit.content, grammar) : hit.content);
  return lines;
}
export const SourceLines = memo(function SourceLines({ hit, line }: { hit: RetrievalHit; line?: number }) {
  const rows = useMemo(() => highlight(hit), [hit]);
  return (
    <pre className="code-viewer mono" tabIndex={0} aria-label={hit.file_path}>
      {rows.map((content, i) => (
        <span key={i} className={line === hit.start_line + i ? "code-line cited" : "code-line"}>
          <span className="line-no">{hit.start_line + i}</span>
          <span>{content}</span>
        </span>
      ))}
    </pre>
  );
});
