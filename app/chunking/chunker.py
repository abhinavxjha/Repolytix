from __future__ import annotations

import bisect
import hashlib
import re
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from app.analysis.scripts import script_language, script_symbols
from app.analysis.models import (
    DependencyAnalysisResult,
    DependencyKind,
    ResolutionStatus,
)
from app.chunking.models import (
    ChunkKind,
    ChunkStatistics,
    ChunkingConfig,
    ChunkingError,
    ChunkingResult,
    CodeChunk,
)
from app.ingestion.inspector import (
    RepositoryInspectionError,
    RepositoryInspector,
    RepositoryReport,
)
from app.parsing.parser import ParseResult, ParserError, ParserService
from app.parsing.symbol_extractor import ExtractionResult, Symbol, SymbolExtractor


_PYTHON_EXTENSIONS = frozenset({".py", ".pyi", ".pyw"})


class _LineIndex:
    """Fast O(log L) mapping from UTF-8 byte offsets to 1-based line numbers."""

    def __init__(self, source_bytes: bytes) -> None:
        self._length = len(source_bytes)
        self._newlines = [
            idx for idx, byte in enumerate(source_bytes) if byte == ord("\n")
        ]

    def line_for_byte(self, byte_offset: int) -> int:
        clamped = max(0, min(byte_offset, self._length))
        return bisect.bisect_left(self._newlines, clamped) + 1


class SemanticCodeChunker:
    """
    Transform parsed source files into structurally grounded, context-preserving
    `CodeChunk` records suitable for embeddings and hybrid retrieval.

    Reuses existing `RepositoryInspector`, `ParserService`, `SymbolExtractor`,
    and optional `DependencyAnalysisResult` outputs without duplicate parsing.
    """

    def __init__(
        self,
        config: ChunkingConfig | None = None,
        inspector: RepositoryInspector | None = None,
        parser: ParserService | None = None,
        symbol_extractor: SymbolExtractor | None = None,
    ) -> None:
        self._config = config or ChunkingConfig()
        self._inspector = inspector or RepositoryInspector()
        self._parser = parser or ParserService()
        self._symbol_extractor = symbol_extractor or SymbolExtractor()

    @property
    def config(self) -> ChunkingConfig:
        """Return the active chunking configuration."""
        return self._config

    # --------------------------------------------------------
    # Public API
    # --------------------------------------------------------

    def chunk_repository(
        self,
        repository_path: str | Path,
        dependency_result: DependencyAnalysisResult | None = None,
    ) -> ChunkingResult:
        """Inspect and semantically chunk all Python files in a repository."""
        try:
            report = self._inspector.inspect(repository_path)
        except RepositoryInspectionError as exc:
            raise ChunkingError(
                f"Failed to inspect repository for chunking: {exc}"
            ) from exc

        return self.chunk_from_report(
            report=report,
            dependency_result=dependency_result,
        )

    def chunk_from_report(
        self,
        report: RepositoryReport,
        dependency_result: DependencyAnalysisResult | None = None,
        *, include_text: bool = False,
    ) -> ChunkingResult:
        """Chunk all supported source files from an existing RepositoryReport."""
        try:
            repo_root = Path(report.root).expanduser().resolve(strict=True)
        except (OSError, RuntimeError, TypeError) as exc:
            raise ChunkingError(
                f"Repository root could not be resolved: {exc}"
            ) from exc

        if not repo_root.is_dir():
            raise ChunkingError(f"Repository root is not a directory: {repo_root}")

        dep_context = self._build_dependency_context(dependency_result)
        companion_stubs = (
            self._collect_companion_stubs(dependency_result)
            if self._config.skip_companion_stubs
            else frozenset()
        )

        all_chunks: list[CodeChunk] = []
        skipped_files: list[str] = []
        chunked_files = 0
        total_files = 0

        for source_file in sorted(report.source_files, key=lambda sf: sf.path):
            rel_path = source_file.path.replace("\\", "/")
            suffix = Path(rel_path).suffix.lower()

            language = script_language(rel_path) or "python"
            if language == "python" and source_file.language != "Python" and suffix not in _PYTHON_EXTENSIONS:
                if include_text:
                    total_files += 1
                    data = self._read_repository_file(repo_root, rel_path)
                    all_chunks.extend(self._text_chunks(rel_path, source_file.language.lower(), data,
                                                        dep_context.get(rel_path, (None, (), ()))))
                    chunked_files += 1
                else:
                    skipped_files.append(rel_path)
                continue

            if rel_path in companion_stubs and not include_text:
                skipped_files.append(rel_path)
                continue

            total_files += 1
            source_bytes = self._read_repository_file(repo_root, rel_path)

            try:
                parse_result = self._parser.parse(source_bytes, language)
            except ParserError as exc:
                raise ChunkingError(f"Failed to parse '{rel_path}': {exc}") from exc

            extraction = (self._symbol_extractor.extract(parse_result) if language == "python"
                          else script_symbols(parse_result))
            module_name, internal_deps, external_deps = dep_context.get(
                rel_path,
                (None, (), ()),
            )

            file_chunks = self.chunk_file(
                file_path=rel_path,
                source=source_bytes,
                language=language,
                parse_result=parse_result,
                extraction=extraction,
                module_name=module_name,
                internal_dependencies=internal_deps,
                external_dependencies=external_deps,
            )
            all_chunks.extend(file_chunks)
            chunked_files += 1

        final_chunks, deduplicated_count = self._finalize_chunks(all_chunks)
        statistics = self._compute_statistics(
            total_files=total_files,
            chunked_files=chunked_files,
            skipped_files=len(skipped_files),
            chunks=final_chunks,
            deduplicated_count=deduplicated_count,
        )

        return ChunkingResult(
            repository_root=str(repo_root),
            chunks=final_chunks,
            skipped_files=tuple(sorted(skipped_files)),
            statistics=statistics,
        )

    def _text_chunks(self, path, language, data, context):
        """Keep source coordinates, including long lines and multi-byte characters."""
        module, internal, external = context
        offset, line = 0, 1
        declaration = re.compile(
            r"(?m)^[ \t]*(?:(?:pub(?:\([^)]*\))?|export|public|private|static|async|open)\s+)*"
            r"(fn|func|function|def|fun|struct|class|enum|trait|interface|impl|type)\s+(\w+)")
        while offset < len(data):
            end = min(offset + 3800, len(data))
            if end < len(data):
                boundary = data.rfind(b"\n", offset + 1600, end)
                if boundary >= 0:
                    end = boundary + 1
                else:
                    while data[end] & 192 == 128:
                        end -= 1
            content = data[offset:end].decode("utf8")
            next_line = line + content.count("\n")
            if content.strip():
                match = declaration.search(content) if module else None
                kind = ChunkKind.MODULE_CODE
                symbol = None
                if match:
                    symbol = match[2]
                    kind = (ChunkKind.FUNCTION if match[1] in {"fn", "func", "function", "def", "fun"}
                            else ChunkKind.CLASS)
                yield self._create_chunk(
                    file_path=path, language=language, module_name=module,
                    kind=kind, content=content, start_line=line,
                    end_line=next_line - int(content.endswith("\n")), start_byte=offset,
                    end_byte=end, symbol_name=symbol, qualified_name=symbol,
                    internal_dependencies=internal, external_dependencies=external,
                )
            offset, line = end, next_line

    def chunk_file(
        self,
        file_path: str,
        source: str | bytes,
        language: str,
        parse_result: ParseResult,
        extraction: ExtractionResult,
        module_name: str | None = None,
        internal_dependencies: Sequence[str] = (),
        external_dependencies: Sequence[str] = (),
    ) -> tuple[CodeChunk, ...]:
        """
        Chunk a single already-parsed file without re-parsing or re-extracting.
        """
        normalized_path = file_path.replace("\\", "/")
        if isinstance(source, str):
            source_bytes = source.encode("utf-8")
        elif isinstance(source, bytes):
            source_bytes = source
        else:
            raise ChunkingError("Source must be provided as str or bytes.")

        if not source_bytes.strip():
            return ()

        line_index = _LineIndex(source_bytes)
        internal_tuple = tuple(sorted(set(internal_dependencies)))
        external_tuple = tuple(sorted(set(external_dependencies)))

        symbols = list(extraction.symbols)
        top_level_indices, children_map = self._build_symbol_hierarchy(symbols)

        chunks: list[CodeChunk] = []

        # 1. Emit module-level residual chunks outside top-level symbol spans.
        if self._config.include_module_code:
            covered_ranges = [
                (symbols[idx].start_byte, symbols[idx].end_byte)
                for idx in top_level_indices
            ]
            chunks.extend(
                self._chunk_module_residual(
                    file_path=normalized_path,
                    source_bytes=source_bytes,
                    line_index=line_index,
                    language=language,
                    module_name=module_name,
                    covered_ranges=covered_ranges,
                    internal_dependencies=internal_tuple,
                    external_dependencies=external_tuple,
                )
            )

        # 2. Emit symbol-level chunks preserving hierarchy & context.
        for idx in top_level_indices:
            chunks.extend(
                self._chunk_symbol(
                    sym_idx=idx,
                    symbols=symbols,
                    children_map=children_map,
                    file_path=normalized_path,
                    source_bytes=source_bytes,
                    line_index=line_index,
                    language=language,
                    module_name=module_name,
                    parse_result=parse_result,
                    parent_chunk_id=None,
                    enclosing_signature=None,
                    internal_dependencies=internal_tuple,
                    external_dependencies=external_tuple,
                )
            )

        chunks.sort(key=lambda c: (c.start_byte, c.end_byte, c.kind.value, c.part_index))
        return self._attach_child_links(chunks)

    # --------------------------------------------------------
    # Symbol Hierarchy & Chunking
    # --------------------------------------------------------

    @staticmethod
    def _build_symbol_hierarchy(
        symbols: Sequence[Symbol],
    ) -> tuple[list[int], dict[int, list[int]]]:
        """
        Build direct parent->children index relationships using enclosing byte
        spans and `qualified_name` matching (safe against duplicate names).
        """
        top_level: list[int] = []
        children_map: dict[int, list[int]] = {i: [] for i in range(len(symbols))}

        for idx, sym in enumerate(symbols):
            if sym.parent is None:
                top_level.append(idx)
                continue

            parent_idx: int | None = None
            for cand_idx in range(idx - 1, -1, -1):
                cand = symbols[cand_idx]
                if (
                    cand.qualified_name == sym.parent
                    and cand.start_byte <= sym.start_byte
                    and sym.end_byte <= cand.end_byte
                ):
                    parent_idx = cand_idx
                    break

            if parent_idx is None:
                top_level.append(idx)
            else:
                children_map[parent_idx].append(idx)

        return top_level, children_map

    def _chunk_symbol(
        self,
        sym_idx: int,
        symbols: Sequence[Symbol],
        children_map: dict[int, list[int]],
        file_path: str,
        source_bytes: bytes,
        line_index: _LineIndex,
        language: str,
        module_name: str | None,
        parse_result: ParseResult,
        parent_chunk_id: str | None,
        enclosing_signature: str | None,
        internal_dependencies: tuple[str, ...],
        external_dependencies: tuple[str, ...],
    ) -> list[CodeChunk]:
        sym = symbols[sym_idx]
        content = self._slice_text(source_bytes, sym.start_byte, sym.end_byte)
        if not content.strip():
            return []

        child_indices = children_map.get(sym_idx, [])
        chunk_kind = self._symbol_chunk_kind(sym.kind)

        if sym.kind == "class":
            if len(content) <= self._config.max_chunk_chars:
                class_chunk = self._create_chunk(
                    file_path=file_path,
                    language=language,
                    module_name=module_name,
                    kind=ChunkKind.CLASS,
                    content=content,
                    start_line=sym.start_line,
                    end_line=sym.end_line,
                    start_byte=sym.start_byte,
                    end_byte=sym.end_byte,
                    symbol_name=sym.name,
                    qualified_name=sym.qualified_name,
                    symbol_kind=sym.kind,
                    parent_symbol=sym.parent,
                    parent_chunk_id=parent_chunk_id,
                    enclosing_signature=enclosing_signature,
                    signature=sym.signature,
                    decorators=tuple(sym.decorators),
                    docstring=sym.docstring,
                    internal_dependencies=internal_dependencies,
                    external_dependencies=external_dependencies,
                )
                result = [class_chunk]
                if self._config.always_emit_methods and child_indices:
                    for child_idx in child_indices:
                        result.extend(
                            self._chunk_symbol(
                                sym_idx=child_idx,
                                symbols=symbols,
                                children_map=children_map,
                                file_path=file_path,
                                source_bytes=source_bytes,
                                line_index=line_index,
                                language=language,
                                module_name=module_name,
                                parse_result=parse_result,
                                parent_chunk_id=class_chunk.chunk_id,
                                enclosing_signature=sym.signature,
                                internal_dependencies=internal_dependencies,
                                external_dependencies=external_dependencies,
                            )
                        )
                return result

            # Large class: emit a compact summary chunk + recurse into children.
            summary_text = self._build_class_summary(sym, [symbols[i] for i in child_indices])
            summary_end_byte = self._class_summary_end_byte(source_bytes, sym)
            summary_end_line = line_index.line_for_byte(
                max(sym.start_byte, summary_end_byte - 1)
            )
            summary_chunk = self._create_chunk(
                file_path=file_path,
                language=language,
                module_name=module_name,
                kind=ChunkKind.CLASS_SUMMARY,
                content=summary_text,
                start_line=sym.start_line,
                end_line=summary_end_line,
                start_byte=sym.start_byte,
                end_byte=summary_end_byte,
                symbol_name=sym.name,
                qualified_name=sym.qualified_name,
                symbol_kind=sym.kind,
                parent_symbol=sym.parent,
                parent_chunk_id=parent_chunk_id,
                enclosing_signature=enclosing_signature,
                signature=sym.signature,
                decorators=tuple(sym.decorators),
                docstring=sym.docstring,
                internal_dependencies=internal_dependencies,
                external_dependencies=external_dependencies,
            )

            if not child_indices:
                return self._split_large_span(
                    file_path=file_path,
                    language=language,
                    module_name=module_name,
                    kind=ChunkKind.CLASS,
                    source_bytes=source_bytes,
                    line_index=line_index,
                    start_byte=sym.start_byte,
                    end_byte=sym.end_byte,
                    symbol=sym,
                    parse_result=parse_result,
                    parent_chunk_id=parent_chunk_id,
                    enclosing_signature=enclosing_signature,
                    internal_dependencies=internal_dependencies,
                    external_dependencies=external_dependencies,
                )

            result = [summary_chunk]
            for child_idx in child_indices:
                result.extend(
                    self._chunk_symbol(
                        sym_idx=child_idx,
                        symbols=symbols,
                        children_map=children_map,
                        file_path=file_path,
                        source_bytes=source_bytes,
                        line_index=line_index,
                        language=language,
                        module_name=module_name,
                        parse_result=parse_result,
                        parent_chunk_id=summary_chunk.chunk_id,
                        enclosing_signature=sym.signature,
                        internal_dependencies=internal_dependencies,
                        external_dependencies=external_dependencies,
                    )
                )
            return result

        # Functions and methods.
        if len(content) <= self._config.max_chunk_chars:
            return [
                self._create_chunk(
                    file_path=file_path,
                    language=language,
                    module_name=module_name,
                    kind=chunk_kind,
                    content=content,
                    start_line=sym.start_line,
                    end_line=sym.end_line,
                    start_byte=sym.start_byte,
                    end_byte=sym.end_byte,
                    symbol_name=sym.name,
                    qualified_name=sym.qualified_name,
                    symbol_kind=sym.kind,
                    parent_symbol=sym.parent,
                    parent_chunk_id=parent_chunk_id,
                    enclosing_signature=enclosing_signature,
                    signature=sym.signature,
                    decorators=tuple(sym.decorators),
                    docstring=sym.docstring,
                    internal_dependencies=internal_dependencies,
                    external_dependencies=external_dependencies,
                )
            ]

        split_chunks = self._split_large_span(
            file_path=file_path,
            language=language,
            module_name=module_name,
            kind=chunk_kind,
            source_bytes=source_bytes,
            line_index=line_index,
            start_byte=sym.start_byte,
            end_byte=sym.end_byte,
            symbol=sym,
            parse_result=parse_result,
            parent_chunk_id=parent_chunk_id,
            enclosing_signature=enclosing_signature,
            internal_dependencies=internal_dependencies,
            external_dependencies=external_dependencies,
        )

        if self._config.include_nested_symbols_when_split and child_indices:
            anchor_id = split_chunks[0].chunk_id if split_chunks else parent_chunk_id
            for child_idx in child_indices:
                split_chunks.extend(
                    self._chunk_symbol(
                        sym_idx=child_idx,
                        symbols=symbols,
                        children_map=children_map,
                        file_path=file_path,
                        source_bytes=source_bytes,
                        line_index=line_index,
                        language=language,
                        module_name=module_name,
                        parse_result=parse_result,
                        parent_chunk_id=anchor_id,
                        enclosing_signature=sym.signature,
                        internal_dependencies=internal_dependencies,
                        external_dependencies=external_dependencies,
                    )
                )

        return split_chunks

    @staticmethod
    def _symbol_chunk_kind(symbol_kind: str) -> ChunkKind:
        if symbol_kind == "class":
            return ChunkKind.CLASS
        if symbol_kind == "method":
            return ChunkKind.METHOD
        return ChunkKind.FUNCTION

    def _build_class_summary(
        self,
        class_symbol: Symbol,
        direct_children: Sequence[Symbol],
    ) -> str:
        lines: list[str] = []
        lines.extend(class_symbol.decorators)
        lines.append(class_symbol.signature)
        if class_symbol.docstring:
            lines.append(f"    {class_symbol.docstring}")
        if direct_children:
            lines.append("    # Members:")
            for child in direct_children:
                lines.append(f"    #   {child.signature}")

        summary = "\n".join(lines)
        if len(summary) > self._config.max_chunk_chars:
            summary = summary[: self._config.max_chunk_chars].rstrip()
        return summary

    @staticmethod
    def _class_summary_end_byte(source_bytes: bytes, class_symbol: Symbol) -> int:
        newline_idx = source_bytes.find(b"\n", class_symbol.start_byte, class_symbol.end_byte)
        if newline_idx == -1:
            return class_symbol.end_byte
        return newline_idx

    # --------------------------------------------------------
    # Residual Module-Level Chunking
    # --------------------------------------------------------

    def _chunk_module_residual(
        self,
        file_path: str,
        source_bytes: bytes,
        line_index: _LineIndex,
        language: str,
        module_name: str | None,
        covered_ranges: Sequence[tuple[int, int]],
        internal_dependencies: tuple[str, ...],
        external_dependencies: tuple[str, ...],
    ) -> list[CodeChunk]:
        merged = self._merge_ranges(covered_ranges, len(source_bytes))
        uncovered: list[tuple[int, int]] = []
        cursor = 0

        for start, end in merged:
            if start > cursor:
                uncovered.append((cursor, start))
            cursor = max(cursor, end)
        if cursor < len(source_bytes):
            uncovered.append((cursor, len(source_bytes)))

        chunks: list[CodeChunk] = []
        header_emitted = False

        for start, end in uncovered:
            trimmed_start, trimmed_end = self._trim_blank_bounds(
                source_bytes, start, end
            )
            if trimmed_start >= trimmed_end:
                continue

            raw_text = self._slice_text(source_bytes, trimmed_start, trimmed_end)
            if len(raw_text) < self._config.min_chunk_chars:
                continue

            kind = (
                ChunkKind.MODULE_HEADER
                if not header_emitted and start == 0
                else ChunkKind.MODULE_CODE
            )
            if kind == ChunkKind.MODULE_HEADER:
                header_emitted = True

            if len(raw_text) <= self._config.max_chunk_chars:
                chunks.append(
                    self._create_chunk(
                        file_path=file_path,
                        language=language,
                        module_name=module_name,
                        kind=kind,
                        content=raw_text,
                        start_line=line_index.line_for_byte(trimmed_start),
                        end_line=line_index.line_for_byte(
                            max(trimmed_start, trimmed_end - 1)
                        ),
                        start_byte=trimmed_start,
                        end_byte=trimmed_end,
                        internal_dependencies=internal_dependencies,
                        external_dependencies=external_dependencies,
                    )
                )
            else:
                chunks.extend(
                    self._split_large_span(
                        file_path=file_path,
                        language=language,
                        module_name=module_name,
                        kind=kind,
                        source_bytes=source_bytes,
                        line_index=line_index,
                        start_byte=trimmed_start,
                        end_byte=trimmed_end,
                        symbol=None,
                        parse_result=None,
                        parent_chunk_id=None,
                        enclosing_signature=None,
                        internal_dependencies=internal_dependencies,
                        external_dependencies=external_dependencies,
                    )
                )

        return chunks

    @staticmethod
    def _merge_ranges(
        ranges: Sequence[tuple[int, int]],
        limit: int,
    ) -> list[tuple[int, int]]:
        cleaned = sorted(
            (max(0, start), min(limit, end))
            for start, end in ranges
            if end > start
        )
        if not cleaned:
            return []

        merged = [cleaned[0]]
        for start, end in cleaned[1:]:
            prev_start, prev_end = merged[-1]
            if start <= prev_end:
                merged[-1] = (prev_start, max(prev_end, end))
            else:
                merged.append((start, end))
        return merged

    @staticmethod
    def _trim_blank_bounds(
        source_bytes: bytes,
        start: int,
        end: int,
    ) -> tuple[int, int]:
        while start < end and source_bytes[start : start + 1] in (
            b" ",
            b"\t",
            b"\r",
            b"\n",
        ):
            start += 1
        while end > start and source_bytes[end - 1 : end] in (
            b" ",
            b"\t",
            b"\r",
            b"\n",
        ):
            end -= 1
        return start, end

    # --------------------------------------------------------
    # Large Span / Statement-Boundary Splitting
    # --------------------------------------------------------

    def _split_large_span(
        self,
        file_path: str,
        language: str,
        module_name: str | None,
        kind: ChunkKind,
        source_bytes: bytes,
        line_index: _LineIndex,
        start_byte: int,
        end_byte: int,
        symbol: Symbol | None,
        parse_result: ParseResult | None,
        parent_chunk_id: str | None,
        enclosing_signature: str | None,
        internal_dependencies: tuple[str, ...],
        external_dependencies: tuple[str, ...],
    ) -> list[CodeChunk]:
        units = self._collect_split_units(
            source_bytes=source_bytes,
            start_byte=start_byte,
            end_byte=end_byte,
            parse_result=parse_result,
            symbol=symbol,
        )
        grouped_spans = self._group_units_with_overlap(
            units=units,
            source_bytes=source_bytes,
            max_chars=self._config.max_chunk_chars,
            overlap_lines=self._config.overlap_lines,
        )

        total_parts = len(grouped_spans)
        result: list[CodeChunk] = []

        for idx, (part_start, part_end) in enumerate(grouped_spans, start=1):
            part_text = self._slice_text(source_bytes, part_start, part_end)
            if not part_text.strip():
                continue
            result.append(
                self._create_chunk(
                    file_path=file_path,
                    language=language,
                    module_name=module_name,
                    kind=kind,
                    content=part_text,
                    start_line=line_index.line_for_byte(part_start),
                    end_line=line_index.line_for_byte(max(part_start, part_end - 1)),
                    start_byte=part_start,
                    end_byte=part_end,
                    symbol_name=symbol.name if symbol else None,
                    qualified_name=symbol.qualified_name if symbol else None,
                    symbol_kind=symbol.kind if symbol else None,
                    parent_symbol=symbol.parent if symbol else None,
                    parent_chunk_id=parent_chunk_id,
                    enclosing_signature=enclosing_signature,
                    signature=symbol.signature if symbol else None,
                    decorators=tuple(symbol.decorators) if symbol else (),
                    docstring=symbol.docstring if (symbol and idx == 1) else None,
                    part_index=idx,
                    total_parts=total_parts,
                    is_partial=(total_parts > 1),
                    internal_dependencies=internal_dependencies,
                    external_dependencies=external_dependencies,
                )
            )

        # If trailing blank parts were skipped, normalize total_parts.
        if result and len(result) != total_parts:
            normalized_total = len(result)
            result = [
                replace(
                    chunk,
                    part_index=i,
                    total_parts=normalized_total,
                    is_partial=(normalized_total > 1),
                )
                for i, chunk in enumerate(result, start=1)
            ]

        return result

    def _collect_split_units(
        self,
        source_bytes: bytes,
        start_byte: int,
        end_byte: int,
        parse_result: ParseResult | None,
        symbol: Symbol | None,
    ) -> list[tuple[int, int]]:
        """
        Prefer Tree-sitter body-statement spans when splitting a symbol; fall
        back to individual line spans (and hard char chunks for giant lines).
        """
        raw_units: list[tuple[int, int]] = []

        if parse_result is not None and symbol is not None:
            def_node = self._find_symbol_node(parse_result.root_node, start_byte, end_byte)
            body_node = def_node.child_by_field_name("body") if def_node is not None else None
            if body_node is not None and body_node.named_children:
                header_end = body_node.start_byte
                if header_end > start_byte:
                    raw_units.append((start_byte, header_end))
                cursor = header_end
                for stmt in body_node.named_children:
                    stmt_start = max(cursor, stmt.start_byte)
                    stmt_end = min(end_byte, stmt.end_byte)
                    if stmt_end > stmt_start:
                        raw_units.append((stmt_start, stmt_end))
                        cursor = stmt_end
                if cursor < end_byte:
                    raw_units.append((cursor, end_byte))

        if not raw_units:
            if symbol is None:
                raw_units = self._split_into_paragraph_spans(
                    source_bytes, start_byte, end_byte
                )
            else:
                raw_units = self._split_into_line_spans(
                    source_bytes, start_byte, end_byte
                )

        # Ensure every single unit fits inside `max_chunk_chars`.
        bounded_units: list[tuple[int, int]] = []
        max_chars = self._config.max_chunk_chars

        for u_start, u_end in raw_units:
            text = self._slice_text(source_bytes, u_start, u_end)
            if len(text) <= max_chars:
                bounded_units.append((u_start, u_end))
                continue

            # Refine oversized statement into lines first.
            line_spans = self._split_into_line_spans(source_bytes, u_start, u_end)
            for l_start, l_end in line_spans:
                line_text = self._slice_text(source_bytes, l_start, l_end)
                if len(line_text) <= max_chars:
                    bounded_units.append((l_start, l_end))
                else:
                    # Single gigantic line: split safely on UTF-8 char boundaries.
                    bounded_units.extend(
                        self._split_oversized_line(source_bytes, l_start, l_end, max_chars)
                    )

        return [u for u in bounded_units if u[1] > u[0]]

    @staticmethod
    def _find_symbol_node(root_node, start_byte: int, end_byte: int):
        """
        Find the `function_definition` or `class_definition` node matching a
        symbol's exact span, unwrapping `decorated_definition` wrappers.
        """
        stack = [root_node]
        while stack:
            node = stack.pop()
            if node.start_byte == start_byte and node.end_byte == end_byte:
                if node.type == "decorated_definition":
                    for child in node.named_children:
                        if child.type in ("function_definition", "class_definition"):
                            return child
                if node.type in ("function_definition", "class_definition"):
                    return node
                stack.extend(reversed(node.children))
                continue

            if node.start_byte <= start_byte and end_byte <= node.end_byte:
                stack.extend(reversed(node.children))
        return None

    @staticmethod
    def _split_into_paragraph_spans(
        source_bytes: bytes,
        start_byte: int,
        end_byte: int,
    ) -> list[tuple[int, int]]:
        """Split residual module code on blank-line boundaries first."""
        line_spans = SemanticCodeChunker._split_into_line_spans(
            source_bytes, start_byte, end_byte
        )
        if not line_spans:
            return []

        paragraphs: list[tuple[int, int]] = []
        para_start: int | None = None
        para_end: int | None = None

        for l_start, l_end in line_spans:
            is_blank = not source_bytes[l_start:l_end].strip()
            if is_blank:
                if para_start is not None and para_end is not None:
                    paragraphs.append((para_start, para_end))
                    para_start = None
                    para_end = None
            else:
                if para_start is None:
                    para_start = l_start
                para_end = l_end

        if para_start is not None and para_end is not None:
            paragraphs.append((para_start, para_end))

        return paragraphs or line_spans

    @staticmethod
    def _split_into_line_spans(
        source_bytes: bytes,
        start_byte: int,
        end_byte: int,
    ) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        cursor = start_byte
        while cursor < end_byte:
            nl = source_bytes.find(b"\n", cursor, end_byte)
            if nl == -1:
                spans.append((cursor, end_byte))
                break
            spans.append((cursor, nl + 1))
            cursor = nl + 1
        return spans

    @staticmethod
    def _split_oversized_line(
        source_bytes: bytes,
        start_byte: int,
        end_byte: int,
        max_chars: int,
    ) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        cursor = start_byte
        while cursor < end_byte:
            remaining = source_bytes[cursor:end_byte].decode("utf-8", errors="replace")
            if len(remaining) <= max_chars:
                spans.append((cursor, end_byte))
                break
            piece = remaining[:max_chars]
            piece_bytes = len(piece.encode("utf-8"))
            next_cursor = cursor + max(1, piece_bytes)
            spans.append((cursor, min(end_byte, next_cursor)))
            cursor = next_cursor
        return spans

    def _group_units_with_overlap(
        self,
        units: Sequence[tuple[int, int]],
        source_bytes: bytes,
        max_chars: int,
        overlap_lines: int,
    ) -> list[tuple[int, int]]:
        if not units:
            return []

        groups: list[tuple[int, int]] = []
        idx = 0
        total = len(units)

        while idx < total:
            group_start = units[idx][0]
            group_end = units[idx][1]
            next_idx = idx + 1

            while next_idx < total:
                candidate_end = units[next_idx][1]
                candidate_text = self._slice_text(
                    source_bytes, group_start, candidate_end
                )
                if len(candidate_text) <= max_chars:
                    group_end = candidate_end
                    next_idx += 1
                else:
                    break

            trimmed_start, trimmed_end = self._trim_blank_bounds(
                source_bytes, group_start, group_end
            )
            if trimmed_end > trimmed_start:
                groups.append((trimmed_start, trimmed_end))

            if next_idx >= total:
                break

            # Advance with bounded overlap (always making forward progress).
            if overlap_lines > 0:
                overlap_idx = next_idx
                lines_included = 0
                while overlap_idx > idx + 1 and lines_included < overlap_lines:
                    candidate_prev = overlap_idx - 1
                    candidate_text = self._slice_text(
                        source_bytes, units[candidate_prev][0], units[next_idx][1]
                    )
                    if len(candidate_text) > max_chars:
                        break
                    overlap_idx = candidate_prev
                    lines_included += self._slice_text(
                        source_bytes, units[overlap_idx][0], units[overlap_idx][1]
                    ).count("\n") or 1
                idx = overlap_idx
            else:
                idx = next_idx

        return groups

    # --------------------------------------------------------
    # Chunk Construction, Enrichment & Deduplication
    # --------------------------------------------------------

    def _create_chunk(
        self,
        file_path: str,
        language: str,
        module_name: str | None,
        kind: ChunkKind,
        content: str,
        start_line: int,
        end_line: int,
        start_byte: int,
        end_byte: int,
        symbol_name: str | None = None,
        qualified_name: str | None = None,
        symbol_kind: str | None = None,
        parent_symbol: str | None = None,
        parent_chunk_id: str | None = None,
        enclosing_signature: str | None = None,
        signature: str | None = None,
        decorators: tuple[str, ...] = (),
        docstring: str | None = None,
        part_index: int = 1,
        total_parts: int = 1,
        is_partial: bool = False,
        internal_dependencies: tuple[str, ...] = (),
        external_dependencies: tuple[str, ...] = (),
    ) -> CodeChunk:
        chunk_id = self._compute_chunk_id(
            file_path=file_path,
            kind=kind,
            qualified_name=qualified_name,
            start_byte=start_byte,
            end_byte=end_byte,
            part_index=part_index,
        )
        content_hash = self._compute_content_hash(content)
        embedding_text = self._build_embedding_text(
            file_path=file_path,
            module_name=module_name,
            kind=kind,
            qualified_name=qualified_name,
            enclosing_signature=enclosing_signature,
            signature=signature,
            part_index=part_index,
            total_parts=total_parts,
            internal_dependencies=internal_dependencies,
            content=content,
        )

        return CodeChunk(
            chunk_id=chunk_id,
            content_hash=content_hash,
            file_path=file_path,
            language=language,
            module_name=module_name,
            kind=kind,
            content=content,
            embedding_text=embedding_text,
            start_line=start_line,
            end_line=end_line,
            start_byte=start_byte,
            end_byte=end_byte,
            symbol_name=symbol_name,
            qualified_name=qualified_name,
            symbol_kind=symbol_kind,
            parent_symbol=parent_symbol,
            parent_chunk_id=parent_chunk_id,
            enclosing_signature=enclosing_signature,
            signature=signature,
            decorators=decorators,
            docstring=docstring,
            part_index=part_index,
            total_parts=total_parts,
            is_partial=is_partial,
            internal_dependencies=internal_dependencies,
            external_dependencies=external_dependencies,
        )

    @staticmethod
    def _build_embedding_text(
        file_path: str,
        module_name: str | None,
        kind: ChunkKind,
        qualified_name: str | None,
        enclosing_signature: str | None,
        signature: str | None,
        part_index: int,
        total_parts: int,
        internal_dependencies: tuple[str, ...],
        content: str,
    ) -> str:
        header_lines: list[str] = [f"# File: {file_path}"]
        if module_name:
            header_lines.append(f"# Module: {module_name}")
        header_lines.append(f"# Kind: {kind.value}")
        if qualified_name:
            header_lines.append(f"# Symbol: {qualified_name}")
        if enclosing_signature:
            header_lines.append(f"# Scope: {enclosing_signature}")
        if total_parts > 1:
            header_lines.append(f"# Part: {part_index}/{total_parts}")
            if signature and not content.lstrip().startswith(signature):
                header_lines.append(f"# Signature: {signature}")
        if internal_dependencies:
            header_lines.append(
                f"# InternalDeps: {', '.join(internal_dependencies)}"
            )
        return "\n".join(header_lines) + "\n" + content

    @staticmethod
    def _compute_chunk_id(
        file_path: str,
        kind: ChunkKind,
        qualified_name: str | None,
        start_byte: int,
        end_byte: int,
        part_index: int,
    ) -> str:
        payload = (
            f"{file_path}|{kind.value}|{qualified_name or ''}|"
            f"{start_byte}|{end_byte}|{part_index}"
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:32]

    @staticmethod
    def _compute_content_hash(content: str) -> str:
        normalized = content.replace("\r\n", "\n").strip().encode("utf-8")
        return hashlib.sha256(normalized).hexdigest()

    def _finalize_chunks(
        self,
        chunks: Sequence[CodeChunk],
    ) -> tuple[tuple[CodeChunk, ...], int]:
        ordered = sorted(
            chunks,
            key=lambda c: (
                c.file_path,
                c.start_byte,
                c.end_byte,
                c.kind.value,
                c.part_index,
                c.chunk_id,
            ),
        )

        seen_structural: set[str] = set()
        first_by_content_hash: dict[str, str] = {}
        id_remap: dict[str, str] = {}
        final: list[CodeChunk] = []
        deduplicated_count = 0

        for chunk in ordered:
            # Always drop exact duplicate structural chunk IDs.
            if chunk.chunk_id in seen_structural:
                deduplicated_count += 1
                continue
            seen_structural.add(chunk.chunk_id)

            canonical_id = first_by_content_hash.get(chunk.content_hash)
            if canonical_id is not None:
                if self._config.deduplicate_exact:
                    id_remap[chunk.chunk_id] = canonical_id
                    deduplicated_count += 1
                    continue
                chunk = replace(chunk, duplicate_of=canonical_id)
            else:
                first_by_content_hash[chunk.content_hash] = chunk.chunk_id

            final.append(chunk)

        if id_remap:
            remapped: list[CodeChunk] = []
            for chunk in final:
                parent_id = chunk.parent_chunk_id
                if parent_id in id_remap:
                    chunk = replace(chunk, parent_chunk_id=id_remap[parent_id])
                remapped.append(chunk)
            final = remapped

        return self._attach_child_links(final), deduplicated_count

    @staticmethod
    def _attach_child_links(
        chunks: Sequence[CodeChunk],
    ) -> tuple[CodeChunk, ...]:
        """Populate deterministic `child_chunk_ids` from `parent_chunk_id` links."""
        children_by_parent: dict[str, list[str]] = {}
        surviving_ids = {chunk.chunk_id for chunk in chunks}

        for chunk in chunks:
            if chunk.parent_chunk_id and chunk.parent_chunk_id in surviving_ids:
                children_by_parent.setdefault(chunk.parent_chunk_id, []).append(
                    chunk.chunk_id
                )

        linked: list[CodeChunk] = []
        for chunk in chunks:
            child_ids = tuple(sorted(children_by_parent.get(chunk.chunk_id, ())))
            if child_ids != chunk.child_chunk_ids:
                chunk = replace(chunk, child_chunk_ids=child_ids)
            linked.append(chunk)

        return tuple(linked)

    @staticmethod
    def _collect_companion_stubs(
        dependency_result: DependencyAnalysisResult | None,
    ) -> frozenset[str]:
        """Return `.pyi` stub paths paired with a primary `.py`/`.pyw` module."""
        if dependency_result is None:
            return frozenset()
        discovery = dependency_result.module_discovery
        return frozenset(
            stub_path
            for stub_path in discovery.by_stub_path
            if stub_path not in discovery.by_path
        )

    @staticmethod
    def _compute_statistics(
        total_files: int,
        chunked_files: int,
        skipped_files: int,
        chunks: Sequence[CodeChunk],
        deduplicated_count: int,
    ) -> ChunkStatistics:
        counts = {kind: 0 for kind in ChunkKind}
        partial_chunks = 0

        for chunk in chunks:
            counts[chunk.kind] += 1
            if chunk.is_partial:
                partial_chunks += 1

        return ChunkStatistics(
            total_files=total_files,
            chunked_files=chunked_files,
            skipped_files=skipped_files,
            total_chunks=len(chunks),
            module_header_chunks=counts[ChunkKind.MODULE_HEADER],
            module_code_chunks=counts[ChunkKind.MODULE_CODE],
            class_chunks=counts[ChunkKind.CLASS],
            class_summary_chunks=counts[ChunkKind.CLASS_SUMMARY],
            function_chunks=counts[ChunkKind.FUNCTION],
            method_chunks=counts[ChunkKind.METHOD],
            partial_chunks=partial_chunks,
            deduplicated_chunks=deduplicated_count,
        )

    # --------------------------------------------------------
    # Dependency Context & Safe File Reading
    # --------------------------------------------------------

    @staticmethod
    def _build_dependency_context(
        dependency_result: DependencyAnalysisResult | None,
    ) -> dict[str, tuple[str | None, tuple[str, ...], tuple[str, ...]]]:
        if dependency_result is None:
            return {}

        internal_by_file: dict[str, set[str]] = {}
        external_by_file: dict[str, set[str]] = {}

        for imp in dependency_result.resolved_imports:
            if imp.status != ResolutionStatus.RESOLVED:
                continue
            if imp.dependency_kind == DependencyKind.INTERNAL:
                internal_by_file.setdefault(imp.source_file, set()).add(
                    imp.target_module
                )
            elif imp.dependency_kind == DependencyKind.EXTERNAL:
                label = imp.matched_distribution or imp.target_module
                external_by_file.setdefault(imp.source_file, set()).add(label)

        context: dict[str, tuple[str | None, tuple[str, ...], tuple[str, ...]]] = {}
        file_paths = set(dependency_result.module_discovery.by_path.keys()) | set(
            dependency_result.analyzed_files
        )

        for rel_path in file_paths:
            mod = dependency_result.module_discovery.get_by_path(rel_path)
            mod_name = mod.module_name if mod else None
            internal_deps = tuple(sorted(internal_by_file.get(rel_path, set())))
            external_deps = tuple(sorted(external_by_file.get(rel_path, set())))
            context[rel_path] = (mod_name, internal_deps, external_deps)

        return context

    @staticmethod
    def _read_repository_file(repo_root: Path, rel_path: str) -> bytes:
        candidate = repo_root / rel_path
        try:
            if not candidate.resolve(strict=False).is_relative_to(repo_root):
                raise ChunkingError(f"File path escapes repository root: {rel_path}")
            if candidate.is_symlink():
                raise ChunkingError(f"Refusing to read symlinked file: {rel_path}")
            resolved = candidate.resolve(strict=True)
            if not resolved.is_relative_to(repo_root):
                raise ChunkingError(f"File path escapes repository root: {rel_path}")
            if not resolved.is_file():
                raise ChunkingError(f"Source path is not a regular file: {rel_path}")
            return resolved.read_bytes()
        except ChunkingError:
            raise
        except OSError as exc:
            raise ChunkingError(
                f"Unable to read source file '{rel_path}': {exc}"
            ) from exc

    @staticmethod
    def _slice_text(source_bytes: bytes, start_byte: int, end_byte: int) -> str:
        return source_bytes[start_byte:end_byte].decode("utf-8", errors="replace")

