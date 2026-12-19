from dataclasses import dataclass
from typing import Optional


@dataclass
class Symbol:
    name: str
    kind: str
    qualified_name: str
    parent: Optional[str]

    start_line: int
    end_line: int

    start_byte: int
    end_byte: int

    signature: str
    decorators: list[str]
    docstring: Optional[str]


@dataclass
class ImportStatement:
    statement: str
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int


@dataclass
class ExtractionResult:
    symbols: list[Symbol]
    imports: list[ImportStatement]


class SymbolExtractor:

    def extract(self, parse_result) -> ExtractionResult:
        """
        Extract Python symbols and imports from an existing ParseResult.

        The source is not parsed again. The existing Tree-sitter
        syntax tree is traversed.
        """

        root_node = parse_result.root_node

        symbols = []
        imports = []

        def get_source(node):
            return node.text.decode(
            "utf-8",
            errors="replace"
            )
        def get_line(node):
            return node.start_point.row + 1


        def get_docstring(definition_node):
            body_node = definition_node.child_by_field_name("body")

            if body_node is None:
                return None

            statements = body_node.named_children

            if not statements:
                return None

            first_statement = statements[0]

            if first_statement.type == "docstring":
                return get_source(first_statement)

            return None

        def get_decorators(wrapper_node):
            decorators = []

            if wrapper_node.type != "decorated_definition":
                return decorators

            for child in wrapper_node.named_children:
                if child.type == "decorator":
                    decorators.append(get_source(child))

            return decorators

        def get_signature(definition_node):
            body_node = definition_node.child_by_field_name("body")

            if body_node is None:
                return get_source(definition_node)

            definition_bytes = definition_node.text

            signature_length = (
                body_node.start_byte - definition_node.start_byte
            )

            signature = definition_bytes[:signature_length].decode(
                "utf-8",
                errors="replace"
            )

            return signature.strip()

        def process_definition(
            definition_node,
            wrapper_node,
            parent_scope
        ):
            name_node = definition_node.child_by_field_name("name")

            if name_node is None:
                return parent_scope

            name = get_source(name_node)

            if definition_node.type == "class_definition":
                kind = "class"

            else:
                if parent_scope and parent_scope[-1][1] == "class":
                    kind = "method"
                else:
                    kind = "function"

            parent = (
                parent_scope[-1][0]
                if parent_scope
                else None
            )

            qualified_name = (
                f"{parent}.{name}"
                if parent
                else name
            )

            symbol = Symbol(
                name=name,
                kind=kind,
                qualified_name=qualified_name,
                parent=parent,
                start_line=get_line(wrapper_node),
                end_line=wrapper_node.end_point.row + 1,
                start_byte=wrapper_node.start_byte,
                end_byte=wrapper_node.end_byte,
                signature=get_signature(definition_node),
                decorators=get_decorators(wrapper_node),
                docstring=get_docstring(definition_node)
            )

            symbols.append(symbol)

            return parent_scope + ((qualified_name, kind),)

        # Iterative pre-order traversal avoids Python recursion limits on
        # deeply nested syntax trees while preserving source order.
        stack = [(root_node, ())]

        while stack:
            node, parent_scope = stack.pop()

            # Handle imports separately.
            if node.type in (
                "import_statement",
                "import_from_statement"
            ):
                imports.append(
                    ImportStatement(
                        statement=get_source(node),
                        start_line=get_line(node),
                        end_line=node.end_point.row + 1,
                        start_byte=node.start_byte,
                        end_byte=node.end_byte
                    )
                )

                continue

            # Decorated definitions wrap functions/classes.
            if node.type == "decorated_definition":

                definition_node = None

                for child in node.named_children:
                    if child.type in (
                        "function_definition",
                        "class_definition"
                    ):
                        definition_node = child
                        break

                if definition_node is not None:
                    new_scope = process_definition(
                        definition_node,
                        node,
                        parent_scope
                    )

                    for child in reversed(definition_node.named_children):
                        stack.append((child, new_scope))

                continue

            # Handle normal functions and classes.
            if node.type in (
                "function_definition",
                "class_definition"
            ):
                new_scope = process_definition(
                    node,
                    node,
                    parent_scope
                )

                for child in reversed(node.named_children):
                    stack.append((child, new_scope))

                continue

            # Continue traversing other syntax nodes.
            for child in reversed(node.named_children):
                stack.append((child, parent_scope))

        return ExtractionResult(
            symbols=symbols,
            imports=imports
        )
