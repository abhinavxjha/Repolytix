
import pytest

from app.parsing.parser import ParserService
from app.parsing.symbol_extractor import SymbolExtractor


@pytest.fixture
def extractor():
    return SymbolExtractor()


@pytest.fixture
def parser():
    return ParserService()


def extract(source, extractor, parser):
    parse_result = parser.parse(source, "python")
    return extractor.extract(parse_result)


# --------------------------------------------------
# 1. Top-level functions
# --------------------------------------------------

def test_extract_top_level_function(extractor, parser):
    source = """
def calculate_total(price, quantity):
    return price * quantity
"""

    result = extract(source, extractor, parser)

    assert len(result.symbols) == 1

    symbol = result.symbols[0]

    assert symbol.name == "calculate_total"
    assert symbol.kind == "function"
    assert symbol.qualified_name == "calculate_total"
    assert symbol.parent is None


# --------------------------------------------------
# 2. Classes and methods
# --------------------------------------------------

def test_extract_class_and_methods(extractor, parser):
    source = """
class UserService:

    def get_user(self, user_id):
        return user_id

    def delete_user(self, user_id):
        return user_id
"""

    result = extract(source, extractor, parser)

    assert len(result.symbols) == 3

    names = [symbol.name for symbol in result.symbols]

    assert names == [
        "UserService",
        "get_user",
        "delete_user"
    ]

    method = result.symbols[1]

    assert method.kind == "method"
    assert method.parent == "UserService"
    assert method.qualified_name == "UserService.get_user"


# --------------------------------------------------
# 3. Nested functions
# --------------------------------------------------

def test_extract_nested_function(extractor, parser):
    source = """
def outer():
    def inner():
        pass

    return inner()
"""

    result = extract(source, extractor, parser)

    assert len(result.symbols) == 2

    outer, inner = result.symbols

    assert outer.name == "outer"
    assert outer.parent is None

    assert inner.name == "inner"
    assert inner.kind == "function"
    assert inner.parent == "outer"
    assert inner.qualified_name == "outer.inner"


# --------------------------------------------------
# 4. Nested classes
# --------------------------------------------------

def test_extract_nested_class(extractor, parser):
    source = """
class Outer:

    class Inner:
        def run(self):
            pass
"""

    result = extract(source, extractor, parser)

    assert len(result.symbols) == 3

    outer, inner, method = result.symbols

    assert outer.qualified_name == "Outer"

    assert inner.name == "Inner"
    assert inner.kind == "class"
    assert inner.parent == "Outer"
    assert inner.qualified_name == "Outer.Inner"

    assert method.name == "run"
    assert method.kind == "method"
    assert method.parent == "Outer.Inner"


# --------------------------------------------------
# 5. Decorated functions
# --------------------------------------------------

def test_extract_decorated_function(extractor, parser):
    source = """
@staticmethod
def calculate():
    return 10
"""

    result = extract(source, extractor, parser)

    assert len(result.symbols) == 1

    symbol = result.symbols[0]

    assert symbol.name == "calculate"
    assert symbol.decorators == ["@staticmethod"]


# --------------------------------------------------
# 6. Async functions
# --------------------------------------------------

def test_extract_async_function(extractor, parser):
    source = """
async def fetch_data(url):
    return url
"""

    result = extract(source, extractor, parser)

    assert len(result.symbols) == 1

    symbol = result.symbols[0]

    assert symbol.name == "fetch_data"
    assert symbol.kind == "function"
    assert "async" in symbol.signature


# --------------------------------------------------
# 7. Function signature
# --------------------------------------------------

def test_extract_function_signature(extractor, parser):
    source = """
def greet(name, age=20):
    return name
"""

    result = extract(source, extractor, parser)

    symbol = result.symbols[0]

    assert "greet" in symbol.signature
    assert "name" in symbol.signature
    assert "age=20" in symbol.signature


def test_extract_multiline_signature(extractor, parser):
    source = """
def calculate(
    price,
    quantity,
    discount=0
):
    return price * quantity
"""

    result = extract(source, extractor, parser)

    symbol = result.symbols[0]

    assert "price" in symbol.signature
    assert "quantity" in symbol.signature
    assert "discount=0" in symbol.signature


# --------------------------------------------------
# 8. Docstrings
# --------------------------------------------------

def test_extract_function_docstring(extractor, parser):
    source = '''
def calculate():
    """Calculate the total amount."""
    return 10
'''

    result = extract(source, extractor, parser)

    symbol = result.symbols[0]

    assert symbol.docstring == '"Calculate the total amount."' or (
        symbol.docstring == '"""Calculate the total amount."""'
    )


def test_missing_docstring(extractor, parser):
    source = """
def calculate():
    return 10
"""

    result = extract(source, extractor, parser)

    assert result.symbols[0].docstring is None


# --------------------------------------------------
# 9. Imports
# --------------------------------------------------

def test_extract_imports(extractor, parser):
    source = """
import os
import sys
from pathlib import Path
"""

    result = extract(source, extractor, parser)

    assert len(result.imports) == 3

    statements = [
        item.statement
        for item in result.imports
    ]

    assert "import os" in statements
    assert "import sys" in statements
    assert "from pathlib import Path" in statements


def test_extract_aliased_import(extractor, parser):
    source = """
import numpy as np
from collections import defaultdict as dd
"""

    result = extract(source, extractor, parser)

    assert len(result.imports) == 2

    assert "numpy as np" in result.imports[0].statement
    assert "defaultdict as dd" in result.imports[1].statement


# --------------------------------------------------
# 10. Source positions
# --------------------------------------------------

def test_extract_source_positions(extractor, parser):
    source = """def first():
    pass


def second():
    pass
"""

    result = extract(source, extractor, parser)

    first, second = result.symbols

    assert first.start_line == 1
    assert first.end_line == 2

    assert second.start_line == 5
    assert second.end_line == 6

    assert first.start_byte < first.end_byte
    assert second.start_byte < second.end_byte


# --------------------------------------------------
# 11. Empty source
# --------------------------------------------------

def test_extract_empty_source(extractor, parser):
    source = ""

    result = extract(source, extractor, parser)

    assert result.symbols == []
    assert result.imports == []


# --------------------------------------------------
# 12. Class docstring
# --------------------------------------------------

def test_extract_class_docstring(extractor, parser):
    source = '''
class User:
    """Represents a user."""

    def get_name(self):
        return "John"
'''

    result = extract(source, extractor, parser)

    user_class = result.symbols[0]

    assert user_class.name == "User"
    assert user_class.docstring == '"Represents a user."' or (
        user_class.docstring == '"""Represents a user."""'
    )


# --------------------------------------------------
# 13. Decorated methods
# --------------------------------------------------

def test_extract_decorated_method(extractor, parser):
    source = """
class Calculator:

    @staticmethod
    def add(a, b):
        return a + b
"""

    result = extract(source, extractor, parser)

    assert len(result.symbols) == 2

    method = result.symbols[1]

    assert method.name == "add"
    assert method.kind == "method"
    assert method.parent == "Calculator"
    assert method.decorators == ["@staticmethod"]


# --------------------------------------------------
# 14. Symbol ordering
# --------------------------------------------------

def test_symbols_follow_source_order(extractor, parser):
    source = """
def alpha():
    pass

class Beta:
    pass

def gamma():
    pass
"""

    result = extract(source, extractor, parser)

    assert [
        symbol.name
        for symbol in result.symbols
    ] == ["alpha", "Beta", "gamma"]


def test_deeply_nested_syntax_tree_avoids_recursion_error(extractor, parser):
    depth = 1200
    expr = ("(" * depth) + "1" + (")" * depth)
    source = f"import os\nx = {expr}\ndef after():\n    return x\n"

    result = extract(source, extractor, parser)

    assert [s.name for s in result.symbols] == ["after"]
    assert [i.statement for i in result.imports] == ["import os"]
