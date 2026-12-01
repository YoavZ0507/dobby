"""Extract Python code blocks and their locations for semantic indexing."""

import ast
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .workspace import Workspace


@dataclass(frozen=True)
class CodeBlock:
    """A function or method and its inclusive, one-based source range."""

    path: str
    name: str
    start_line: int
    end_line: int
    text: str


def collect_code_blocks(workspace: Workspace) -> list[CodeBlock]:
    """Extract functions from discoverable Python files within the workspace.
    Skip files that disappear during discovery and files outside UTF-8 support.
    """
    blocks: list[CodeBlock] = []
    for path in workspace.list_files():
        if Path(path).suffix != ".py":
            continue
        try:
            source = workspace.read_file(path)
        except (FileNotFoundError, IsADirectoryError, UnicodeDecodeError):
            continue
        blocks.extend(extract_code_blocks(path, source))
    return blocks


def extract_code_blocks(path: str, source: str) -> list[CodeBlock]:
    """Extract Python function ranges and text from newline-normalized source.
    Include decorators and qualified names, and skip syntactically invalid files.
    """
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError:
        return []

    lines = source.split("\n")
    blocks: list[CodeBlock] = []
    for name, function in _functions(tree):
        start_line = function.lineno
        if function.decorator_list:
            start_line = function.decorator_list[0].lineno
            while not lines[start_line - 1].lstrip().startswith("@"):
                start_line -= 1
        end_line = function.end_lineno
        if end_line is not None:
            text = "\n".join(lines[start_line - 1 : end_line])
            blocks.append(CodeBlock(path, name, start_line, end_line, text))
    return blocks


def _functions(
    node: ast.AST, scope: tuple[str, ...] = ()
) -> Iterator[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
    """Find synchronous and asynchronous definitions in lexical order.
    Track enclosing classes and functions to qualify nested names.
    """
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function_scope = (*scope, child.name)
            yield ".".join(function_scope), child
            yield from _functions(child, function_scope)
        elif isinstance(child, ast.ClassDef):
            yield from _functions(child, (*scope, child.name))
        elif not isinstance(child, ast.expr):
            yield from _functions(child, scope)
