"""Check that the README only uses names and arguments that exist (no Ollama, nothing is run)."""

import ast
import dataclasses
import inspect
import re
import typing
from pathlib import Path
from typing import Any

import pytest

import chatboxrag
from chatboxrag import ChatboxRAG, RAGConfig

README = Path(__file__).parent.parent / "README.md"
TEXT = README.read_text(encoding="utf-8")
BLOCKS = re.findall(r"^```python\n(.*?)^```", TEXT, flags=re.S | re.M)

# Names that may appear as `name(...)` in prose without being part of the package.
# `progress(done, total)` is the user's own callback; `simplefilter` is from the standard library.
OUTSIDE = {"print", "len", "list", "dict", "progress", "simplefilter"}


def _hints(func: Any) -> dict[str, Any]:
    try:
        return typing.get_type_hints(func)
    except Exception:
        return {}


def _members(cls: type) -> set[str]:
    names = set(dir(cls))
    if dataclasses.is_dataclass(cls):
        names |= {f.name for f in dataclasses.fields(cls)}
    return names


def _element(tp: Any) -> Any:
    """The item type of ``list[X]``, else ``None``."""
    if typing.get_origin(tp) is list:
        args = typing.get_args(tp)
        return args[0] if args else None
    return None


class Checker(ast.NodeVisitor):
    """Walk one code block, infer simple types and check attributes and call arguments."""

    def __init__(self) -> None:
        self.env: dict[str, Any] = {}
        self.errors: list[str] = []

    # -- type inference -------------------------------------------------------------
    def infer(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Name):
            if node.id in self.env:
                return self.env[node.id]
            return getattr(chatboxrag, node.id, None) if node.id in chatboxrag.__all__ else None
        if isinstance(node, ast.Call):
            target = self.callee(node.func)
            if target is None:
                return None
            if inspect.isclass(target):
                return target
            return _hints(target).get("return")
        if isinstance(node, ast.Attribute):
            base = self.infer(node.value)
            if inspect.isclass(base):
                member = inspect.getattr_static(base, node.attr, None)
                if isinstance(member, property):
                    return _hints(member.fget).get("return")
                if dataclasses.is_dataclass(base):
                    return _hints(base).get(node.attr)
            return None
        if isinstance(node, ast.Subscript):
            return _element(self.infer(node.value))
        return None

    def callee(self, func: ast.AST) -> Any:
        """The function or class a call refers to, if it can be worked out."""
        if isinstance(func, ast.Name):
            if func.id in chatboxrag.__all__:
                return getattr(chatboxrag, func.id)
            return None
        if isinstance(func, ast.Attribute):
            if isinstance(func.value, ast.Name) and func.value.id == "chatboxrag":
                return getattr(chatboxrag, func.attr, None)
            base = self.infer(func.value)
            if inspect.isclass(base):
                return getattr(base, func.attr, None)
        return None

    # -- checks ---------------------------------------------------------------------
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name.split(".")[0] == "chatboxrag" and alias.name != "chatboxrag":
                self.errors.append(f"import of submodule {alias.name} (not public API)")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module == "chatboxrag":
            for alias in node.names:
                if alias.name not in chatboxrag.__all__:
                    self.errors.append(f"chatboxrag has no public name {alias.name}")
        elif node.module and node.module.startswith("chatboxrag"):
            self.errors.append(f"import from {node.module} (not public API)")

    def visit_Assign(self, node: ast.Assign) -> None:
        self.generic_visit(node)
        kind = self.infer(node.value)
        for target in node.targets:
            if isinstance(target, ast.Name):
                if kind is None:
                    self.env.pop(target.id, None)
                else:
                    self.env[target.id] = kind

    def visit_For(self, node: ast.For) -> None:
        self.visit(node.iter)
        item = _element(self.infer(node.iter))
        if isinstance(node.target, ast.Name) and item is not None:
            self.env[node.target.id] = item
        for child in node.body + node.orelse:
            self.visit(child)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.generic_visit(node)
        if isinstance(node.value, ast.Name) and node.value.id == "chatboxrag":
            if node.attr not in chatboxrag.__all__:
                self.errors.append(f"chatboxrag.{node.attr} is not exported (line {node.lineno})")
            return
        base = self.infer(node.value)
        if inspect.isclass(base) and node.attr not in _members(base):
            self.errors.append(
                f"{base.__name__} has no attribute {node.attr!r} (line {node.lineno})"
            )

    def visit_Call(self, node: ast.Call) -> None:
        self.generic_visit(node)
        target = self.callee(node.func)
        if target is None:
            return
        if isinstance(node.func, ast.Attribute):
            base = self.infer(node.func.value)
            if inspect.isclass(base) and isinstance(
                inspect.getattr_static(base, node.func.attr, None), property
            ):
                self.errors.append(
                    f"{base.__name__}.{node.func.attr} is a property; it must not be called "
                    f"(line {node.lineno})"
                )
                return
        self.check_arguments(target, node)

    def check_arguments(self, target: Any, node: ast.Call) -> None:
        try:
            signature = inspect.signature(target)
        except (TypeError, ValueError):
            return
        label = getattr(target, "__qualname__", str(target))
        params = list(signature.parameters.values())
        takes_kwargs = any(p.kind is p.VAR_KEYWORD for p in params)
        names = {p.name for p in params if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
        positional = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        positional = [p for p in positional if p.name not in ("self", "cls")]
        if not any(p.kind is p.VAR_POSITIONAL for p in params) and len(node.args) > len(positional):
            self.errors.append(f"{label}: too many positional arguments (line {node.lineno})")
        for keyword in node.keywords:
            if keyword.arg is None:  # **settings
                continue
            if keyword.arg in names:
                continue
            # **settings of configure/reindex/load are RAGConfig names (plus llm/embeddings)
            extra = {f.name for f in dataclasses.fields(RAGConfig)} | {"llm", "embeddings"}
            if takes_kwargs and keyword.arg in extra:
                continue
            self.errors.append(f"{label}: no argument {keyword.arg!r} (line {node.lineno})")


def test_code_fences_are_balanced() -> None:
    fences = re.findall(r"^```", TEXT, flags=re.M)
    assert len(fences) % 2 == 0, "a code fence is opened or closed twice"
    assert not re.search(r"^```\n```", TEXT, flags=re.M), "two fences in a row"


def test_the_readme_has_python_examples() -> None:
    assert len(BLOCKS) >= 8


@pytest.mark.parametrize("index", range(len(BLOCKS)))
def test_python_blocks_use_real_names_and_arguments(index: int) -> None:
    tree = ast.parse(BLOCKS[index])  # a block that does not parse fails here
    checker = Checker()
    checker.visit(tree)
    assert not checker.errors, "\n".join(checker.errors)


def test_blocks_start_from_a_real_instance() -> None:
    """Guard against the checker silently checking nothing."""
    checker = Checker()
    checker.visit(ast.parse("rag = ChatboxRAG()\nanswer = rag.ask('q')\nanswer.text\n"))
    assert checker.env["rag"] is ChatboxRAG
    assert not checker.errors


@pytest.mark.parametrize(
    "bad",
    [
        "rag = ChatboxRAG()\nrag.nonexistent()",
        "rag = ChatboxRAG()\nrag.ask('q', colour='red')",
        "rag = ChatboxRAG()\nrag.documents()",
        "rag = ChatboxRAG()\nrag.configure(not_a_setting=1)",
        "rag = ChatboxRAG()\nrag.ask('q').nothing",
        "from chatboxrag import not_a_thing",
        "import chatboxrag\nchatboxrag.not_a_thing()",
        "from chatboxrag import RAGConfig\nRAGConfig(top_kk=3)",
    ],
)
def test_the_checker_catches_mistakes(bad: str) -> None:
    checker = Checker()
    checker.visit(ast.parse(bad))
    assert checker.errors


def _prose_names() -> list[str]:
    prose = re.sub(r"^```.*?^```", "", TEXT, flags=re.S | re.M)
    found = re.findall(r"`([A-Za-z_][\w.]*)\([^`]*\)`", prose)
    return sorted(set(found))


def _known_names() -> set[str]:
    names = set(chatboxrag.__all__) | _members(ChatboxRAG)
    for name in chatboxrag.__all__:
        item = getattr(chatboxrag, name)
        if inspect.isclass(item):
            names |= _members(item)
    return names


@pytest.mark.parametrize("dotted", _prose_names())
def test_functions_named_in_the_text_exist(dotted: str) -> None:
    last = dotted.split(".")[-1]
    if dotted in OUTSIDE or last in OUTSIDE:
        return
    assert last in _known_names(), f"the README mentions {dotted}(), which does not exist"


def test_documents_is_a_property() -> None:
    assert isinstance(inspect.getattr_static(ChatboxRAG, "documents"), property)
    assert not isinstance(inspect.getattr_static(ChatboxRAG, "document_info"), property)
    assert "`documents` is a property" in TEXT


def test_the_text_does_not_promise_cloud_or_secrets() -> None:
    assert "api_key" not in TEXT.lower()
