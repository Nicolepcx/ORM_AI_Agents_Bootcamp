"""
Python code editor for the lab steps, plus safe parsing of what attendees type.

Nothing typed here is ever executed. Three shapes are understood, each read from
the syntax tree only:

  parse_literal        a dict / list / string / number, optionally `name = {...}`
  parse_graph_wiring   `workflow.add_node(...)`, `.add_edge(...)`, `.add_conditional_edges(...)`
  parse_model_classes  Pydantic `class X(BaseModel):` field definitions

Node functions, routers and validators always come from the lab's own code; the
editor only decides which of them are used and how they are connected.
"""

import ast
import re
import typing
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import streamlit as st
from code_editor import code_editor
from pydantic import BaseModel, ConfigDict, Field, create_model

START, END = "__start__", "__end__"


@dataclass
class Parsed:
    value: Any = None
    error: Optional[str] = None
    read_as: str = ""

    @property
    def ok(self) -> bool:
        return self.error is None


# ---------------------------------------------------------------- the editor widget
def editor(initial: str, key: str, lines: tuple[int, int] = (6, 22), lang: str = "python") -> str:
    """
    A code editor that reports edits while typing/pasting. Returns the current text.

    `set_editor(key, text)` replaces the content from code (used by "Use this" in the hint ladder
    and by Reset): it bumps a version counter so the component remounts with the new text.
    """
    ss = st.session_state
    version = ss.get(f"{key}__v", 0)
    start = ss.get(f"{key}__initial", initial)
    response = code_editor(
        start, lang=lang, key=f"{key}__{version}", height=list(lines),
        response_mode=["debounce", "blur"], allow_reset=True,
        options={"wrap": True, "showLineNumbers": True, "tabSize": 4},
    )
    # Before the first edit the component returns an empty response
    text = response["text"] if response.get("id") else start
    ss[f"{key}__text"] = text
    return text


def set_editor(key: str, text: str) -> None:
    ss = st.session_state
    ss[f"{key}__initial"] = text
    ss[f"{key}__v"] = ss.get(f"{key}__v", 0) + 1
    ss[f"{key}__text"] = text


def _syntax_error(e: SyntaxError, line_offset: int = 0) -> str:
    line = (e.lineno or 1) - line_offset
    msg = re.sub(r"line (\d+)", lambda m: f"line {max(int(m.group(1)) - line_offset, 1)}", e.msg)
    return f"SyntaxError on line {max(line, 1)}: {msg}"


# ---------------------------------------------------------------- literals
def parse_literal(text: str, expected: type | tuple[type, ...], name: str | None = None) -> Parsed:
    """
    A literal value: `{...}`, or `name = {...}` / `name={...},` as it appears in the notebook.
    Only literals are evaluated (`ast.literal_eval`).
    """
    text = text.strip()
    if not text:
        return Parsed(error="This is empty. Reset the editor or open a hint.")
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        # `name={...},` as a keyword argument: wrap it in a call so the trailing comma is valid
        try:
            call = ast.parse(f"_(\n{text}\n)", mode="eval").body
        except SyntaxError:
            return Parsed(error=_syntax_error(e))
        for kw in call.keywords:
            if name is None or kw.arg == name:
                return _literal(kw.value, expected, read_as=f"{kw.arg}=…")
        if len(call.args) == 1 and not call.keywords:
            return _literal(call.args[0], expected, read_as="literal")
        return Parsed(error=f"Expected `{name} = ...` or just the value.")
    if len(tree.body) != 1:
        return Parsed(error="Expected one value (or one `name = value` assignment).")
    stmt = tree.body[0]
    if isinstance(stmt, ast.Expr):
        return _literal(stmt.value, expected, read_as="literal")
    if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None:
        target = stmt.targets[0] if isinstance(stmt, ast.Assign) else stmt.target
        if name and isinstance(target, ast.Name) and target.id != name:
            return Parsed(error=f"Expected the variable `{name}`, found `{target.id}`.")
        return _literal(stmt.value, expected, read_as="assignment")
    return Parsed(error="Expected a value such as `{...}` or `name = {...}`.")


def _literal(node: ast.AST, expected: type | tuple[type, ...], read_as: str) -> Parsed:
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        return Parsed(error="Only literal values are allowed here (strings, numbers, True/False/None, dicts, lists).")
    if not isinstance(value, expected):
        names = expected.__name__ if isinstance(expected, type) else " or ".join(t.__name__ for t in expected)
        return Parsed(error=f"Expected a {names}, got a {type(value).__name__}.")
    return Parsed(value=value, read_as=read_as)


# ---------------------------------------------------------------- graph wiring
@dataclass
class Wiring:
    """What the `add_node` / `add_edge` / `add_conditional_edges` lines say."""

    nodes: dict[str, str] = field(default_factory=dict)                 # node name -> function name
    edges: list[tuple[str, str]] = field(default_factory=list)          # (source, target)
    conditionals: list[tuple[str, str, dict[str, str] | None]] = field(default_factory=list)  # (source, router, path map)

    def targets(self, source: str) -> set[str]:
        out = {b for a, b in self.edges if a == source}
        for src, _router, mapping in self.conditionals:
            if src == source:
                out |= set(mapping.values()) if mapping else set()
        return out


_WIRING_CALLS = {"add_node", "add_edge", "add_conditional_edges"}


def _node_ref(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name) and node.id in ("START", "END"):
        return START if node.id == "START" else END
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def parse_graph_wiring(text: str, node_functions: dict[str, list[str]], routers: list[str],
                       fixed_nodes: dict[str, str] | None = None) -> Parsed:
    """
    Read LangGraph wiring lines without running them.

    node_functions  node name -> function names it may be bound to (from the lab's code)
    routers         router function names that `add_conditional_edges` may use
    fixed_nodes     nodes the lab has already added (when the editor only holds the edges)

    Returns `Parsed(value=Wiring)`; errors carry the line number.
    """
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        return Parsed(error=_syntax_error(e))

    wiring = Wiring(nodes=dict(fixed_nodes or {}))
    known = set(node_functions) | set(wiring.nodes)

    def fail(stmt: ast.AST, msg: str) -> Parsed:
        return Parsed(error=f"Line {getattr(stmt, 'lineno', '?')}: {msg}")

    for stmt in tree.body:
        call = stmt.value if isinstance(stmt, (ast.Expr, ast.Assign)) else None
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
            return fail(stmt, "only `add_node(...)`, `add_edge(...)` and `add_conditional_edges(...)` calls are read here.")
        method = call.func.attr
        if method == "compile":
            continue  # `app = workflow.compile(...)` is done by the lab
        if method not in _WIRING_CALLS:
            return fail(stmt, f"`{method}` isn't a wiring call. Use `add_node`, `add_edge` or `add_conditional_edges`.")
        args = list(call.args)

        if method == "add_node":
            if len(args) != 2 or _node_ref(args[0]) is None or not isinstance(args[1], ast.Name):
                return fail(stmt, 'expected `add_node("name", function)`.')
            name, fn = _node_ref(args[0]), args[1].id
            if name not in node_functions:
                return fail(stmt, f'there is no node called "{name}" in this lab. Available: {", ".join(sorted(node_functions))}.')
            if fn not in node_functions[name]:
                return fail(stmt, f'`{fn}` is not a function this lab defines for "{name}". Use `{node_functions[name][0]}`.')
            wiring.nodes[name] = fn

        elif method == "add_edge":
            if len(args) != 2 or None in (_node_ref(args[0]), _node_ref(args[1])):
                return fail(stmt, 'expected `add_edge(source, target)` with node names in quotes, or `START` / `END`.')
            a, b = _node_ref(args[0]), _node_ref(args[1])
            for ref in (a, b):
                if ref not in (START, END) and ref not in known:
                    return fail(stmt, f'unknown node "{ref}". Available: {", ".join(sorted(known))}.')
            if a == END or b == START:
                return fail(stmt, "edges run from `START` towards `END`, not the other way round.")
            wiring.edges.append((a, b))

        else:  # add_conditional_edges
            if len(args) not in (2, 3) or _node_ref(args[0]) is None or not isinstance(args[1], ast.Name):
                return fail(stmt, 'expected `add_conditional_edges("source", router, {"label": "target", ...})`.')
            src, router = _node_ref(args[0]), args[1].id
            if src != START and src not in known:
                return fail(stmt, f'unknown node "{src}". Available: {", ".join(sorted(known))}.')
            if router not in routers:
                return fail(stmt, f"`{router}` is not a router this lab defines. Available: {', '.join(routers)}.")
            mapping = None
            if len(args) == 3:
                if not isinstance(args[2], ast.Dict):
                    return fail(stmt, "the third argument is the path map, a dict like `{\"tools\": \"tools\", END: END}`.")
                mapping = {}
                for k, v in zip(args[2].keys, args[2].values):
                    kr, vr = _node_ref(k), _node_ref(v)
                    if kr is None or vr is None:
                        return fail(stmt, "path map keys and values must be quoted names or `END`.")
                    if vr not in (START, END) and vr not in known:
                        return fail(stmt, f'unknown node "{vr}" in the path map.')
                    mapping[kr] = vr
            wiring.conditionals.append((src, router, mapping))

    return Parsed(value=wiring, read_as="graph wiring")


# ---------------------------------------------------------------- Pydantic classes
_BASE_TYPES: dict[str, Any] = {"str": str, "int": int, "float": float, "bool": bool, "Any": Any, "None": type(None)}
_FIELD_KWARGS = {"default", "description", "min_length", "max_length", "ge", "le", "gt", "lt", "pattern", "examples"}
_FACTORIES = {"list": list, "dict": dict}


class _ClassError(Exception):
    def __init__(self, node: ast.AST, msg: str):
        super().__init__(f"Line {getattr(node, 'lineno', '?')}: {msg}")


def _annotation(node: ast.AST, types: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant) and node.value is None:
        return type(None)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):  # forward reference "Model"
        if node.value in types:
            return types[node.value]
        raise _ClassError(node, f"unknown type `{node.value}`.")
    if isinstance(node, ast.Name):
        if node.id in types:
            return types[node.id]
        raise _ClassError(node, f"unknown type `{node.id}`. Available: {', '.join(sorted(types))}, list[...], "
                                "dict[str, ...], Optional[...], Literal[...].")
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return typing.Union[_annotation(node.left, types), _annotation(node.right, types)]
    if isinstance(node, ast.Subscript):
        head = node.value.id if isinstance(node.value, ast.Name) else (
            node.value.attr if isinstance(node.value, ast.Attribute) else None)
        inner = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        if head in ("list", "List") and len(inner) == 1:
            return list[_annotation(inner[0], types)]
        if head in ("dict", "Dict") and len(inner) == 2:
            return dict[_annotation(inner[0], types), _annotation(inner[1], types)]
        if head == "Optional" and len(inner) == 1:
            return Optional[_annotation(inner[0], types)]
        if head == "Literal":
            try:
                return typing.Literal[tuple(ast.literal_eval(e) for e in inner)]
            except (ValueError, TypeError):
                raise _ClassError(node, "`Literal[...]` takes plain values such as `Literal[\"a\", \"b\"]`.")
    raise _ClassError(node, "this type isn't supported here. Use str, int, float, bool, list[...], dict[str, ...], "
                            "Optional[...], Literal[...] or one of the lab's models.")


def _default(node: ast.AST | None) -> Any:
    if node is None:
        return ...
    if isinstance(node, ast.Constant) and node.value is Ellipsis:
        return ...
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Field":
        kwargs: dict[str, Any] = {}
        if node.args:
            if len(node.args) > 1:
                raise _ClassError(node, "`Field(...)` takes at most one positional argument (the default).")
            kwargs["default"] = _default(node.args[0])
        for kw in node.keywords:
            if kw.arg == "default_factory":
                if not (isinstance(kw.value, ast.Name) and kw.value.id in _FACTORIES):
                    raise _ClassError(node, "`default_factory` can be `list` or `dict` here.")
                kwargs["default_factory"] = _FACTORIES[kw.value.id]
            elif kw.arg in _FIELD_KWARGS:
                try:
                    kwargs[kw.arg] = ast.literal_eval(kw.value)
                except (ValueError, TypeError):
                    raise _ClassError(node, f"`{kw.arg}=` must be a plain value.")
            else:
                raise _ClassError(node, f"`Field({kw.arg}=...)` isn't supported here. Supported: "
                                        f"{', '.join(sorted(_FIELD_KWARGS | {'default_factory'}))}.")
        return Field(**kwargs)
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError):
        raise _ClassError(node, "defaults must be plain values or `Field(...)`.")


def parse_model_classes(text: str, validators: Callable[[], dict[str, Any]] | None = None,
                        extra_types: dict[str, Any] | None = None,
                        config: ConfigDict | None = None) -> Parsed:
    """
    Read one or more `class Name(BaseModel):` definitions and build real Pydantic models from them.

    Field annotations and defaults are read from the syntax tree. Methods are never run:
    a method is accepted only if its *name* is one of the lab's validators, and then the lab's own
    implementation is attached. Deleting the method switches that validator off.

    Returns `Parsed(value={"ClassName": Model, ...})` in definition order.
    """
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        return Parsed(error=_syntax_error(e))

    types = dict(_BASE_TYPES) | dict(extra_types or {})
    models: dict[str, type[BaseModel]] = {}
    try:
        for stmt in tree.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                continue  # imports are already done by the lab
            if not isinstance(stmt, ast.ClassDef):
                raise _ClassError(stmt, "only `class Name(BaseModel):` definitions are read here.")
            if not any(isinstance(b, ast.Name) and b.id == "BaseModel" for b in stmt.bases):
                raise _ClassError(stmt, f"`{stmt.name}` must inherit from `BaseModel`.")
            available = validators() if validators else {}
            fields: dict[str, Any] = {}
            used: dict[str, Any] = {}
            for item in stmt.body:
                if isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant):
                    continue  # docstring
                if isinstance(item, ast.Pass):
                    continue
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    fields[item.target.id] = (_annotation(item.annotation, types), _default(item.value))
                elif isinstance(item, ast.Assign) and any(
                        isinstance(t, ast.Name) and t.id == "model_config" for t in item.targets):
                    continue  # the lab sets the config
                elif isinstance(item, ast.FunctionDef):
                    if item.name not in available:
                        hint = f" Available here: {', '.join(sorted(available))}." if available else ""
                        raise _ClassError(item, f"`{item.name}` isn't one of this lab's validators, and new methods "
                                                f"can't be defined in the lab editor.{hint}")
                    used[item.name] = available[item.name]
                else:
                    raise _ClassError(item, "expected a field like `name: str` or `tags: list[str] = Field(default_factory=list)`.")
            if not fields:
                raise _ClassError(stmt, f"`{stmt.name}` has no fields yet.")
            try:
                model = create_model(stmt.name, __config__=config, __validators__=used or None, **fields)
            except Exception as e:  # e.g. a validator that points at a field you removed
                raise _ClassError(stmt, f"Pydantic could not build `{stmt.name}`: {str(e).splitlines()[0]}")
            models[stmt.name] = model
            types[stmt.name] = model
    except _ClassError as e:
        return Parsed(error=str(e))
    if not models:
        return Parsed(error="No class found. Start with `class Name(BaseModel):`.")
    return Parsed(value=models, read_as=", ".join(models))
