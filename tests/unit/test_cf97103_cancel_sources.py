"""CF-97-103 (SE-97100-01, RK-97100-06, D-148): nothing in the research and run handlers can cancel
a handler mid-statement. CF-97-100 was closed on that premise."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FILES = ("routers/runs.py", "routers/optimize.py", "routers/ml.py", "services/live_presence.py")
NAMES = {"is_disconnected", "BackgroundTasks", "StreamingResponse", "wait_for"}
NAMES |= {"fail_after", "move_on_after"}
TIMEOUTS = {"timeout", "timeout_at", "timeouts"}  # only through asyncio or anyio
STOP_HANDLERS = ("stop_run", "emergency_stop_run")  # each may wait once on a shielded task


def _last(node: ast.AST) -> str:
    return node.id if isinstance(node, ast.Name) else getattr(node, "attr", "")


def _root(node: ast.AST) -> str:
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else ""


def cancel_sources(source: str, is_runs: bool = False) -> tuple[list[int], dict[str, int]]:
    """Lines of cancel sources, and the shielded waits found per stop handler."""
    hits: list[int] = []
    waits: dict[str, int] = {}
    mods = {"asyncio", "anyio"}

    def visit(node: ast.AST, fn: str) -> None:
        fn = node.name if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) else fn
        children = list(ast.iter_child_nodes(node))
        if isinstance(node, ast.Import):
            mods.update(a.asname for a in node.names if a.asname and a.name in mods)
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0] in mods
            hits.extend(
                node.lineno for a in node.names if a.name in NAMES or (a.name in TIMEOUTS and root)
            )
        elif isinstance(node, ast.Call) and is_runs and _last(node.func) == "wait_for":
            first = node.args[0] if node.args else None
            shield = first.func if isinstance(first, ast.Call) else None
            if (
                fn in STOP_HANDLERS
                and fn not in waits
                and isinstance(shield, ast.Attribute)
                and shield.attr == "shield"
                and _root(shield) in mods
            ):
                waits[fn] = 1  # the one allowed wait: its ``wait_for`` name is not a hit
                children.remove(node.func)
        elif isinstance(node, ast.Name | ast.Attribute):
            timeout = (
                isinstance(node, ast.Attribute) and node.attr in TIMEOUTS and _root(node) in mods
            )
            if _last(node) in NAMES or timeout:
                hits.append(node.lineno)
        for child in children:
            visit(child, fn)

    visit(ast.parse(source), "")
    return hits, waits


@pytest.mark.parametrize("path", FILES)
def test_cf97103_no_cancel_source_in_the_handlers(path: str) -> None:
    hits, waits = cancel_sources(
        (ROOT / "apps/api" / path).read_text("utf-8"), path.endswith("runs.py")
    )
    assert hits == [], (
        f"cancel source at {path}:{hits}: re-open CF-97-100 (arbiter) before adding one"
    )
    assert waits == ({"stop_run": 1, "emergency_stop_run": 1} if path.endswith("runs.py") else {})


SHIELDED = "async def {}(t):\n    return await asyncio.wait_for(asyncio.shield(t), timeout=35)\n"
PLANTED = {
    "unshielded in stop_run": ("async def stop_run(t):\n    await asyncio.wait_for(t, 1)\n", True),
    "shielded elsewhere": (SHIELDED.format("create_run"), True),
    "a third call": ("".join(SHIELDED.format(n) for n in (*STOP_HANDLERS, "third")), True),
    "second in one handler": (
        SHIELDED.format("stop_run") + SHIELDED.split("\n", 1)[1],
        True,
    ),
    "stop handler outside runs.py": (SHIELDED.format("stop_run"), False),
    "aliased import": ("from asyncio import wait_for as w\n", True),
    "aliased module": (
        "import asyncio as a\n\nasync def f(t):\n    async with a.timeout(1):\n        pass\n",
        False,
    ),
    "asyncio.tasks": ("async def f(t):\n    await asyncio.tasks.wait_for(t, 1)\n", False),
    "anyio": ("async def f():\n    with anyio.fail_after(1):\n        pass\n", False),
    "asyncio.timeout": (
        "async def f():\n    async with asyncio.timeout(1):\n        pass\n",
        False,
    ),
    "timeout_at": ("async def f():\n    async with asyncio.timeout_at(1):\n        pass\n", False),
    "from asyncio import timeout": ("from asyncio import timeout\n", False),
    "asyncio.timeouts": (
        "async def f():\n    async with asyncio.timeouts.timeout(1): ...\n",
        False,
    ),
    "keyword fut=": (
        "async def stop_run(t):\n    await asyncio.wait_for(fut=asyncio.shield(t))\n",
        True,
    ),
    "bare shield after from-import": (
        "from asyncio import shield\n"
        + SHIELDED.format("stop_run").replace("asyncio.shield", "shield"),
        True,
    ),
    "local def shield": (
        "def shield(t): ...\n" + SHIELDED.format("stop_run").replace("asyncio.shield", "shield"),
        True,
    ),
    "foo.shield": (SHIELDED.format("stop_run").replace("asyncio.shield", "foo.shield"), True),
    "shield passed uncalled": (
        "async def stop_run(t):\n    await asyncio.wait_for(asyncio.shield, t)\n",
        True,
    ),
    "from asyncio import timeouts": ("from asyncio import timeouts\n", False),
    "asyncio call that is not shield": (
        SHIELDED.format("stop_run").replace("shield", "sleep"),
        True,
    ),
    "BackgroundTasks": ("def f(background: BackgroundTasks) -> None: ...\n", False),
    "StreamingResponse": ("from starlette.responses import StreamingResponse\n", False),
    "is_disconnected": ("async def f(r):\n    return await r.is_disconnected()\n", False),
    "move_on_after": ("from anyio import move_on_after\n", False),
}


@pytest.mark.parametrize(("source", "is_runs"), PLANTED.values(), ids=list(PLANTED))
def test_cf97103_each_planted_cancel_source_is_detected(source: str, is_runs: bool) -> None:
    assert cancel_sources(source, is_runs)[0], "a planted cancel source must be detected"
