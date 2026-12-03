"""
tests/unit/_status_only_command_support.py
-------------------------------------------
The status-code-only check for ``curl`` and ``wget`` lines in the runbooks, shared by
test_cf9740a_next_image_block.py (the Caddy runbook) and test_cf9737_r4_runbooks.py (the
operator fallback page). Moved from the first file without a change of behaviour (D-055); the
required output option is now a parameter and the key-literal check, off by default, is
case-insensitive. Not collected by pytest (leading underscore).
"""

from __future__ import annotations

import re

COMMAND = re.compile(r"\b(curl|wget) -", re.IGNORECASE)
ANY_TOOL = re.compile(r"\b(?:curl|wget)\b", re.IGNORECASE)
# A short-flag cluster is `-` + letters (`-s`, `-sv`, `-sD`); long options start with `--`.
CURL_FORBIDDEN = re.compile(
    r"(?<!\S)(?:-(?!-)[A-Za-z]*[ivDO][A-Za-z]*(?![\w-])"  # -i -v -D -O alone or in a cluster
    r"|-(?!-)[A-Za-z]*o\s*-(?:\s|$)"  # -o - and -so -
    r"|--(?:include|verbose|trace\S*|dump-header|output)(?![\w-])"
    r"|-w\s*@)"  # format read from a file or stdin
)
WGET_FORBIDDEN = re.compile(
    r"(?<!\S)(?:-(?!-)[A-Za-z]*S[A-Za-z]*(?![\w-])"  # -S alone or in a cluster
    r"|-(?!-)[A-Za-z]*O\s*-(?:\s|$)"  # -O - and -qO -
    r"|--server-response(?![\w-])|--output-document[= ]-)"
)
WRITE_OUT_VARIABLE = re.compile(r"%[a-z_]*\{(?:[^}]*\})?")  # %{x}, %header{x}, %output{x}
ALLOWED_WRITE_OUT = {"%{http_code}", "%{size_download}"}
# A key in the command line itself (opt-in): a literal header or an expanded key variable.
KEY_LITERAL = re.compile(r"X-(?:API|Admin)-Key\s*:|\$\{?(?:API_KEY|ADMIN_KEY)\b", re.IGNORECASE)


def command_problems(
    text: str,
    *,
    curl_outputs: tuple[str, ...] = ("-o /dev/null",),
    forbid_key_literals: bool = False,
) -> list[str]:
    """Every `curl -`/`wget -` line (fenced, indented or inside an inline span) must print only a
    status code: one tool per line, output to ``curl_outputs`` (any one of them) or /dev/null for
    wget, no header or body options, and with ``forbid_key_literals`` no key in the line."""
    problems: list[str] = []
    for ln in text.splitlines():
        match = COMMAND.search(ln)
        if not match:
            continue
        if len(ANY_TOOL.findall(ln)) != 1:
            problems.append(f"exactly one curl/wget per line: {ln.strip()}")
        if match.group(1).lower() == "curl":
            extra = [v for v in WRITE_OUT_VARIABLE.findall(ln) if v not in ALLOWED_WRITE_OUT]
            problems += [f"-w variable {v!r} not allowed: {ln.strip()}" for v in extra]
            if not any(o in ln for o in curl_outputs):
                problems.append(f"missing {curl_outputs[0]!r}: {ln.strip()}")
            if "-w '%{http_code}" not in ln:
                problems.append(f'missing "-w \'%{{http_code}}": {ln.strip()}')
            forbidden = CURL_FORBIDDEN
            if forbid_key_literals and KEY_LITERAL.search(ln):
                problems.append(f"a key in the command line: {ln.strip()}")
        else:
            if "-O /dev/null" not in ln:
                problems.append(f"missing '-O /dev/null': {ln.strip()}")
            forbidden = WGET_FORBIDDEN
        if forbidden.search(ln):
            problems.append(f"forbidden option: {ln.strip()}")
    return problems
