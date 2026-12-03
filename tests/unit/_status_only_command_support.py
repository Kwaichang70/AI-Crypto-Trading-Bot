"""
tests/unit/_status_only_command_support.py
-------------------------------------------
The status-code-only check for ``curl`` and ``wget`` lines in the runbooks, shared by
test_cf9740a_next_image_block.py (the Caddy runbook) and test_cf9737_r4_runbooks.py (the
operator fallback page). Moved from the first file (D-055); the required output option is a
parameter and the key-literal check is opt-in. CF-97-63: an allowlist. Each command is tokenised
with ``shlex``; every option must be in a fixed table with a checked value, and the line must
carry exactly one URL, one output option and one ``-w``. Anything else, including abbreviations
and options added by a later curl or wget, fails by default. Not collected by pytest.
"""

from __future__ import annotations

import re
import shlex

# A command: the tool word, then an option, quote, variable, bracket or brace, a URL of any scheme,
# or user@host[:port]/path (not prose).
COMMAND = re.compile(
    r"\b(curl|wget)\s+(?=[-'\"$\\\[{]|\w+://|[\w.@-]+(?::\d+)?/|[\w.@-]+:\d+)", re.IGNORECASE
)
CONTINUATION = re.compile(r"\\\r?\n\s*")  # joined before the line loop (LF or CRLF files)
ANY_TOOL = re.compile(r"\b(?:curl|wget)\b", re.IGNORECASE)
# `-H @<(hdrs api)`: the helper's header file. Only this process substitution is understood; the
# placeholder holds a NUL so that a literal word in a runbook cannot pass for it.
PROCSUB = re.compile(r"<\(hdrs (?:api|admin)(?: (?:api|admin|live))*\)")
HDRS = "\x00hdrs"
WRITE_OUT_VARIABLE = re.compile(r"%[a-z_]*\{(?:[^}]*\})?")  # %{x}, %header{x}, %output{x}
ALLOWED_WRITE_OUT = {"%{http_code}", "%{size_download}"}
# A key in the command line itself (opt-in): a literal header or an expanded key variable.
KEY_LITERAL = re.compile(r"X-(?:API|Admin)-Key\s*:|\$\{?(?:API_KEY|ADMIN_KEY)\b", re.IGNORECASE)
# option -> (takes a value, name used for the value check). Nothing else is allowed.
CURL_OPTIONS = {
    "-s": None, "--silent": None, "-S": None, "--show-error": None, "-f": None, "--fail": None,
    "--path-as-is": None,
    "-o": "o", "--output": "o", "-w": "w", "--write-out": "w", "-X": "X", "--request": "X",
    "-H": "H", "--header": "H", "-m": "m", "--max-time": "m", "-d": "d", "--data": "d",
}  # fmt: skip
WGET_OPTIONS = {"-q": None, "--quiet": None, "-O": "O", "--output-document": "O"}
_VALUE_OK = {
    "X": re.compile(r"[A-Z]+|\$\{?\w+\}?"),
    "m": re.compile(r"\d+"),
    "H": re.compile(r"[^@].*|@\x00hdrs"),
    "d": re.compile(r"[^@].*"),
    "O": re.compile(r"/dev/null"),
}
_STOP = {";", "|", "||", "&", "&&", ")"}


def _tokens(text: str, span: bool = False) -> tuple[list[str], list[str]]:
    """The tokens of the command that starts the text; it ends at a separator, or at a backtick
    when the command sits inside a markdown code span (``span``); a quoted backtick is literal."""
    lex = shlex.shlex(PROCSUB.sub(HDRS, text), posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    tokens: list[str] = []
    problems: list[str] = []
    try:
        for tok in lex:
            head = tok.split("`")[0] if span else tok
            if tok in _STOP:
                break
            if head != tok:  # the end of the code span
                tokens += [head] if head else []
                break
            tokens.append(tok)
    except ValueError as err:
        problems.append(f"cannot tokenise ({err})")
    return tokens, problems


def option_problems(
    tokens: list[str], table: dict[str, str | None], outputs: set[str], *, command: bool = True
) -> list[str]:
    """Allowlist check of one tool's arguments. With ``command`` the line must also have one URL,
    one ``-w`` that starts with the status code and one output option from ``outputs``."""
    problems: list[str] = []
    seen: dict[str, list[str]] = {}
    urls: list[str] = []
    wget = table is WGET_OPTIONS
    if not wget and HDRS in "".join(tokens) and tokens[:1] != ["-q"]:
        problems.append("a key-bearing curl needs -q as its first argument (no curlrc)")
    problems += [f"command substitution in {t!r}" for t in tokens if "$(" in t]
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        i += 1
        if tok == "$@":  # the helpers' extra arguments; the call lines are checked on their own
            continue
        if not tok.startswith("-") or tok == "-":
            urls.append(tok)
            continue
        if tok == "-q" and not wget:  # ignores curlrc, but only as the very first argument
            if i != 1:
                problems.append("-q is only effective as the first argument")
            continue
        name, eq, value = tok.partition("=") if wget and tok.startswith("--") else (tok, "", "")
        # A short cluster is one flag per letter; an option with a value ends it (`-so -`).
        flags = [(f"-{c}", j) for j, c in enumerate(tok[1:], 2)] if tok[1] != "-" else [(name, 0)]
        for flag, j in flags:
            if flag not in table:
                problems.append(f"option not allowed: {flag} in {tok!r}")
                break
            kind = table[flag]
            if kind is None:
                continue
            if j == 0:
                if not eq:
                    value, i = (tokens[i], i + 1) if i < len(tokens) else ("", i)
            else:
                value = tok[j:]
                if not value:
                    value, i = (tokens[i], i + 1) if i < len(tokens) else ("", i)
            seen.setdefault(kind, []).append(value)
            break
    for kind, values in seen.items():
        for value in values:
            ok = _VALUE_OK.get(kind)
            if kind == "o":
                bad = value not in outputs
            elif kind == "w":
                bad = not value.startswith("%{http_code}") or "%" in WRITE_OUT_VARIABLE.sub(
                    lambda m: "" if m.group(0) in ALLOWED_WRITE_OUT else "%", value
                ).replace("%%", "")
            else:
                bad = ok is not None and not ok.fullmatch(value)
            if bad:
                problems.append(f"value {value!r} not allowed for -{kind}")
    if not command:  # the helper supplies the URL, the output and the -w
        problems += [f"-{k} not allowed on a call line" for k in ("o", "w") if k in seen]
        problems += [f"a URL or redirect on a call line: {u}" for u in urls]
    if command:
        key = "O" if wget else "o"
        if len(seen.get(key, [])) != 1:
            problems.append(f"exactly one output option -{key} is required")
        if not wget and len(seen.get("w", [])) != 1:
            problems.append("exactly one -w '%{http_code}...' is required")
        if len(urls) != 1:
            problems.append(f"exactly one URL is required, found {len(urls)}")
    return problems


def command_problems(
    text: str,
    *,
    curl_outputs: tuple[str, ...] = ("-o /dev/null",),
    forbid_key_literals: bool = False,
) -> list[str]:
    """Every `curl -`/`wget -` line (fenced, indented or inside an inline span) must print only a
    status code: one tool per line, only allowlisted options with checked values, output to one
    of ``curl_outputs`` or /dev/null for wget, and with ``forbid_key_literals`` no key in it."""
    problems: list[str] = []
    outputs = {shlex.split(o)[1] for o in curl_outputs}
    for ln in CONTINUATION.sub(" ", text).splitlines():
        match = COMMAND.search(ln)
        if not match:
            continue
        if len(ANY_TOOL.findall(ln)) != 1:
            problems.append(f"exactly one curl/wget per line: {ln.strip()}")
        curl = match.group(1).lower() == "curl"
        tokens, found = _tokens(ln[match.start() :], ln[: match.start()].count("`") % 2 == 1)
        found += option_problems(
            tokens[1:], CURL_OPTIONS if curl else WGET_OPTIONS, outputs, command=True
        )
        problems += [f"{p}: {ln.strip()}" for p in found]
        if curl and forbid_key_literals and KEY_LITERAL.search(ln):
            problems.append(f"a key in the command line: {ln.strip()}")
    return problems


def call_problems(text: str) -> list[str]:
    """The extra arguments of the page's `call_api METHOD PATH ...` lines reach curl through the
    helper's ``"$@"``, so they get the same options allowlist (no URL, output or -w)."""
    problems: list[str] = []
    for ln in CONTINUATION.sub(" ", text).splitlines():
        if re.match(r"call_(?:api|admin)\s", ln):
            tokens, found = _tokens(ln)
            found += option_problems(tokens[3:], CURL_OPTIONS, set(), command=False)
            found += ["a key in the command line"] * bool(KEY_LITERAL.search(ln))
            problems += [f"{p}: {ln.strip()}" for p in found]
    return problems
