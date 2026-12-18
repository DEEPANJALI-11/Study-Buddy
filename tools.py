"""Tools your agent can call.

To add a new tool: write a function, decorate it with @tool(...), done.
The decorator registers it and builds the JSON schema Claude needs.
"""

import ast
import datetime
import operator
import urllib.request
from pathlib import Path

# The agent may only touch files inside this folder.
WORKSPACE = Path(__file__).parent / "workspace"
WORKSPACE.mkdir(exist_ok=True)

TOOLS = {}    # name -> python function
SCHEMAS = []  # tool definitions sent to the API


def tool(name, description, properties, required):
    def decorator(fn):
        TOOLS[name] = fn
        SCHEMAS.append(
            {
                "name": name,
                "description": description,
                "input_schema": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            }
        )
        return fn

    return decorator


def _safe_path(relative: str) -> Path:
    """Resolve a path and make sure it stays inside WORKSPACE."""
    path = (WORKSPACE / relative).resolve()
    if not path.is_relative_to(WORKSPACE.resolve()):
        raise ValueError("Path is outside the workspace folder.")
    return path


@tool(
    "list_files",
    "List the files in the agent's workspace folder.",
    {},
    [],
)
def list_files() -> str:
    files = sorted(str(p.relative_to(WORKSPACE)) for p in WORKSPACE.rglob("*") if p.is_file())
    return "\n".join(files) if files else "(workspace is empty)"


@tool(
    "read_file",
    "Read a text file from the workspace.",
    {"path": {"type": "string", "description": "File path relative to the workspace"}},
    ["path"],
)
def read_file(path: str) -> str:
    return _safe_path(path).read_text(encoding="utf-8")[:20000]


@tool(
    "write_file",
    "Create or overwrite a text file in the workspace.",
    {
        "path": {"type": "string", "description": "File path relative to the workspace"},
        "content": {"type": "string", "description": "Full text content of the file"},
    },
    ["path", "content"],
)
def write_file(path: str, content: str) -> str:
    target = _safe_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to {path}"


@tool(
    "fetch_url",
    "Download a web page or API response and return its text (first 15000 characters).",
    {"url": {"type": "string", "description": "Full http(s) URL"}},
    ["url"],
)
def fetch_url(url: str) -> str:
    if not url.startswith(("http://", "https://")):
        raise ValueError("URL must start with http:// or https://")
    req = urllib.request.Request(url, headers={"User-Agent": "my-agent/0.1"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read().decode("utf-8", errors="replace")[:15000]


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("Unsupported expression")


@tool(
    "calculate",
    "Evaluate a math expression such as '(12.5 * 4) / 3'. Supports + - * / ** %.",
    {"expression": {"type": "string"}},
    ["expression"],
)
def calculate(expression: str) -> str:
    return str(_eval(ast.parse(expression, mode="eval").body))


@tool(
    "get_current_time",
    "Get the current local date and time.",
    {},
    [],
)
def get_current_time() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def run_tool(name: str, args: dict) -> tuple[str, bool]:
    """Run a tool by name. Returns (output, is_error)."""
    if name not in TOOLS:
        return f"Unknown tool: {name}", True
    try:
        return str(TOOLS[name](**args)), False
    except Exception as exc:  # report errors to the model so it can recover
        return f"{type(exc).__name__}: {exc}", True
