"""
Local Gemma 4 Agent with Tool Use
==================================
A self-contained agent that connects to a local Ollama instance running Gemma 4,
implements a proper tool-calling loop, and exposes an HTTP API for the web UI.

Usage:
    1. Install Ollama and pull a Gemma 4 model:
         ollama pull gemma4:12b    (or gemma4:e4b, gemma4:26b-a4b)
    2. pip install requests flask
    3. python agent.py
    4. Open http://localhost:5005 in your browser

The agent has 5 built-in tools:
    - web_search: Search the web via DuckDuckGo (no API key needed)
    - calculator: Evaluate math expressions safely
    - read_file: Read local files
    - list_files: List directory contents
    - run_python: Execute Python code in a subprocess sandbox

You can add your own tools by adding to the TOOLS dict.
"""

import json
import os
import re
import subprocess
import sys
import math
import time
import datetime
import traceback
from pathlib import Path
from textwrap import dedent
from typing import Any
from urllib.parse import quote_plus

try:
    import requests
except ImportError:
    sys.exit("Missing dependency: pip install requests")

try:
    from flask import Flask, request, jsonify, Response
except ImportError:
    sys.exit("Missing dependency: pip install flask")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OLLAMA_BASE = os.environ.get("OLLAMA_BASE", "http://localhost:11434")
MODEL = os.environ.get("AGENT_MODEL", "gemma4:12b")
MAX_TOOL_ROUNDS = 6          # max consecutive tool-call rounds before forcing a text reply
TEMPERATURE = 0.4
CONTEXT_WINDOW = 8192         # adjust based on your GPU memory
PORT = int(os.environ.get("AGENT_PORT", "5005"))

# ---------------------------------------------------------------------------
# Tool definitions (JSON Schema style — Gemma 4 understands these)
# ---------------------------------------------------------------------------

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current information. Use when you need facts, news, documentation, or anything beyond your training data.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a mathematical expression. Supports arithmetic, trig, logarithms, and constants like pi and e.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Math expression to evaluate, e.g. 'sqrt(144) + log(100)'"
                    }
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file on the local filesystem.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute or relative file path"
                    },
                    "max_lines": {
                        "type": "integer",
                        "description": "Maximum number of lines to return (default: 200)"
                    }
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and directories at a given path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory path to list (default: current directory)"
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Execute a Python snippet and return stdout/stderr. Use for data processing, calculations, or quick scripts. The code runs in a subprocess with a 30-second timeout.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code to execute"
                    }
                },
                "required": ["code"]
            }
        }
    },
]


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def tool_web_search(query: str) -> str:
    """Search DuckDuckGo HTML and scrape results. No API key needed."""
    try:
        url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
        headers = {"User-Agent": "Mozilla/5.0 (compatible; LocalAgent/1.0)"}
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()

        # Quick-and-dirty extraction of result snippets
        results = []
        # DuckDuckGo HTML results are in <a class="result__a"> and <a class="result__snippet">
        from html.parser import HTMLParser

        class DDGParser(HTMLParser):
            def __init__(self):
                super().__init__()
                self.in_title = False
                self.in_snippet = False
                self.current = {}
                self.results = []

            def handle_starttag(self, tag, attrs):
                attrs_d = dict(attrs)
                cls = attrs_d.get("class", "")
                if tag == "a" and "result__a" in cls:
                    self.in_title = True
                    self.current = {"title": "", "snippet": "", "url": attrs_d.get("href", "")}
                if tag == "a" and "result__snippet" in cls:
                    self.in_snippet = True

            def handle_endtag(self, tag):
                if tag == "a" and self.in_title:
                    self.in_title = False
                if tag == "a" and self.in_snippet:
                    self.in_snippet = False
                    if self.current.get("title"):
                        self.results.append(dict(self.current))
                    self.current = {}

            def handle_data(self, data):
                if self.in_title:
                    self.current["title"] += data.strip()
                elif self.in_snippet:
                    self.current["snippet"] += data.strip()

        parser = DDGParser()
        parser.feed(resp.text)
        results = parser.results[:5]

        if not results:
            return f"No results found for: {query}"

        out = []
        for i, r in enumerate(results, 1):
            out.append(f"{i}. **{r['title']}**\n   {r['snippet']}")
        return "\n\n".join(out)

    except Exception as e:
        return f"Search failed: {e}"


def tool_calculator(expression: str) -> str:
    """Safely evaluate a math expression."""
    allowed_names = {
        k: v for k, v in math.__dict__.items() if not k.startswith("_")
    }
    allowed_names.update({"abs": abs, "round": round, "min": min, "max": max})
    try:
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return str(result)
    except Exception as e:
        return f"Error evaluating '{expression}': {e}"


def tool_read_file(path: str, max_lines: int = 200) -> str:
    """Read a file, returning up to max_lines."""
    try:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            return f"File not found: {path}"
        if not p.is_file():
            return f"Not a file: {path}"
        if p.stat().st_size > 5_000_000:
            return f"File too large ({p.stat().st_size} bytes). Max 5 MB."
        lines = p.read_text(errors="replace").splitlines()
        truncated = len(lines) > max_lines
        content = "\n".join(lines[:max_lines])
        if truncated:
            content += f"\n\n... ({len(lines) - max_lines} more lines truncated)"
        return content
    except Exception as e:
        return f"Error reading file: {e}"


def tool_list_files(path: str = ".") -> str:
    """List directory contents."""
    try:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            return f"Path not found: {path}"
        if not p.is_dir():
            return f"Not a directory: {path}"
        entries = sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
        lines = []
        for entry in entries[:100]:
            prefix = "📁 " if entry.is_dir() else "📄 "
            size = ""
            if entry.is_file():
                s = entry.stat().st_size
                if s < 1024:
                    size = f" ({s} B)"
                elif s < 1024 * 1024:
                    size = f" ({s // 1024} KB)"
                else:
                    size = f" ({s // (1024 * 1024)} MB)"
            lines.append(f"{prefix}{entry.name}{size}")
        result = f"Contents of {p}:\n\n" + "\n".join(lines)
        if len(list(p.iterdir())) > 100:
            result += "\n\n... (100+ entries, showing first 100)"
        return result
    except Exception as e:
        return f"Error listing directory: {e}"


def tool_run_python(code: str) -> str:
    """Execute Python code in a subprocess with a timeout."""
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, timeout=30,
            cwd=str(Path.home())
        )
        output = ""
        if result.stdout:
            output += result.stdout
        if result.stderr:
            output += ("\n--- stderr ---\n" + result.stderr) if output else result.stderr
        if not output.strip():
            output = "(no output)"
        return output[:10_000]  # cap output length
    except subprocess.TimeoutExpired:
        return "Error: code execution timed out (30s limit)"
    except Exception as e:
        return f"Error running code: {e}"


# Map tool names to implementations
TOOL_DISPATCH = {
    "web_search":  lambda args: tool_web_search(args["query"]),
    "calculator":  lambda args: tool_calculator(args["expression"]),
    "read_file":   lambda args: tool_read_file(args["path"], args.get("max_lines", 200)),
    "list_files":  lambda args: tool_list_files(args.get("path", ".")),
    "run_python":  lambda args: tool_run_python(args["code"]),
}


# ---------------------------------------------------------------------------
# Ollama API client
# ---------------------------------------------------------------------------

# Whether to use /api/generate instead of /api/chat (old Ollama versions)
USE_LEGACY_API = False


def check_ollama():
    """Verify Ollama is running, the model is available, and /api/chat works."""
    global USE_LEGACY_API
    try:
        r = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=5)
        r.raise_for_status()
        models = [m["name"] for m in r.json().get("models", [])]
        # Check for exact or partial match
        matched = any(MODEL in m or m.startswith(MODEL.split(":")[0]) for m in models)
        if not matched:
            print(f"⚠  Model '{MODEL}' not found in Ollama. Available: {models}")
            print(f"   Run: ollama pull {MODEL}")
            return False

        # Probe /api/chat to make sure this Ollama version supports it
        try:
            probe = requests.post(
                f"{OLLAMA_BASE}/api/chat",
                json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "stream": False},
                timeout=30,
            )
            if probe.status_code == 404:
                print(f"⚠  Ollama at {OLLAMA_BASE} does not support /api/chat")
                print(f"   You need Ollama 0.20+ for Gemma 4 tool calling.")
                print(f"   Update: curl -fsSL https://ollama.com/install.sh | sh")

                # Try /api/generate as version check
                probe2 = requests.post(
                    f"{OLLAMA_BASE}/api/generate",
                    json={"model": MODEL, "prompt": "hi", "stream": False},
                    timeout=30,
                )
                if probe2.ok:
                    print(f"   → /api/generate works — falling back to legacy mode")
                    USE_LEGACY_API = True
                    return True
                return False
        except Exception:
            pass  # probe failed but that's ok, we'll handle it in chat_completion

        return True
    except requests.ConnectionError:
        print(f"✗ Cannot connect to Ollama at {OLLAMA_BASE}")
        print("  Make sure Ollama is running: ollama serve")
        return False


def chat_completion(messages: list[dict], stream: bool = False) -> dict | requests.Response:
    """
    Call Ollama's /api/chat endpoint with tool definitions.
    Falls back to /api/generate (legacy) if /api/chat isn't available.
    """
    global USE_LEGACY_API

    if USE_LEGACY_API:
        return _chat_completion_legacy(messages, stream)

    payload = {
        "model": MODEL,
        "messages": messages,
        "tools": TOOL_SCHEMAS,
        "stream": stream,
        "options": {
            "temperature": TEMPERATURE,
            "num_ctx": CONTEXT_WINDOW,
        },
    }

    resp = requests.post(
        f"{OLLAMA_BASE}/api/chat",
        json=payload,
        stream=stream,
        timeout=300,
    )

    # If 404 on /api/chat, try without tools (some Ollama builds reject
    # the tools field even though /api/chat itself works)
    if resp.status_code == 404:
        print(f"  ⚠ /api/chat returned 404 — retrying without tools parameter...")
        payload.pop("tools", None)
        resp = requests.post(
            f"{OLLAMA_BASE}/api/chat",
            json=payload,
            stream=stream,
            timeout=300,
        )

    # If still 404, switch to legacy /api/generate for the rest of the session
    if resp.status_code == 404:
        print(f"  ⚠ /api/chat not available — switching to /api/generate (legacy mode)")
        USE_LEGACY_API = True
        return _chat_completion_legacy(messages, stream)

    if not resp.ok:
        body = ""
        try:
            body = resp.text[:500]
        except Exception:
            pass
        raise RuntimeError(
            f"Ollama returned HTTP {resp.status_code}: {body}\n"
            f"  Model: {MODEL}\n"
            f"  Tip: update Ollama to 0.20+ (curl -fsSL https://ollama.com/install.sh | sh)"
        )

    if stream:
        return resp
    else:
        return resp.json()


def _chat_completion_legacy(messages: list[dict], stream: bool = False) -> dict:
    """
    Fallback for older Ollama versions that only have /api/generate.
    Converts chat messages to a single prompt string and parses the response
    back into the chat format the agent loop expects.
    """
    # Build a prompt from messages
    prompt_parts = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "system":
            prompt_parts.append(f"System: {content}\n")
        elif role == "user":
            prompt_parts.append(f"User: {content}\n")
        elif role == "assistant":
            prompt_parts.append(f"Assistant: {content}\n")
        elif role == "tool":
            prompt_parts.append(f"Tool result: {content}\n")

    prompt_parts.append("Assistant: ")
    prompt = "\n".join(prompt_parts)

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": TEMPERATURE,
            "num_ctx": CONTEXT_WINDOW,
        },
    }

    resp = requests.post(
        f"{OLLAMA_BASE}/api/generate",
        json=payload,
        timeout=300,
    )
    resp.raise_for_status()
    data = resp.json()

    # Wrap in the same format as /api/chat response
    return {
        "message": {
            "role": "assistant",
            "content": data.get("response", ""),
            # No tool_calls in legacy mode — model responds with text only
        }
    }


# ---------------------------------------------------------------------------
# Agent loop — the core logic
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = dedent("""\
    You are a helpful, capable AI assistant running locally on the user's machine.
    You have access to tools that let you search the web, do math, read files,
    list directories, and run Python code.

    Guidelines:
    - Use tools when you need external information or to perform actions.
    - You can chain multiple tool calls across rounds to accomplish complex tasks.
    - After using tools, synthesize the results into a clear, helpful response.
    - Be concise but thorough. Show your reasoning when it helps.
    - If a tool call fails, explain what went wrong and try an alternative approach.
    - For code tasks, prefer run_python to actually execute and verify your code.
    - Current date: {date}
""").format(date=datetime.date.today().isoformat())


def run_agent(user_message: str, history: list[dict]) -> tuple[str, list[dict]]:
    """
    Run the full agent loop:
      1. Send user message + history to the model
      2. If the model returns tool calls, execute them and feed results back
      3. Repeat until the model returns a text response (or we hit MAX_TOOL_ROUNDS)
      4. Return the final text and the updated message history

    Returns: (assistant_reply, updated_history)
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    tool_log = []  # for the UI to show what tools were called

    for round_num in range(MAX_TOOL_ROUNDS):
        result = chat_completion(messages, stream=False)
        msg = result.get("message", {})
        role = msg.get("role", "assistant")
        content = msg.get("content", "")
        tool_calls = msg.get("tool_calls", [])

        if not tool_calls:
            # Model gave a text response — we're done
            history.append({"role": "user", "content": user_message})
            history.append({"role": "assistant", "content": content})
            return content, history, tool_log

        # Model wants to call tools
        # Add the assistant's message (with tool_calls) to context
        messages.append(msg)

        for tc in tool_calls:
            fn_name = tc.get("function", {}).get("name", "unknown")
            fn_args = tc.get("function", {}).get("arguments", {})

            # Handle case where arguments come as a JSON string
            if isinstance(fn_args, str):
                try:
                    fn_args = json.loads(fn_args)
                except json.JSONDecodeError:
                    fn_args = {}

            tool_log.append({
                "tool": fn_name,
                "args": fn_args,
                "round": round_num + 1,
            })

            # Execute the tool
            if fn_name in TOOL_DISPATCH:
                try:
                    tool_result = TOOL_DISPATCH[fn_name](fn_args)
                except Exception as e:
                    tool_result = f"Tool error: {e}\n{traceback.format_exc()}"
            else:
                tool_result = f"Unknown tool: {fn_name}"

            tool_log[-1]["result_preview"] = tool_result[:500]

            # Feed result back as a tool response
            messages.append({
                "role": "tool",
                "content": tool_result,
            })

    # If we exhausted all rounds, ask the model to wrap up
    messages.append({
        "role": "user",
        "content": "(System: You've used the maximum number of tool rounds. Please provide your final answer now based on what you've gathered.)"
    })
    result = chat_completion(messages, stream=False)
    content = result.get("message", {}).get("content", "I wasn't able to complete the task within the tool limit.")

    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": content})
    return content, history, tool_log


# ---------------------------------------------------------------------------
# Streaming variant for the web UI
# ---------------------------------------------------------------------------

def run_agent_streaming(user_message: str, history: list[dict]):
    """
    Generator that yields Server-Sent Events for the web UI.
    Yields tool-call events and then streams the final text response.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    for round_num in range(MAX_TOOL_ROUNDS):
        # Non-streaming call to check for tool use
        try:
            result = chat_completion(messages, stream=False)
        except Exception as e:
            error_msg = f"Error calling Ollama: {e}"
            print(f"  ✗ {error_msg}")
            yield f"data: {json.dumps({'type': 'text', 'content': error_msg})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return

        msg = result.get("message", {})
        content = msg.get("content", "")
        tool_calls = msg.get("tool_calls", [])

        if not tool_calls:
            # Stream the final text response
            yield f"data: {json.dumps({'type': 'text', 'content': content})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return

        messages.append(msg)

        for tc in tool_calls:
            fn_name = tc.get("function", {}).get("name", "unknown")
            fn_args = tc.get("function", {}).get("arguments", {})
            if isinstance(fn_args, str):
                try:
                    fn_args = json.loads(fn_args)
                except json.JSONDecodeError:
                    fn_args = {}

            # Notify UI that a tool is being called
            yield f"data: {json.dumps({'type': 'tool_start', 'tool': fn_name, 'args': fn_args})}\n\n"

            if fn_name in TOOL_DISPATCH:
                try:
                    tool_result = TOOL_DISPATCH[fn_name](fn_args)
                except Exception as e:
                    tool_result = f"Tool error: {e}"
            else:
                tool_result = f"Unknown tool: {fn_name}"

            yield f"data: {json.dumps({'type': 'tool_result', 'tool': fn_name, 'result': tool_result[:2000]})}\n\n"

            messages.append({"role": "tool", "content": tool_result})

    # Exhausted rounds — get final answer
    messages.append({
        "role": "user",
        "content": "(System: Tool limit reached. Provide your final answer now.)"
    })
    try:
        result = chat_completion(messages, stream=False)
        content = result.get("message", {}).get("content", "")
    except Exception as e:
        content = f"Error: {e}"
    yield f"data: {json.dumps({'type': 'text', 'content': content})}\n\n"
    yield f"data: {json.dumps({'type': 'done'})}\n\n"


# ---------------------------------------------------------------------------
# Flask web server
# ---------------------------------------------------------------------------

app = Flask(__name__)

# In-memory conversation store (per-session via simple dict)
conversations: dict[str, list[dict]] = {}

# ---------------------------------------------------------------------------
# Embedded UI — everything in one file, no static/ folder needed
# ---------------------------------------------------------------------------
INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Local Agent</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #0c0c0e;
    --surface: #141418;
    --surface-2: #1c1c22;
    --border: #2a2a33;
    --text: #e4e4e8;
    --text-dim: #8888a0;
    --accent: #6ee7b7;
    --accent-dim: #2d6a54;
    --tool-bg: #16181f;
    --tool-border: #262a38;
    --error: #f87171;
    --radius: 10px;
    --mono: 'IBM Plex Mono', monospace;
    --sans: 'IBM Plex Sans', sans-serif;
  }
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    font-family: var(--sans);
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  .header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 16px 24px;
    border-bottom: 1px solid var(--border);
    background: var(--surface);
    flex-shrink: 0;
  }
  .header-left {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .header h1 {
    font-family: var(--mono);
    font-size: 15px;
    font-weight: 600;
    letter-spacing: 0.5px;
  }
  .status-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: var(--text-dim);
    transition: background 0.3s;
  }
  .status-dot.connected { background: var(--accent); box-shadow: 0 0 8px var(--accent-dim); }
  .status-dot.error { background: var(--error); }
  .model-tag {
    font-family: var(--mono);
    font-size: 11px;
    padding: 3px 8px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 6px;
    color: var(--text-dim);
  }
  .btn-reset {
    background: none;
    border: 1px solid var(--border);
    color: var(--text-dim);
    font-family: var(--mono);
    font-size: 12px;
    padding: 6px 14px;
    border-radius: 6px;
    cursor: pointer;
    transition: all 0.15s;
  }
  .btn-reset:hover { border-color: var(--text-dim); color: var(--text); }
  .messages {
    flex: 1;
    overflow-y: auto;
    padding: 24px;
    scroll-behavior: smooth;
  }
  .messages::-webkit-scrollbar { width: 6px; }
  .messages::-webkit-scrollbar-track { background: transparent; }
  .messages::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
  .message {
    max-width: 760px;
    margin: 0 auto 20px;
    animation: fadeIn 0.2s ease-out;
  }
  @keyframes fadeIn {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
  }
  .message-label {
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 6px;
    color: var(--text-dim);
  }
  .message-label.user { color: var(--text-dim); }
  .message-label.assistant { color: var(--accent); }
  .message-body {
    font-size: 14.5px;
    line-height: 1.65;
    color: var(--text);
    white-space: pre-wrap;
    word-break: break-word;
  }
  .message-body code {
    font-family: var(--mono);
    font-size: 13px;
    background: var(--surface-2);
    padding: 2px 6px;
    border-radius: 4px;
  }
  .message-body pre {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px 16px;
    margin: 10px 0;
    overflow-x: auto;
    font-family: var(--mono);
    font-size: 13px;
    line-height: 1.5;
  }
  .tool-group {
    max-width: 760px;
    margin: 0 auto 16px;
    animation: fadeIn 0.2s ease-out;
  }
  .tool-call {
    background: var(--tool-bg);
    border: 1px solid var(--tool-border);
    border-radius: var(--radius);
    padding: 12px 16px;
    margin-bottom: 8px;
    font-family: var(--mono);
    font-size: 12px;
  }
  .tool-call-header {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 6px;
  }
  .tool-icon {
    width: 18px; height: 18px;
    display: flex; align-items: center; justify-content: center;
    font-size: 12px;
  }
  .tool-name {
    font-weight: 600;
    color: var(--accent);
    font-size: 12px;
  }
  .tool-args {
    color: var(--text-dim);
    font-size: 11.5px;
    margin-left: 26px;
  }
  .tool-result {
    margin-top: 8px;
    padding-top: 8px;
    border-top: 1px solid var(--tool-border);
    color: var(--text-dim);
    font-size: 11.5px;
    max-height: 180px;
    overflow-y: auto;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .tool-spinner {
    display: inline-block;
    width: 12px; height: 12px;
    border: 2px solid var(--tool-border);
    border-top-color: var(--accent);
    border-radius: 50%;
    animation: spin 0.6s linear infinite;
    margin-left: 8px;
    vertical-align: middle;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
  .thinking {
    max-width: 760px;
    margin: 0 auto 16px;
    display: flex;
    align-items: center;
    gap: 8px;
    color: var(--text-dim);
    font-family: var(--mono);
    font-size: 12px;
    animation: fadeIn 0.2s ease-out;
  }
  .thinking-dots span {
    display: inline-block;
    width: 5px; height: 5px;
    background: var(--accent);
    border-radius: 50%;
    margin: 0 2px;
    animation: bounce 1.2s infinite;
  }
  .thinking-dots span:nth-child(2) { animation-delay: 0.2s; }
  .thinking-dots span:nth-child(3) { animation-delay: 0.4s; }
  @keyframes bounce {
    0%, 80%, 100% { transform: translateY(0); opacity: 0.4; }
    40% { transform: translateY(-6px); opacity: 1; }
  }
  .input-area {
    border-top: 1px solid var(--border);
    background: var(--surface);
    padding: 16px 24px;
    flex-shrink: 0;
  }
  .input-row {
    max-width: 760px;
    margin: 0 auto;
    display: flex;
    gap: 10px;
    align-items: flex-end;
  }
  .input-wrap { flex: 1; position: relative; }
  textarea {
    width: 100%;
    min-height: 44px;
    max-height: 200px;
    padding: 12px 16px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    color: var(--text);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.5;
    resize: none;
    outline: none;
    transition: border-color 0.15s;
  }
  textarea:focus { border-color: var(--accent-dim); }
  textarea::placeholder { color: var(--text-dim); }
  .btn-send {
    width: 44px; height: 44px;
    border-radius: var(--radius);
    border: none;
    background: var(--accent);
    color: var(--bg);
    font-size: 18px;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
    transition: all 0.15s;
    flex-shrink: 0;
  }
  .btn-send:hover { filter: brightness(1.1); transform: scale(1.03); }
  .btn-send:disabled { opacity: 0.3; cursor: not-allowed; transform: none; filter: none; }
  .footer-hint {
    max-width: 760px;
    margin: 8px auto 0;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--text-dim);
    opacity: 0.5;
    text-align: center;
  }
  .empty-state {
    max-width: 760px;
    margin: 0 auto;
    text-align: center;
    padding-top: 15vh;
  }
  .empty-state h2 {
    font-family: var(--mono);
    font-size: 20px;
    font-weight: 600;
    margin-bottom: 12px;
    color: var(--text);
  }
  .empty-state p {
    color: var(--text-dim);
    font-size: 14px;
    line-height: 1.6;
    margin-bottom: 24px;
  }
  .suggestions {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    justify-content: center;
  }
  .suggestion {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 16px;
    font-size: 13px;
    color: var(--text-dim);
    cursor: pointer;
    transition: all 0.15s;
    font-family: var(--sans);
  }
  .suggestion:hover {
    border-color: var(--accent-dim);
    color: var(--text);
    background: var(--surface);
  }
  .banner {
    background: #1a1520;
    border-bottom: 1px solid #362a40;
    padding: 10px 24px;
    text-align: center;
    font-family: var(--mono);
    font-size: 12px;
    color: var(--error);
    display: none;
    flex-shrink: 0;
  }
  .banner.show { display: block; }
  .banner a { color: var(--accent); text-decoration: underline; }
</style>
</head>
<body>
<div class="header">
  <div class="header-left">
    <div class="status-dot" id="statusDot"></div>
    <h1>LOCAL AGENT</h1>
    <span class="model-tag" id="modelTag">loading...</span>
  </div>
  <button class="btn-reset" onclick="resetChat()">&#8634; New chat</button>
</div>
<div class="banner" id="banner">
  &#10007; Cannot connect to Ollama. Run <code>ollama serve</code> and <code>ollama pull gemma4:12b</code>
</div>
<div class="messages" id="messages">
  <div class="empty-state" id="emptyState">
    <h2>&#11045; Local Agent</h2>
    <p>Running on your machine. Your data stays here.<br>
       Tools: web search &middot; calculator &middot; file reader &middot; Python executor</p>
    <div class="suggestions">
      <div class="suggestion" onclick="useSuggestion(this)">Search for the latest news about RotorQuant</div>
      <div class="suggestion" onclick="useSuggestion(this)">List the files in my home directory</div>
      <div class="suggestion" onclick="useSuggestion(this)">Write Python to compute the first 20 primes</div>
      <div class="suggestion" onclick="useSuggestion(this)">What's 2^128 in scientific notation?</div>
    </div>
  </div>
</div>
<div class="input-area">
  <div class="input-row">
    <div class="input-wrap">
      <textarea id="input" rows="1" placeholder="Ask anything..." autofocus
        onkeydown="handleKey(event)" oninput="autoResize(this)"></textarea>
    </div>
    <button class="btn-send" id="sendBtn" onclick="sendMessage()">&#8593;</button>
  </div>
  <div class="footer-hint">Enter to send &middot; Shift+Enter for newline</div>
</div>
<script>
const TOOL_ICONS = {
  web_search: '\u{1F50D}', calculator: '\u{1F9EE}',
  read_file: '\u{1F4C4}', list_files: '\u{1F4C1}', run_python: '\u{1F40D}',
};
const sessionId = crypto.randomUUID();
let isStreaming = false;

async function checkStatus() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    const dot = document.getElementById('statusDot');
    const tag = document.getElementById('modelTag');
    const banner = document.getElementById('banner');
    if (d.ollama && d.model_ready) {
      dot.className = 'status-dot connected';
      tag.textContent = d.model;
      banner.classList.remove('show');
    } else if (d.ollama) {
      dot.className = 'status-dot error';
      tag.textContent = d.model + ' (not pulled)';
      banner.innerHTML = '\u26A0 Model <code>' + d.model + '</code> not found. Run <code>ollama pull ' + d.model + '</code>';
      banner.classList.add('show');
    } else {
      dot.className = 'status-dot error';
      tag.textContent = 'disconnected';
      banner.classList.add('show');
    }
  } catch {
    document.getElementById('statusDot').className = 'status-dot error';
    document.getElementById('modelTag').textContent = 'server offline';
  }
}
checkStatus();
setInterval(checkStatus, 15000);

function handleKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
}
function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 200) + 'px';
}
function useSuggestion(el) {
  document.getElementById('input').value = el.textContent;
  sendMessage();
}
function scrollBottom() {
  const m = document.getElementById('messages');
  m.scrollTop = m.scrollHeight;
}
function escapeHtml(s) {
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
function formatMarkdown(text) {
  let html = escapeHtml(text);
  html = html.replace(/```(\w*)\n([\s\S]*?)```/g, (_, lang, code) =>
    '<pre><code>' + code.trim() + '</code></pre>');
  html = html.replace(/`([^`]+)`/g, '<code>$1</code>');
  html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  return html;
}
function addUserMessage(text) {
  const es = document.getElementById('emptyState');
  if (es) es.remove();
  const el = document.createElement('div');
  el.className = 'message';
  el.innerHTML = '<div class="message-label user">You</div><div class="message-body">' + escapeHtml(text) + '</div>';
  document.getElementById('messages').appendChild(el);
  scrollBottom();
}
function addThinking() {
  const el = document.createElement('div');
  el.className = 'thinking';
  el.id = 'thinkingIndicator';
  el.innerHTML = '<div class="thinking-dots"><span></span><span></span><span></span></div> thinking';
  document.getElementById('messages').appendChild(el);
  scrollBottom();
  return el;
}
function removeThinking() {
  const el = document.getElementById('thinkingIndicator');
  if (el) el.remove();
}
function addToolCall(tool, args) {
  removeThinking();
  const el = document.createElement('div');
  el.className = 'tool-group';
  const argStr = Object.entries(args).map(function(kv) {
    return kv[0] + ': ' + (typeof kv[1] === 'string' ? kv[1] : JSON.stringify(kv[1]));
  }).join(', ');
  const id = 'tc_' + Date.now();
  el.innerHTML =
    '<div class="tool-call" id="' + id + '">' +
      '<div class="tool-call-header">' +
        '<span class="tool-icon">' + (TOOL_ICONS[tool] || '\u2699\uFE0F') + '</span>' +
        '<span class="tool-name">' + tool + '</span>' +
        '<span class="tool-spinner"></span>' +
      '</div>' +
      '<div class="tool-args">' + escapeHtml(argStr) + '</div>' +
    '</div>';
  document.getElementById('messages').appendChild(el);
  scrollBottom();
  return el.querySelector('.tool-call');
}
function finishToolCall(toolEl, result) {
  const spinner = toolEl.querySelector('.tool-spinner');
  if (spinner) spinner.remove();
  const rd = document.createElement('div');
  rd.className = 'tool-result';
  rd.textContent = result.length > 1000 ? result.slice(0, 1000) + '...' : result;
  toolEl.appendChild(rd);
  scrollBottom();
}
function addAssistantMessage(text) {
  removeThinking();
  const el = document.createElement('div');
  el.className = 'message';
  el.innerHTML = '<div class="message-label assistant">Agent</div><div class="message-body">' + formatMarkdown(text) + '</div>';
  document.getElementById('messages').appendChild(el);
  scrollBottom();
}
async function sendMessage() {
  const input = document.getElementById('input');
  const text = input.value.trim();
  if (!text || isStreaming) return;
  input.value = '';
  input.style.height = 'auto';
  isStreaming = true;
  document.getElementById('sendBtn').disabled = true;
  addUserMessage(text);
  addThinking();
  let currentToolEl = null;
  try {
    const response = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text, session_id: sessionId }),
    });
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        try {
          const data = JSON.parse(line.slice(6));
          if (data.type === 'tool_start') {
            currentToolEl = addToolCall(data.tool, data.args);
          } else if (data.type === 'tool_result') {
            if (currentToolEl) { finishToolCall(currentToolEl, data.result); currentToolEl = null; }
            addThinking();
          } else if (data.type === 'text') {
            addAssistantMessage(data.content);
          } else if (data.type === 'done') {
            removeThinking();
          }
        } catch {}
      }
    }
  } catch (err) {
    removeThinking();
    addAssistantMessage('Connection error: ' + err.message + '. Make sure the agent server is running.');
  }
  isStreaming = false;
  document.getElementById('sendBtn').disabled = false;
  document.getElementById('input').focus();
}
async function resetChat() {
  await fetch('/api/reset', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sessionId }),
  });
  document.getElementById('messages').innerHTML =
    '<div class="empty-state" id="emptyState">' +
      '<h2>&#11045; Local Agent</h2>' +
      '<p>Running on your machine. Your data stays here.<br>' +
      'Tools: web search &middot; calculator &middot; file reader &middot; Python executor</p>' +
      '<div class="suggestions">' +
        '<div class="suggestion" onclick="useSuggestion(this)">Search for the latest news about RotorQuant</div>' +
        '<div class="suggestion" onclick="useSuggestion(this)">List the files in my home directory</div>' +
        '<div class="suggestion" onclick="useSuggestion(this)">Write Python to compute the first 20 primes</div>' +
        '<div class="suggestion" onclick="useSuggestion(this)">What\'s 2^128 in scientific notation?</div>' +
      '</div>' +
    '</div>';
}
</script>
</body>
</html>"""


@app.route("/")
def index():
    return Response(INDEX_HTML, mimetype="text/html")


@app.route("/api/chat", methods=["POST"])
def api_chat():
    """SSE endpoint for the agent."""
    data = request.json
    user_msg = data.get("message", "").strip()
    session_id = data.get("session_id", "default")

    if not user_msg:
        return jsonify({"error": "Empty message"}), 400

    history = conversations.get(session_id, [])

    def generate():
        nonlocal history
        new_history = list(history)
        new_history_user = {"role": "user", "content": user_msg}

        full_response = ""
        for event in run_agent_streaming(user_msg, list(history)):
            yield event
            # Capture the final text for history
            try:
                line = event.strip().removeprefix("data: ")
                obj = json.loads(line)
                if obj.get("type") == "text":
                    full_response = obj.get("content", "")
            except:
                pass

        # Update history
        history.append({"role": "user", "content": user_msg})
        history.append({"role": "assistant", "content": full_response})
        conversations[session_id] = history[-40:]  # keep last 20 turns

    return Response(generate(), mimetype="text/event-stream")


@app.route("/api/reset", methods=["POST"])
def api_reset():
    data = request.json or {}
    session_id = data.get("session_id", "default")
    conversations[session_id] = []
    return jsonify({"ok": True})


@app.route("/api/status")
def api_status():
    """Health check — verify Ollama connectivity."""
    try:
        r = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=3)
        models = [m["name"] for m in r.json().get("models", [])]
        model_ready = any(MODEL in m or m.startswith(MODEL.split(":")[0]) for m in models)
        return jsonify({
            "ollama": True,
            "model": MODEL,
            "model_ready": model_ready,
            "available_models": models,
        })
    except:
        return jsonify({"ollama": False, "model": MODEL, "model_ready": False})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("  Local Gemma 4 Agent")
    print("=" * 60)
    print(f"  Model:    {MODEL}")
    print(f"  Ollama:   {OLLAMA_BASE}")
    print(f"  Context:  {CONTEXT_WINDOW} tokens")
    print(f"  Tools:    {', '.join(TOOL_DISPATCH.keys())}")
    print()

    if check_ollama():
        print(f"  ✓ Ollama connected, model available")
    else:
        print(f"  ⚠ Starting anyway — fix Ollama before chatting")

    print(f"\n  → Open http://localhost:{PORT}\n")
    print("=" * 60)

    app.run(host="0.0.0.0", port=PORT, debug=False)
