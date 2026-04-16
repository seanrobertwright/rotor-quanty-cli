import os
import sqlite3
import subprocess
import traceback
from typing import Dict, Any, List
from pathlib import Path

try:
    from ddgs import DDGS
except ImportError:
    pass

try:
    import requests
    from bs4 import BeautifulSoup
except ImportError:
    pass

try:
    from ast_grep_py import SgRoot
except ImportError:
    pass

try:
    from diffusers import StableDiffusionPipeline
    import torch
except ImportError:
    pass

# dedicated SQLite DB for the agent to query if needed
DB_PATH = "agent_database.db"

def init_db():
    if not os.path.exists(DB_PATH):
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('''CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, role TEXT)''')
        c.execute('''INSERT INTO users (name, role) VALUES ('Admin', 'admin'), ('Guest', 'viewer')''')
        c.execute('''CREATE TABLE metrics (id INTEGER PRIMARY KEY, timestamp TEXT, cpu_usage REAL)''')
        conn.commit()
        conn.close()

def execute_sql(query: str) -> str:
    """Execute a read-only SQL query on the agent_database.db"""
    init_db()
    try:
        query = query.strip()
        if not query.upper().startswith("SELECT") and not query.upper().startswith("PRAGMA"):
            return "Error: Only SELECT queries are permitted in this tool."

        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute(query)
        rows = c.fetchall()
        columns = [d[0] for d in c.description] if c.description else []
        conn.close()
        
        if not rows: return "Query executed successfully. Top results: None"
        result_str = " | ".join(columns) + "\n" + "-" * 40 + "\n"
        for row in rows[:50]:
            result_str += " | ".join(str(item) for item in row) + "\n"
        return result_str
    except Exception as e:
        return f"Database Error: {e}"

def generate_image(prompt: str, filename: str = "generated_image.png") -> str:
    """Generate an image using a local Stable Diffusion pipeline."""
    try:
        if 'StableDiffusionPipeline' not in globals():
            return "Error: diffusers library not available."
        print(f"Loading image generator for prompt: '{prompt}'...")
        pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16)
        pipe = pipe.to("cuda")
        pipe.enable_attention_slicing()
        
        image = pipe(prompt, num_inference_steps=20).images[0]
        image.save(filename)
        del pipe
        torch.cuda.empty_cache()
        return f"Image generated and saved to {os.path.abspath(filename)}"
    except Exception as e:
        return f"Image generation failed: {e}"

def read_file(path: str, max_lines: int = 500) -> str:
    try:
        p = Path(path).expanduser().resolve()
        if not p.exists(): return f"File not found: {path}"
        if not p.is_file(): return f"Not a file: {path}"
        lines = p.read_text(errors="replace").splitlines()
        content = "\n".join(lines[:max_lines])
        if len(lines) > max_lines: content += f"\n...({len(lines) - max_lines} more lines)"
        return content
    except Exception as e:
        return f"Error reading file: {e}"

def write_file(path: str, content: str) -> str:
    try:
        p = Path(path).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"Successfully wrote to {p}"
    except Exception as e:
        return f"Error writing file: {e}"

def execute_terminal(command: str) -> str:
    """Execute a terminal command (shell). Supports Bash, cmd, or Powershell depending on OS."""
    try:
        print(f"\n[Tool Execution] Terminal: {command}")
        result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=60)
        output = result.stdout
        if result.stderr: output += f"\n[STDERR]\n{result.stderr}"
        return output[:8000] if output else "Command executed with no output."
    except Exception as e:
        return f"Execution failed: {e}\n{traceback.format_exc()}"

def web_search_ddg(query: str, max_results: int = 5) -> str:
    """Search the web using DuckDuckGo."""
    try:
        if 'DDGS' not in globals():
            return "Error: ddgs library not installed."
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        
        if not results: return "No results found."
        
        output = ""
        for r in results:
            output += f"Title: {r.get('title')}\nURL: {r.get('href')}\nSnippet: {r.get('body')}\n---\n"
        return output
    except Exception as e:
        return f"Web search failed: {e}"

def fetch_url(url: str) -> str:
    """Fetch raw text content from a URL."""
    try:
        if 'requests' not in globals(): return "Error: requests library missing."
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, "html.parser")
        return soup.get_text(separator="\n", strip=True)[:10000]
    except Exception as e:
        return f"Fetch URL failed: {e}"

def ast_grep_search(pattern: str, language: str, code_content: str) -> str:
    """Search source code semantics using ast-grep-py"""
    try:
        if 'SgRoot' not in globals():
            return "Error: ast-grep-py not installed."
        
        root = SgRoot(code_content, language)
        nodes = root.root().find_all(pattern=pattern)
        
        if not nodes:
            return "No abstract syntax tree match found."
            
        output = f"Found {len(nodes)} matches:\n"
        for idx, n in enumerate(nodes[:10]):
            output += f"Match {idx+1}:\n{n.text()[:200]}\n"
        return output
    except Exception as e:
        return f"AST Grep failed: {e}"

AGENTS_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "generate_image",
            "description": "Generate an image from a text prompt and save it to a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "filename": {"type": "string"}
                },
                "required": ["prompt"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "execute_sql",
            "description": "Execute a SELECT query on agent_database.db",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "execute_terminal",
            "description": "Run a system shell/terminal/bash command. Works for OS native tasks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"}
                },
                "required": ["command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read local file content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"}
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text content to a local file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"}
                },
                "required": ["path", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search_ddg",
            "description": "Search the internet via DuckDuckGo and return snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch text content from a web page/URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"}
                },
                "required": ["url"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "ast_grep_search",
            "description": "Scan source code content using ast-grep semantic AST pattern matching.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "AST pattern (e.g., 'print($A)')"},
                    "language": {"type": "string", "description": "Language identifier (e.g., 'python', 'javascript')"},
                    "code_content": {"type": "string", "description": "Raw source code to scan against"}
                },
                "required": ["pattern", "language", "code_content"]
            }
        }
    }
]

TOOL_DISPATCH = {
    "generate_image": lambda args: generate_image(args["prompt"], args.get("filename", "generated.png")),
    "execute_sql": lambda args: execute_sql(args["query"]),
    "execute_terminal": lambda args: execute_terminal(args["command"]),
    "read_file": lambda args: read_file(args["path"]),
    "write_file": lambda args: write_file(args["path"], args["content"]),
    "web_search_ddg": lambda args: web_search_ddg(args["query"]),
    "fetch_url": lambda args: fetch_url(args["url"]),
    "ast_grep_search": lambda args: ast_grep_search(args["pattern"], args["language"], args["code_content"])
}
