import os
import json
import asyncio
from typing import Dict, Any, List, Optional
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Global registry of active MCP sessions and their tools
_mcp_sessions: Dict[str, ClientSession] = {}
_mcp_transports: Dict[str, Any] = {}
_compiled_mcp_tools: List[Dict[str, Any]] = []
_tool_to_server_map: Dict[str, str] = {}

async def initialize_mcp_servers(config_path: str = "mcp_servers.json"):
    """Reads configuration and spins up all MCP server connections."""
    if not os.path.exists(config_path):
        # Create a default empty config if it doesn't exist
        with open(config_path, "w") as f:
            json.dump({"mcpServers": {}}, f, indent=2)
        return

    with open(config_path, "r") as f:
        config = json.load(f)

    servers = config.get("mcpServers", {})
    if not servers:
        return

    print("Initializing MCP servers...")
    
    for server_name, server_config in servers.items():
        command = server_config.get("command")
        args = server_config.get("args", [])
        env = server_config.get("env", None)
        
        # Merge system env if provided
        merged_env = None
        if env:
            merged_env = os.environ.copy()
            merged_env.update((k, str(v)) for k, v in env.items())

        server_params = StdioServerParameters(
            command=command,
            args=args,
            env=merged_env
        )

        try:
            # We must hold references to the async context managers to keep them alive
            # Warning: Production use requires better lifecycle control (AsyncExitStack)
            # but for this script we initialize and store them globally.
            from contextlib import AsyncExitStack
            stack = AsyncExitStack()
            read, write = await stack.enter_async_context(stdio_client(server_params))
            session = await stack.enter_async_context(ClientSession(read, write))
            
            await session.initialize()
            
            _mcp_sessions[server_name] = session
            _mcp_transports[server_name] = stack
            
            # Fetch tools from this MCP server
            tools_response = await session.list_tools()
            for t in tools_response.tools:
                # Convert MCP Tool schema to Hugging Face function schema
                hf_tool = {
                    "type": "function",
                    "function": {
                        "name": f"{server_name}__{t.name}",  # namespace to prevent collisions
                        "description": t.description or "No description provided.",
                        "parameters": t.inputSchema
                    }
                }
                _compiled_mcp_tools.append(hf_tool)
                _tool_to_server_map[f"{server_name}__{t.name}"] = server_name
                
            print(f" ✓ Connected to MCP Server: {server_name} (Loaded {len(tools_response.tools)} tools)")
            
        except Exception as e:
            print(f" ✗ Failed to connect to MCP Server '{server_name}': {e}")

def get_mcp_tools() -> List[Dict[str, Any]]:
    """Return the merged list of tools formatted for Hugging Face."""
    return _compiled_mcp_tools

async def call_mcp_tool(namespaced_tool: str, arguments: dict) -> str:
    """Execute a tool on the corresponding MCP server."""
    server_name = _tool_to_server_map.get(namespaced_tool)
    if not server_name:
        return f"Error: MCP Server not found for tool {namespaced_tool}"
        
    session = _mcp_sessions.get(server_name)
    if not session:
        return f"Error: Active session not found for server {server_name}"
        
    # Strip the namespace prefix to get the original tool name
    original_tool_name = namespaced_tool[len(server_name)+2:]
    
    try:
        print(f"\n[MCP] Executing {original_tool_name} on {server_name}...")
        result = await session.call_tool(original_tool_name, arguments=arguments)
        
        # Combine the text contents returned by the MCP tool
        output = ""
        for content in result.content:
            if content.type == "text":
                output += content.text + "\n"
        
        return output if output.strip() else "MCP Tool executed successfully without output."
    except Exception as e:
        return f"Error executing MCP tool '{original_tool_name}': {e}"

async def cleanup_mcp():
    for name, stack in _mcp_transports.items():
        await stack.aclose()
