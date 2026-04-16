import os
import time
import argparse
import warnings
import logging
from dotenv import load_dotenv

# Suppress annoying logging warnings and load environment variables first
import warnings
warnings.simplefilter('ignore', FutureWarning)
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["PYTHONWARNINGS"] = "ignore::FutureWarning"
logging.disable(logging.WARNING)
load_dotenv()

import torch
import json
import asyncio
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

# Native Tools
from tools import AGENTS_TOOLS, TOOL_DISPATCH

# External MCP Client
from mcp_client import initialize_mcp_servers, get_mcp_tools, call_mcp_tool, cleanup_mcp

try:
    import turboquant
    HAS_TURBOQUANT = True
except ImportError:
    HAS_TURBOQUANT = False

DEFAULT_MODEL = "google/gemma-4-e4b-it"

console = Console()

def get_memory_stats():
    if torch.cuda.is_available():
        allocated = torch.cuda.max_memory_allocated() / (1024**3)
        return f"{allocated:.2f} GB"
    return "N/A (No CUDA)"

def benchmark(model_id: str):
    console.print(Panel(f"Starting Benchmark Suite for {model_id}\nTargeting KV Cache Compression differences", title="Benchmark"))
    
    benchmark_prompt = "Explain in detail the history of artificial intelligence and its impact on modern society. Write at least 4 paragraphs."
    results = []
    
    configs = [
        {"name": "FP16 (Baseline)", "load_in_4bit": False, "use_tq": False},
        {"name": "Weights 4-bit Only", "load_in_4bit": True, "use_tq": False},
    ]
    if HAS_TURBOQUANT:
        configs.append({"name": "KV Cache 4-bit Only (TurboQuant)", "load_in_4bit": False, "use_tq": True})
        configs.append({"name": "Weights 4-bit + KV Cache 4-bit (TurboQuant)", "load_in_4bit": True, "use_tq": True})
    else:
        console.print("[yellow]turboquant module not installed, skipping KV Quant tests.[/yellow]")
        
    for cfg in configs:
        console.print(f"\n[cyan]Running config: {cfg['name']}[/cyan]")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
        start_load = time.time()
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        
        quant_kwargs = {}
        if cfg["load_in_4bit"]:
            from transformers import BitsAndBytesConfig
            quant_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16
            )
            
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto",
            **quant_kwargs
        )
        
        if cfg["use_tq"] and HAS_TURBOQUANT:
            try:
                if hasattr(turboquant, 'patch'):
                    turboquant.patch(model, bits=4)
                elif hasattr(turboquant, 'TurboQuantModel'):
                    model = turboquant.TurboQuantModel.from_model(model, bits=4)
                    
                if hasattr(turboquant, 'IsoQuantMSE') or hasattr(turboquant, 'PlanarQuantMSE'):
                    console.print("[green]RotorQuant Backend Active![/green]")

            except Exception as e:
                console.print(f"[red]Failed to apply TurboQuant: {e}[/red]")
        
        load_time = time.time() - start_load
        inputs = tokenizer(benchmark_prompt, return_tensors="pt").to(model.device)
        
        start_gen = time.time()
        outputs = model.generate(
            **inputs, 
            max_new_tokens=256,
            do_sample=False
        )
        gen_time = time.time() - start_gen
        
        new_tokens = outputs[0].shape[0] - inputs.input_ids.shape[1]
        tok_sec = new_tokens / gen_time
        peak_mem = get_memory_stats()
        
        results.append({
            "Config": cfg["name"],
            "Peak VRAM": peak_mem,
            "Speed": f"{tok_sec:.2f} t/s",
            "Load Time": f"{load_time:.2f}s"
        })
        
        del model
        del tokenizer
        torch.cuda.empty_cache()
        
    from rich.table import Table
    table = Table(title="Quantization Benchmark Results")
    table.add_column("Configuration", justify="left", style="cyan")
    table.add_column("Peak VRAM Usage", justify="right", style="magenta")
    table.add_column("Generation Speed", justify="right", style="green")
    table.add_column("Model Load Time", justify="right")
    
    for r in results:
        table.add_row(r["Config"], r["Peak VRAM"], r["Speed"], r["Load Time"])
        
    console.print(table)
    return

async def async_chat_loop(model_id: str, use_4bit: bool, use_tq: bool):
    # Setup MCP
    await initialize_mcp_servers()
    all_tools = AGENTS_TOOLS + get_mcp_tools()

    console.print(f"[green]Loading Model {model_id}...[/green]")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    
    quant_kwargs = {}
    if use_4bit:
        from transformers import BitsAndBytesConfig
        quant_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        **quant_kwargs
    )
    
    if use_tq and HAS_TURBOQUANT:
        try:
            if hasattr(turboquant, 'patch'):
                turboquant.patch(model, bits=4)
            elif hasattr(turboquant, 'TurboQuantModel'):
                model = turboquant.TurboQuantModel.from_model(model, bits=4)
                
            if hasattr(turboquant, 'IsoQuantMSE') or hasattr(turboquant, 'PlanarQuantMSE'):
                console.print("[green]RotorQuant Backends detected! Planar/Iso block-diagonal Triton rotations active.[/green]")
            else:
                console.print("[green]TurboQuant active! KV cache is compressed.[/green]")

        except Exception as e:
            console.print(f"[yellow]TurboQuant init issue: {e}[/yellow]")
    
    system_prompt = "You are a helpful, secure CLI local AI assistant with tool-calling capabilities. You have native tools, and arbitrary external tools provided via MCP (Model Context Protocol). Use tools where appropriate to fulfill user requests."
    messages = [{"role": "system", "content": system_prompt}]
    
    console.print(Panel("Gemma 4 AI Agent CLI Started. Type 'exit' to quit.", style="bold cyan"))
    
    try:
        while True:
            # `input` is blocking, which blocks the async event loop. Safe enough here since it's CLI.
            user_input = await asyncio.to_thread(input, "\n👤 User > ")
            if user_input.strip().lower() in ['exit', 'quit']:
                break
            if not user_input.strip():
                continue
                
            messages.append({"role": "user", "content": user_input})
            
            try:
                prompt = tokenizer.apply_chat_template(
                    messages, 
                    tools=all_tools,
                    tokenize=False, 
                    add_generation_prompt=True
                )
            except Exception as e:
                prompt = f"System: {messages[0]['content']}\n"
                prompt += "You MUST use the following tools to fulfill the user's request. To invoke a tool, output exactly:\n"
                prompt += "<tool_call> {\"name\": \"tool_name\", \"arguments\": {\"arg\": \"val\"}} </tool_call>\n"
                prompt += "Available Tools:\n" + json.dumps(all_tools, indent=2) + "\n\n"
                for msg in messages[1:]:
                    prompt += f"{msg['role'].capitalize()}: {msg['content']}\n"
                prompt += "Assistant: "
            
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            console.print("[dim]Thinking... VRAM: " + get_memory_stats() + "[/dim]")
            
            outputs = model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=True,
                temperature=0.3,
                pad_token_id=tokenizer.eos_token_id
            )
            
            response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            
            import re
            tool_call_match = re.search(r'<tool_call>\s*(.*?)\s*</tool_call>', response, re.IGNORECASE | re.DOTALL)
            alt_tool_match = re.search(r'call:([a-zA-Z0-9_]+)\{(.*?)\}', response, re.DOTALL)
            
            func_name = None
            func_args = {}
            
            if tool_call_match:
                tool_json_str = tool_call_match.group(1).strip()
                try:
                    tool_call = json.loads(tool_json_str)
                    func_name = tool_call.get("name")
                    func_args = tool_call.get("arguments", {})
                except json.JSONDecodeError:
                    console.print(f"[red]Failed to parse tool call JSON: {tool_json_str}[/red]")
            elif alt_tool_match:
                func_name = alt_tool_match.group(1).strip()
                args_str = alt_tool_match.group(2).strip()
                try:
                    # Primitive parsing "arg1: val1, arg2: val2"
                    for kv in args_str.split(','):
                        if ':' in kv:
                            k, v = kv.split(':', 1)
                            func_args[k.strip()] = v.strip()
                except Exception:
                    pass

            if func_name:
                try:
                    console.print(f"[yellow]🛠️  Calling Tool: {func_name}({func_args})[/yellow]")
                    
                    # Tool Routing
                    if func_name in TOOL_DISPATCH:
                        tool_result = TOOL_DISPATCH[func_name](func_args)
                    else:
                        # Fallback to MCP dynamic tools
                        tool_result = await call_mcp_tool(func_name, func_args)
                        
                    console.print(f"[dim]Tool output: {str(tool_result)[:500]}...[/dim]")
                    
                    messages.append({"role": "assistant", "content": response})
                    messages.append({"role": "user", "content": f"System/Tool output from '{func_name}':\n\n{tool_result}\n\nPlease consume this output and provide your final response to the user."})
                    
                    second_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    inputs = tokenizer(second_prompt, return_tensors="pt").to(model.device)
                    outputs = model.generate(**inputs, max_new_tokens=512)
                    final_response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
                    
                    messages.append({"role": "assistant", "content": final_response})
                    console.print("\n🤖 Assistant: ")
                    console.print(Markdown(final_response))
                    
                except json.JSONDecodeError:
                    console.print(f"[red]Failed to parse tool call JSON: {tool_json_str}[/red]")
            else:
                messages.append({"role": "assistant", "content": response})
                console.print("\n🤖 Assistant: ")
                console.print(Markdown(response))
                
    except KeyboardInterrupt:
        pass
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
    finally:
        await cleanup_mcp()

def main():
    parser = argparse.ArgumentParser(description="Gemma 4 AI Agent with KV Cache Compression & MCP")
    parser.add_argument("--benchmark", action="store_true", help="Run the benchmarking suite")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="HuggingFace model ID")
    parser.add_argument("--use-4bit", action="store_true", help="Use 4-bit weights (bitsandbytes)")
    parser.add_argument("--use-tq", action="store_true", help="Use TurboQuant for KV Cache compression")
    
    args = parser.parse_args()
    
    if args.benchmark:
        benchmark(args.model)
    else:
        asyncio.run(async_chat_loop(args.model, args.use_4bit, args.use_tq))

if __name__ == "__main__":
    main()
