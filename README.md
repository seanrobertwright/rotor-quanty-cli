# Gemma 4 Agent CLI & RotorQuant Integration

A high-performance, fully local AI developer assistant running **Gemma 4** entirely from the command line. This architecture intercepts the Hugging Face transformer backend to bind state-of-the-art KV cache compression (**RotorQuant/TurboQuant**) and 4-bit weight compression (**BitsAndBytes**) directly to your Nvidia RTX GPU natively. 

Built with advanced Model Context Protocol (MCP) tool integration, AST structural scanning, DuckDuckGo internet fetching, and fully autonomous tool-chaining.

## Features
- **RotorQuant Acceleration (KV Compression):** Bypasses logarithm matrix scrambling via Clifford rotor block-diagonal rotation natively via Triton kernels. Results in a massive memory reduction and massively boosted tokens/second inference.
- **Dynamic MCP Client:** Supports standard `mcp_servers.json` drop-in configurations via `stdio` so the agent can discover and utilize infinite external tooling.
- **Custom Tool Suite:** Features semantic regex-free code sweeping via `ast-grep-py`, live web retrieval (`ddgs`), and system execution functions natively embedded.
- **Robust Syntax Parsers:** Built with a regex dual-parser engine that reliably intercepts `<tool_call>` outputs from local LLMs.
- **Aggressive Warning Suppression:** All underlying PyTorch and BitsAndBytes warning spam (`FutureWarning: _check_is_size`) is programmatically silenced into OS bitbuckets.

---

## 🚀 Installation & Setup

**IMPORTANT ARCHITECTURE NOTE:** To bypass bare-metal Windows MSVC/CUDA toolchain build errors and missing `triton` packages, this repository delegates all heavy matrix inference strictly to **WSL2 (Ubuntu 24.04)**. You run the code inside WSL, but your codebase persists safely in Windows natively.

### 1. Initialize the WSL2 Linux Environment
Open an Ubuntu/WSL bash terminal inside your core directory:

```bash
# Ensure Python VENV utilities are installed
sudo apt-get update && sudo apt-get install -y python3-venv

# Spin up a dedicated Linux virtual environment alongside your Windows code
python3 -m venv .venv_wsl
source .venv_wsl/bin/activate
```

### 2. Base PyTorch & Package Setup
Because the Nvidia RTX 5000 series (`sm_120`) architecture specifically requires CUDA 12.8 minimum, grab the precise compatible torch instance:
```bash
# Install PyTorch (cu128)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Install Tooling dependencies
pip install transformers accelerate bitsandbytes rich python-dotenv ddgs requests beautifulsoup4 ast-grep-py mcp
```

### 3. Install RotorQuant 
The standard PyPI `turboquant` module is overridden dynamically by cloning the academic fork `scrya-com/rotorquant`.
```bash
# Triton handles the CUDA kernel JIT compiling natively in WSL.
pip install triton

# Clone the custom block-diagonal kv branch
git clone https://github.com/scrya-com/rotorquant rotorquant_wsl

# Bind it directly into your virtual environment
pip install -e ./rotorquant_wsl
```

### 4. Application Configuration
Create a `.env` file containing your Hugging Face access token:
```env
HF_TOKEN=hf_your_token_here
```
*(The system automatically detects `.env` configurations to authorize Gemma-4 model access.)*

---

## 💻 Running the Agent

You must always execute the CLI from inside your activated Linux environment (`wsl`):

```bash
source .venv_wsl/bin/activate

# Execute with BOTH 4-bit weight reduction AND block-diagonal KV-cache compression active:
python quant_cli.py --use-4bit --use-tq
```

*When starting it up, look closely at the green loading text! If you installed everything successfully, the prompt will say:*
**`RotorQuant Backends detected! Planar/Iso block-diagonal Triton rotations active`**

---

## 📊 Testing & Benchmarks
To prove that your KV cache compressions are actively reducing memory while maintaining quality, use the native Benchmarking tool! It intercepts generation times, measures raw tokens/sec, and dumps VRAM utilization directly inside `rich` tables.

```bash
# Spin up the benchmark test
python quant_cli.py --benchmark --use-4bit --use-tq
```
