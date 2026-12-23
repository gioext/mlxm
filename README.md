# mlxm

[日本語](README.ja.md)

A lightweight Go CLI wrapper for `mlx-lm` to manage cached Hugging Face models, control `mlx_lm server`, and query the running server over HTTP.

Models can be specified either by their **1-based index** shown in `mlxm list` or by their **Hugging Face repository ID** (`org/repo`).

## Requirements

- **OS**: macOS (Apple Silicon, per `mlx-lm` requirements)
- **Go**: `1.27` or later
- **uv**: Used by `mlxm install` and `mlxm upgrade` to manage `mlx-lm`
- **mlx-lm**: Can be installed via `mlxm install` (`uv tool install mlx-lm`)

## Build & Install

```bash
# Install into your PATH
go install .

# Or build a binary in the current directory
go build -o mlxm .
```

## Commands

### Model Management

| Command | Description |
| :--- | :--- |
| `mlxm list` (`ls`) | List cached Hugging Face models with index, size, and modified time |
| `mlxm info <index\|model>` | Show model cache path, snapshots, and quantization details |
| `mlxm pull <model> [options...]` | Download a model from Hugging Face into cache (`hf download` passthrough) |
| `mlxm delete <index\|model> [-y\|--yes]` (`rm`) | Delete a cached model and any unreferenced shared blobs (`-y` / `--yes` skips confirmation) |

### Server & Query

Both `serve` and `ask` default to `--max-tokens 4096` unless explicitly overridden.

| Command | Description |
| :--- | :--- |
| `mlxm serve <index\|model> [-d\|--daemon] [options...]` | Start `mlx_lm server` (`-d` runs in the background as a daemon) |
| `mlxm status` | Show running server status (model, PID, URL, mode, start time, log path) |
| `mlxm stop` | Stop the running server |
| `mlxm ask [prompt] [options...]` | Send a streaming request to `/v1/chat/completions` (also reads from stdin when piped) |

**Thinking output & options for `mlxm ask`**
- While receiving thinking/reasoning tokens, `mlxm ask` shows `Thinking...` on TTY output and replaces it with the final answer once answer tokens begin (non-TTY / piped output prints only the answer text).
- `--show-thinking`: Print thinking/reasoning output as-is
- `--max-tokens`, `-m <int>`: Maximum tokens to generate (default: `4096`)
- `--temp <float>`: Sampling temperature
- `--system <text>`: System prompt
- `--url <url>`: Override target server base URL (defaults to the running `mlxm serve` instance)
- `--model <model>`: Override model ID sent in the request

### Environment

| Command | Description |
| :--- | :--- |
| `mlxm install` | Install `mlx-lm` via `uv tool install mlx-lm` |
| `mlxm upgrade` | Upgrade `mlx-lm` via `uv tool upgrade mlx-lm` |
| `mlxm version` (`-v`, `--version`) | Show `mlxm` and installed `mlx-lm` versions |
| `mlxm help` (`-h`, `--help`) | Show usage information |

## Examples

```bash
# Install mlx-lm
mlxm install

# List cached models
mlxm list

# Inspect model #1 (size, quantization, path, etc.)
mlxm info 1

# Start model #1 as a background server
mlxm serve 1 -d

# Query the running server (thinking is hidden as "Thinking...")
mlxm ask "Explain Go's concurrency model in 3 bullet points"

# Pipe input from stdin
echo "Summarize this text" | mlxm ask

# Show thinking output alongside the answer
mlxm ask "Solve this logic puzzle" --show-thinking

# Check server status and stop it
mlxm status
mlxm stop

# Delete model #1 from cache
mlxm delete 1
```

## Directories & Environment Variables

- **Model cache**: Resolved in order of `HF_HUB_CACHE` → `HF_HOME/hub` → `~/.cache/huggingface/hub`.
- **Server state & logs**: Stored in `MLXM_STATE_DIR` (defaults to `~/.cache/mlxm`) as `server.json` and `server.log`.
