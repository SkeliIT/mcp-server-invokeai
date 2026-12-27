# InvokeAI MCP Server

![InvokeAI MCP Server icon](assets/com.vitexsoftware.mcp-server-invokeai.svg)

A [Model Context Protocol (MCP)](https://modelcontextprotocol.io) server that integrates InvokeAI with Claude Code, enabling AI-powered image generation, transformation, and upscaling directly from your AI assistant.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

This MCP server provides a seamless bridge between Claude Code and your local InvokeAI instance, enabling powerful image generation workflows without leaving your development environment. Perfect for creating logos, icons, illustrations, and other visual assets for your projects.

## Features

- **Text-to-Image Generation**: Create images from natural language descriptions
- **Image-to-Image Transformation**: Refine, modify, or stylize existing images
- **LoRA Support**: Apply fine-tuned LoRA models for specialized styles (logos, illustrations, etc.)
- **Full SDXL Support**: Automatic detection and proper configuration for SDXL models with dual CLIP encoders
- **VAE Override Support**: Use external VAE models to fix incompatible built-in VAEs or optimize for specific use cases
- **AI-Powered Upscaling**: Enhance images to higher resolutions (2x-4x) using state-of-the-art Spandrel models
- **Flexible Model Support**: Compatible with Stable Diffusion 1.5, SDXL, and custom fine-tuned models
- **Comprehensive Parameter Control**: Fine-tune generation with width, height, steps, CFG scale, schedulers, and seeds
- **Queue Management**: Monitor and track InvokeAI processing status

## Prerequisites

- **InvokeAI**: A running instance (v4.0+) accessible at `http://127.0.0.1:9090` (or custom URL)
- **Claude Code**: Anthropic's Claude CLI tool installed and configured
- **Python**: Version 3.10 or higher
- **Hardware**: GPU with sufficient VRAM for your chosen models (see [Model Requirements](#model-requirements))

## Installation

### Debian / mcprack

```bash
sudo apt install mcp-server-invokeai
# Optional catalog registration (mcprack >= 1.6.0):
sudo apt install mcprack-mcp-server-invokeai
mcprack server probe /usr/bin/mcp-server-invokeai --set-env INVOKEAI_READ_ONLY=true
```

The launcher, package and catalog entry are `mcp-server-invokeai`. The Python
package is `mcp_server_invokeai`. The old `invokeai-mcp-server` command
(a Debian compatibility symlink) and `invokeai_mcp_server` module still work.
Both commands support `--help` and `--version`; transport is always stdio.

The Debian smoke test uses a fresh random MCprack secret key and an in-memory
database. It invokes the Python CLI directly to avoid loading production
configuration from `/etc/mcprack/env`; no service reconfiguration is needed
for Jenkins or autopkgtest.

### Option 1: Install from PyPI

The easiest way to install the InvokeAI MCP server:

```bash
pip install mcp-server-invokeai
```

Then register with Claude Code:

```bash
# Linux/macOS/WSL
claude mcp add --scope user invokeai python -m mcp_server_invokeai

# Windows
claude mcp add --scope user invokeai python -m mcp_server_invokeai
```

### Option 2: Install via Smithery

Install using the Smithery CLI for automatic configuration:

```bash
npx @smithery/cli install invokeai --client claude
```

### Option 3: Install from Source

For development or customization:

```bash
# Clone the repository
git clone https://github.com/Vitexus/mcp-server-invokeai.git
cd mcp-server-invokeai

# Run the automated setup script
./setup.sh
```

**Or manually:**

```bash
# Clone the repository
git clone https://github.com/Vitexus/mcp-server-invokeai.git
cd mcp-server-invokeai

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .
```

## Configuration

| Variable               | Default                               | Secret | Purpose                                                                                                            |
| ---------------------- | ------------------------------------- | ------ | ------------------------------------------------------------------------------------------------------------------ |
| `INVOKEAI_BASE_URL`    | `http://127.0.0.1:9090`               | No     | HTTP(S) API URL; no credentials, query or fragment. Local/private addresses are intentional for InvokeAI.          |
| `INVOKEAI_EMAIL`       | —                                     | No     | Sign-in name for an InvokeAI in multi-user mode; set together with the password. Give each user their own account. |
| `INVOKEAI_PASSWORD`    | —                                     | No     | Password of that account (secret). The token is renewed automatically when it expires.                            |
| `INVOKEAI_ALLOW_INSECURE_AUTH` | `false`                       | No     | Allow sign-in over plain HTTP to a non-loopback InvokeAI. The password is then readable on the network.           |
| `INVOKEAI_READ_ONLY`   | `false`                               | No     | `true`, `1` or `yes` disables registration of all image-creating tools.                                            |
| `INVOKEAI_UPLOAD_ROOT` | Home and system temporary directories | No     | Allowed upload roots, separated by `:` on Unix or `;` on Windows. Symlinks are resolved before confinement checks. |
| `INVOKEAI_REQUEST_TIMEOUT` | `120`                             | No     | Seconds allowed for one InvokeAI API request (`0 <` value `<= 86400`).                                             |
| `INVOKEAI_GENERATION_TIMEOUT` | `240`                          | No     | Seconds to wait for a queued generation/upscale before reporting it as still running (see `get_generation_result`). |

No credential parameters are accepted or logged. Do not put credentials in the
API URL. For an InvokeAI in multi-user mode set `INVOKEAI_EMAIL` and
`INVOKEAI_PASSWORD`; otherwise it must run in single-user mode or behind an
independently authenticated local gateway. Environment proxy settings are not inherited by the API client.

Requests time out after `INVOKEAI_REQUEST_TIMEOUT` (default 120) seconds; generation
polling stops after `INVOKEAI_GENERATION_TIMEOUT` (default 240) seconds. A job that
is still running then is **not** an error: the tool returns its `batch_id` and the
caller fetches the image with `get_generation_result`. Keep
`INVOKEAI_GENERATION_TIMEOUT` about 60 s below the MCP client/proxy request timeout
(e.g. `MCP_TOOL_TIMEOUT` for Claude Code, the server's *Request timeout* in mcprack
and the reverse proxy's `ProxyTimeout`), otherwise the gateway answers `HTTP 502`
before the server can report the pending job. Invalid values are logged and
replaced by the default.

While InvokeAI runs a large video job its API can be slow, and if the host runs
out of memory the service is killed and restarted. The errors tell these apart:
*stopped or restarting* (connection refused), *connection timed out* (network),
*API is busy* (connected, no answer within `INVOKEAI_REQUEST_TIMEOUT`) and
*connection broke*. Polling retries all of them until its wait budget is used up,
then reports the `batch_id` as state unknown. InvokeAI cancels running jobs when
it restarts; such a batch is reported as canceled. In mcprack, a `wait_seconds`
of up to 300 needs the server's *Request timeout* above that value (the default
for a server without one is 10 s, 25 s inside an aggregate).

API responses larger than 2 MiB fail explicitly, and tool text is capped at
16000 characters with a truncation notice. Uploads accept PNG/JPEG/WebP up to
50 MiB. Prompts are limited to 10000 characters, seeds to unsigned 32-bit integers,
and identifiers to letters, digits, underscores, hyphens and dots.
Existing tool names and parameter names/defaults are unchanged.

`server.json` is the canonical registry/catalog metadata, installed at
`/usr/share/mcp-server-invokeai/server.json`. `lhm.plugin.json` is retained for
legacy consumers. The server-kind UUID is permanent across future releases.
The combined InvokeAI/MCP SVG icon is installed into the hicolor scalable
application icon theme and referenced by AppStream and the registry manifest.
The InvokeAI mark is Apache-2.0; the MCP mark and composite layout are MIT.
The marks retain their respective ownership and do not imply endorsement.

### Upstream tracking

Fork of [coinstax/invokeai-mcp-server](https://github.com/coinstax/invokeai-mcp-server).
Last checked 2026-12-04: v1.0.1 plus main commit `2b76649` is already included;
no newer upstream commits/releases or published project security advisories.
The current FastMCP/MCP dependency floors are retained.
The upload, model and queue contracts and saved-image result format were also
cross-checked against the local InvokeAI source revision `40e09b6`. Queue item
discovery requests at most 50 recent IDs; an unidentifiable output fails rather
than returning another user's gallery image. This is a source-contract check,
not a live GPU generation test.

### For Source Installation Only

If you installed from source, register with Claude Code:

**Linux/WSL/macOS:**

```bash
claude mcp add --scope user invokeai \
  ~/invokeai-mcp-server/venv/bin/python \
  ~/invokeai-mcp-server/invokeai_mcp_server.py
```

**Windows:**

```bash
claude mcp add --scope user invokeai ^
  C:\path\to\invokeai-mcp-server\venv\Scripts\python.exe ^
  C:\path\to\invokeai-mcp-server\invokeai_mcp_server.py
```

### Verify Installation

```bash
claude mcp list
```

Expected output:

```
invokeai: ... - ✓ Connected
```

After registration, restart Claude Code or start a new conversation to access the tools.

## Usage

### Available Tools

| Tool               | Annotation class | Read-only | Destructive | Idempotent | Open world |
| ------------------ | ---------------- | --------- | ----------- | ---------- | ---------- |
| `list_models`      | READ_ONLY        | Yes       | No          | Yes        | Yes        |
| `get_queue_status` | READ_ONLY        | Yes       | No          | Yes        | Yes        |
| `get_generation_result` | READ_ONLY   | Yes       | No          | Yes        | Yes        |
| `generate_video`   | CREATE           | No        | No          | No         | Yes        |
| `generate_image`   | CREATE           | No        | No          | No         | Yes        |
| `img2img`          | CREATE           | No        | No          | No         | Yes        |
| `upscale_image`    | CREATE           | No        | No          | No         | Yes        |

Image tools enqueue jobs and create new images; they never replace or delete
the source image. No destructive tools exist, so the companion need not force
read-only mode by default.

#### `generate_video`

Queue a short video that animates a start image (Wan 2.2 A14B image-to-video) and
return its `batch_id` at once; fetch the result with `get_generation_result`.
`image_path` is the name of an image in InvokeAI or a file on the server;
`prompt` describes the movement. Defaults: 832×480, 33 frames at 16 fps, 4 steps.

InvokeAI needs the Wan 2.2 I2V high and low noise models, both step-distilled
LoRAs, the Wan VAE and the UMT5 encoder. The returned video URL requires an
InvokeAI sign-in.

#### `generate_image`

Generate images from text prompts with optional LoRA support.

**Parameters:**

- `prompt` (string, required): Description of the image to generate
- `negative_prompt` (string, optional): Elements to avoid in the generation
- `width` (integer, optional, default: 512): Image width (64-2048px)
- `height` (integer, optional, default: 512): Image height (64-2048px)
- `steps` (integer, optional, default: 30): Denoising steps (1-150)
- `cfg_scale` (float, optional, default: 7.5): Guidance scale (1.0-20.0)
- `scheduler` (string, optional, default: "euler"): Sampling scheduler
- `seed` (integer, optional): Random seed for reproducibility
- `model_key` (string, optional): Specific model identifier
- `lora_key` (string, optional): LoRA model identifier for fine-tuned style control
- `lora_weight` (float, optional, default: 1.0): LoRA strength (0.0-2.0)
- `vae_key` (string, optional): VAE model identifier to override model's built-in VAE

**Example:**

```
Generate a minimalist tech logo with blue and white colors, geometric shapes, flat design
```

**Example with LoRA:**

```
Generate a professional logo using the logomkrdsxl LoRA with prompt: "tech startup logo, modern, clean"
```

#### `img2img`

Transform existing images using text guidance with optional LoRA support.

**Parameters:**

- `image_path` (string, required): Path to source image or `image_name` from previous generation
- `prompt` (string, required): Description of desired transformation
- `negative_prompt` (string, optional): Elements to avoid
- `strength` (float, optional, default: 0.75): Transformation strength (0.0-1.0)
- `steps` (integer, optional, default: 30): Denoising steps (1-150)
- `cfg_scale` (float, optional, default: 7.5): Guidance scale (1.0-20.0)
- `scheduler` (string, optional, default: "euler"): Sampling scheduler
- `seed` (integer, optional): Random seed for reproducibility
- `model_key` (string, optional): Specific model identifier
- `lora_key` (string, optional): LoRA model identifier for fine-tuned style control
- `lora_weight` (float, optional, default: 1.0): LoRA strength (0.0-2.0)
- `vae_key` (string, optional): VAE model identifier to override model's built-in VAE

**Example:**

```
Refine this logo with strength 0.6: /path/to/sketch.png
Prompt: professional polished logo, clean lines, modern aesthetic
```

**Example with LoRA:**

```
Transform logo.png with logomkrdsxl LoRA at strength 0.6 to make it more professional
```

#### `upscale_image`

Enhance image resolution using AI upscaling.

**Parameters:**

- `image_path` (string, required): Path to image or `image_name` from previous generation
- `model_key` (string, optional): Specific upscaling model (auto-selects if omitted)

**Example:**

```
Upscale this image to high resolution: generated_logo.png
```

#### `list_models`

List available models in your InvokeAI instance.

**Parameters:**

- `model_type` (string, optional, default: "main"): Model type (main, vae, lora, controlnet, embedding, spandrel_image_to_image)

**Example:**

```
List all available SDXL models
```

#### `get_queue_status`

Check InvokeAI processing queue status.

**Parameters:**

- `queue_id` (string, optional, default: "default"): Queue identifier

#### `get_generation_result`

Wait for and fetch the image of a generation that `generate_image`, `img2img` or
`upscale_image` reported as still running. Returns the image when finished, or the
current progress while it is still pending (call again).

**Parameters:**

- `batch_id` (string, required): Batch ID returned by the pending generation
- `wait_seconds` (integer, optional, default: 120, 0-300): Seconds to wait; `0` only checks

## Model Requirements

### VRAM Requirements

| Model Type           | Minimum VRAM | Recommended VRAM | Notes                                 |
| -------------------- | ------------ | ---------------- | ------------------------------------- |
| SD 1.5               | 4GB          | 6-8GB            | Faster generation, good for iteration |
| SDXL                 | 8GB          | 12GB+            | Higher quality, slower generation     |
| Upscaling (Spandrel) | 4GB          | 6GB+             | Depends on source image resolution    |

### Recommended Models

#### Base Models

**Stable Diffusion XL (SDXL)**

- Superior quality for detailed graphics and illustrations
- Better text rendering capabilities
- Ideal for final production assets
- Download from: [Stability AI on HuggingFace](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)

**Stable Diffusion 1.5**

- Faster generation for rapid prototyping
- Lower VRAM requirements
- Recommended: [Dreamshaper](https://civitai.com/models/4384/dreamshaper), [Realistic Vision](https://civitai.com/models/4201/realistic-vision)

#### Specialized Models (LoRAs)

- **Vector Illustration LoRA** - Clean vector-style graphics
- **Logo Maker 9000 SDXL** - Purpose-built for logo generation
- **Flat Design LoRAs** - Modern UI/UX style illustrations

Model repositories:

- [Civitai](https://civitai.com/) - Community models and LoRAs
- [HuggingFace](https://huggingface.co/) - Official Stability AI models

> **Note:** FLUX models use a different architecture and may have limited compatibility with InvokeAI's workflow system. For best results, use SD 1.5 or SDXL-based models.

## Workflow Examples

### Logo Design Pipeline

```
1. Generate initial concept with LoRA (512x512, 25 steps, logomkrdsxl LoRA)
2. Refine with img2img + LoRA (strength 0.6-0.7)
3. Upscale to high resolution (4x)
4. Export final asset
```

### LoRA Workflow

```
1. List available LoRAs: list_models(model_type="lora")
2. Generate with LoRA: generate_image(prompt="...", lora_key="...", lora_weight=1.0)
3. Experiment with weights: Try 0.5 (subtle), 1.0 (standard), 1.5 (strong)
4. Combine with img2img for iterative refinement
```

### Rapid Prototyping

```
1. Generate variations (SD 1.5 for speed)
2. Select best candidate
3. Upscale to production resolution
4. Apply final refinements with img2img
```

## Architecture

The server implements a graph-based workflow system that interfaces with InvokeAI's node architecture:

1. **Model Loading** - Initializes selected SD model and VAE
2. **Prompt Encoding** - Processes positive and negative prompts via CLIP
3. **Latent Generation** - Creates noise tensors with specified dimensions
4. **Denoising** - Iteratively refines latents using the diffusion process
5. **Decoding** - Converts latents to pixel space via VAE
6. **Output** - Saves final image to InvokeAI's storage

All workflows are automatically constructed and managed by the server based on the requested operation.

## Troubleshooting

### Server Not Connecting

**Symptoms:** MCP server doesn't appear in Claude Code tools list

**Solutions:**

1. Verify InvokeAI is running: `curl http://127.0.0.1:9090/api/v1/app/version`
2. Check server registration: `claude mcp list`
3. Restart Claude Code or start a new conversation
4. Check Python dependencies: `pip install -r requirements.txt`

### Common Issues

| Issue               | Cause                 | Solution                                                                  |
| ------------------- | --------------------- | ------------------------------------------------------------------------- |
| Connection refused  | InvokeAI not running  | Start InvokeAI service                                                    |
| No models available | Models not installed  | Install models via InvokeAI Model Manager                                 |
| Import errors       | Missing dependencies  | Run `pip install -r requirements.txt`                                     |
| Generation fails    | Insufficient VRAM     | Reduce image size or use SD 1.5                                           |
| Upscaling fails     | No Spandrel models    | Install upscaling models in InvokeAI                                      |
| SDXL + LoRA issues  | Model incompatibility | Ensure LoRA base type matches SDXL model                                  |
| Black images (SDXL) | Corrupt/missing VAE   | Use VAE override: `vae_key: "sdxl.vae"` or `vae_key: "sdxl-vae-fp16-fix"` |

### Uninstalling

**If installed via PyPI:**

```bash
pip uninstall mcp-server-invokeai
claude mcp remove invokeai
```

**If installed via Smithery:**

```bash
smithery uninstall invokeai --client claude
```

**If installed from source:**

```bash
claude mcp remove invokeai
```

## Development

### Testing

Test the server directly:

```bash
python3 -m mcp_server_invokeai
```

The server will start in stdio mode, waiting for MCP protocol messages.

Validate without a live InvokeAI backend:

```bash
python3 -m pytest tests/ -q
PYTHONPATH=/usr/lib/mcprack python3 -m mcprack.manifest validate server.json
PYTHONPATH=/usr/lib/mcprack python3 -m mcprack.manifest sync --check --env INVOKEAI_READ_ONLY=false server.json -- python3 -m mcp_server_invokeai
dpkg-buildpackage -us -uc -b
```

### Project Structure

```
mcp-server-invokeai/
├── mcp_server_invokeai/      # Server implementation and CLI
├── invokeai_mcp_server.py    # Compatibility module
├── server.json              # Canonical registry/catalog metadata
├── requirements.txt           # Python dependencies
├── setup.sh                   # Automated setup script
├── README.md                  # Documentation
└── LICENSE                    # MIT License
```

## Contributing

Contributions are welcome! Please feel free to submit issues, feature requests, or pull requests.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Built on the [Model Context Protocol](https://modelcontextprotocol.io)
- Powered by [InvokeAI](https://github.com/invoke-ai/InvokeAI)
- Integrated with [Claude Code](https://claude.ai/claude-code)

## Links

- **Repository**: https://github.com/Vitexus/mcp-server-invokeai
- **InvokeAI**: https://github.com/invoke-ai/InvokeAI
- **Model Context Protocol**: https://modelcontextprotocol.io
- **Issues**: https://github.com/Vitexus/mcp-server-invokeai/issues
