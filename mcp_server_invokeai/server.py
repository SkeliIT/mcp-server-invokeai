#!/usr/bin/env python3
"""
InvokeAI MCP Server
Provides tools for image generation using a local InvokeAI instance.
"""

import asyncio
import base64
import io
import ipaddress
import json
import logging
import os
import uuid
import random
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal, Optional
from urllib.parse import quote, urljoin, urlsplit

import httpx
from PIL import Image
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from mcp.types import ImageContent, TextContent, ToolAnnotations
from pydantic import Field

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("invokeai-mcp")

# InvokeAI API configuration
INVOKEAI_BASE_URL = os.environ.get("INVOKEAI_BASE_URL", "http://127.0.0.1:9090")
READ_ONLY = os.environ.get("INVOKEAI_READ_ONLY", "").lower() in ("1", "true", "yes")


def _positive_seconds(name: str, raw: str | None, default: float) -> float:
    """Parse a positive timeout in seconds (max 24 h) read from the environment."""
    raw = (raw or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = float("nan")
    if not (0 < value <= 86400):
        logger.warning("%s must be a number of seconds between 0 and 86400; using %g", name, default)
        return default
    return value


# One HTTP call to the API, and waiting for a whole generation. Keep the generation
# wait ~60 s below the MCP client/proxy request timeout (e.g. mcprack request_timeout
# and the reverse proxy's timeout): a job that outlasts the wait is reported as pending
# and fetched with get_generation_result instead of failing with a gateway error.
REQUEST_TIMEOUT = _positive_seconds(
    "INVOKEAI_REQUEST_TIMEOUT", os.environ.get("INVOKEAI_REQUEST_TIMEOUT"), 120.0,
)
GENERATION_TIMEOUT = _positive_seconds(
    "INVOKEAI_GENERATION_TIMEOUT", os.environ.get("INVOKEAI_GENERATION_TIMEOUT"), 240.0,
)
DEFAULT_QUEUE_ID = "default"
ALLOWED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_ERROR_CHARS = 500
# Full-size download; a 4x upscale PNG is tens of megabytes. Only a preview is returned.
MAX_IMAGE_BYTES = 100 * 1024 * 1024
# Clients cap one server-sent event at 1 MiB; base64 adds a third on top of this.
MAX_INLINE_IMAGE_BYTES = 512 * 1024
MAX_PREVIEW_SIDE = 1024
MAX_OUTPUT_CHARS = 16000
IDENTIFIER_PATTERN = r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$"

# Initialize MCP server
mcp = FastMCP("invokeai", mask_error_details=True)

READ_ONLY_ANNOTATIONS = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=True)
CREATE_ANNOTATIONS = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=True)

# HTTP client
http_client: Optional[httpx.AsyncClient] = None


class InvokeAIAuth(httpx.Auth):
    """Sign in to a multi-user InvokeAI and renew the token when it expires."""

    # The body is read up front so a request can be sent again after signing in.
    requires_request_body = True

    def __init__(self, identifier: str, password: str):
        self.identifier = identifier
        self.password = password
        self.token: Optional[str] = None

    async def async_auth_flow(self, request: httpx.Request):
        fresh = self.token is None
        if fresh:
            await self._read_token((yield self._login_request(request)))
        request.headers["Authorization"] = f"Bearer {self.token}"
        response = yield request
        if response.status_code == 401 and not fresh:
            await self._read_token((yield self._login_request(request)))
            request.headers["Authorization"] = f"Bearer {self.token}"
            yield request

    def _login_request(self, request: httpx.Request) -> httpx.Request:
        base = INVOKEAI_BASE_URL.rstrip("/")
        return httpx.Request(
            "POST", f"{base}/api/v1/auth/login",
            json={"email": self.identifier, "password": self.password},
            extensions=request.extensions,
        )

    async def _read_token(self, response: httpx.Response) -> None:
        await response.aread()
        try:
            token = response.json()["token"] if response.is_success else None
        except (ValueError, KeyError, TypeError):
            token = None
        if not isinstance(token, str) or not token:
            self.token = None
            raise ToolError("InvokeAI sign-in failed; check INVOKEAI_EMAIL and INVOKEAI_PASSWORD.")
        self.token = token


def _is_loopback(host: Optional[str]) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host or "").is_loopback
    except ValueError:
        return False


def _credentials() -> Optional[InvokeAIAuth]:
    """Return the auth handler, or None for an InvokeAI without sign-in."""
    identifier = os.environ.get("INVOKEAI_EMAIL", "")
    password = os.environ.get("INVOKEAI_PASSWORD", "")
    if not identifier and not password:
        return None
    if not identifier or not password:
        raise ToolError("Set both INVOKEAI_EMAIL and INVOKEAI_PASSWORD, or neither.")
    url = urlsplit(INVOKEAI_BASE_URL)
    allow_insecure = os.environ.get("INVOKEAI_ALLOW_INSECURE_AUTH", "").lower() in ("true", "1", "yes")
    if url.scheme != "https" and not _is_loopback(url.hostname) and not allow_insecure:
        raise ToolError(
            "Refusing to send the InvokeAI password over plain HTTP. Use an https INVOKEAI_BASE_URL, "
            "or set INVOKEAI_ALLOW_INSECURE_AUTH=true if you trust the network."
        )
    return InvokeAIAuth(identifier, password)


def get_client() -> httpx.AsyncClient:
    """Get or create HTTP client."""
    global http_client
    if http_client is None:
        url = urlsplit(INVOKEAI_BASE_URL)
        if (
            url.scheme not in ("http", "https") or not url.hostname
            or url.username is not None or url.password is not None
            or url.query or url.fragment
        ):
            raise ToolError("INVOKEAI_BASE_URL must be an HTTP(S) URL without credentials, query or fragment.")
        http_client = httpx.AsyncClient(
            base_url=INVOKEAI_BASE_URL, timeout=REQUEST_TIMEOUT, trust_env=False,
            auth=_credentials(),
        )
    return http_client


async def _error_detail(response: httpx.Response) -> str:
    """InvokeAI's own reason for a failed request: the `detail` field only, bounded."""
    body = bytearray()
    async for chunk in response.aiter_bytes():
        body.extend(chunk)
        if len(body) > 65536:
            return ""
    try:
        detail = json.loads(bytes(body))["detail"]
        if isinstance(detail, list):  # request validation errors; `input` is left out
            detail = "; ".join(
                f"{'.'.join(str(part) for part in e.get('loc', []))}: {e.get('msg', '')}" for e in detail
            )
    except (ValueError, KeyError, TypeError, AttributeError):
        return ""
    return str(detail)[:MAX_ERROR_CHARS]


class InvokeAIUnavailable(ToolError):
    """InvokeAI gave no usable answer; the request may succeed later."""


def _transport_error(exc: httpx.HTTPError) -> InvokeAIUnavailable:
    """Say which way the connection failed, without leaking URLs or internals."""
    if isinstance(exc, httpx.ConnectTimeout):
        reason = "Cannot connect to InvokeAI: the connection timed out. Check the API URL and network."
    elif isinstance(exc, httpx.ConnectError):
        reason = (
            "Cannot connect to InvokeAI: the service is stopped or restarting, or the API URL is wrong."
        )
    elif isinstance(exc, httpx.TimeoutException):
        reason = (
            f"InvokeAI accepted the connection but did not answer within {REQUEST_TIMEOUT:g} s: "
            "its API is busy. Queued and running jobs are not cancelled by this."
        )
    else:
        reason = "The connection to InvokeAI broke; the service may have crashed or be restarting."
    return InvokeAIUnavailable(reason)


async def _request(method: str, path: str, **kwargs: Any) -> httpx.Response:
    """Bound API responses and expose only safe, actionable transport errors."""
    try:
        async with get_client().stream(method, path, **kwargs) as response:
            if not response.is_success:
                detail = await _error_detail(response)
                raise ToolError(
                    f"InvokeAI returned HTTP {response.status_code}{f': {detail}' if detail else ''}. "
                    "Check the selected image/model/queue and the InvokeAI service configuration."
                )
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > MAX_RESPONSE_BYTES:
                    raise ToolError("InvokeAI response exceeds the 2 MiB limit; narrow the request.")
                body.extend(chunk)
            result = httpx.Response(
                response.status_code, content=bytes(body), request=response.request,
            )
            try:
                result.json()
            except (ValueError, UnicodeDecodeError):
                raise ToolError("InvokeAI returned invalid JSON; check the API URL and service version.") from None
            return result
    except httpx.HTTPError as exc:
        raise _transport_error(exc) from None


def _preview(data: bytes) -> bytes:
    """A downscaled JPEG copy of an image, small enough for the tool result."""
    try:
        with Image.open(io.BytesIO(data)) as source:
            image = source.convert("RGBA")
        image.thumbnail((MAX_PREVIEW_SIDE, MAX_PREVIEW_SIDE))
        flat = Image.new("RGB", image.size, "white")  # JPEG has no transparency
        flat.paste(image, mask=image)
        while True:
            output = io.BytesIO()
            flat.save(output, "JPEG", quality=85)
            if output.tell() <= MAX_INLINE_IMAGE_BYTES:
                return output.getvalue()
            flat = flat.resize((max(1, flat.width * 3 // 4), max(1, flat.height * 3 // 4)))
    except (OSError, Image.DecompressionBombError):
        raise ToolError("Cannot make a preview of the generated image; open its URL instead.") from None


async def _image_content(image_name: str) -> ImageContent:
    """Return a preview of the output so the MCP client need not reach InvokeAI."""
    try:
        async with get_client().stream(
            "GET", f"/api/v1/images/i/{quote(image_name, safe='')}/full"
        ) as response:
            if not response.is_success:
                raise ToolError(f"InvokeAI returned HTTP {response.status_code} while downloading the image.")
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > MAX_IMAGE_BYTES:
                    raise ToolError("Generated image is too large to preview; open its URL instead.")
                body.extend(chunk)
    except httpx.HTTPError:
        raise ToolError("Cannot download the generated image from InvokeAI.") from None
    if not body:
        raise ToolError("InvokeAI returned an empty generated image.")
    preview = await asyncio.to_thread(_preview, bytes(body))
    return ImageContent(data=base64.b64encode(preview).decode("ascii"), mimeType="image/jpeg")


def _bounded_output(text: str) -> str:
    notice = "\n\n[Output truncated to 16000 characters.]"
    if len(text) > MAX_OUTPUT_CHARS:
        return text[:MAX_OUTPUT_CHARS - len(notice)] + notice
    return text


async def enqueue_graph(graph: dict, queue_id: str = DEFAULT_QUEUE_ID) -> dict:
    """Enqueue a graph for processing."""
    batch = {
        "batch": {
            "graph": graph,
            "runs": 1,
            "data": None
        }
    }

    response = await _request("POST",
        f"/api/v1/queue/{queue_id}/enqueue_batch",
        json=batch
    )
    response.raise_for_status()
    return response.json()


async def _batch_item(batch_id: str, queue_id: str = DEFAULT_QUEUE_ID) -> Optional[dict]:
    """Return this batch's own queue item, searching the 50 newest ones."""
    response = await _request(
        "GET", f"/api/v1/queue/{queue_id}/item_ids", params={"order_dir": "DESC", "limit": 50},
    )
    response.raise_for_status()
    for item_id in response.json().get("item_ids", [])[:50]:
        item_response = await _request("GET", f"/api/v1/queue/{queue_id}/i/{item_id}")
        item = item_response.json()
        if item.get("batch_id") == batch_id:
            return item
    return None


async def _batch_output(batch_id: str, queue_id: str = DEFAULT_QUEUE_ID) -> Optional[dict]:
    """Return the image or video output saved by this batch, or None if it cannot be determined.

    The gallery is shared: on a server used by several people the newest image
    is not necessarily ours, so the answer is read from the batch's own queue item.
    """
    item = await _batch_item(batch_id, queue_id)
    if item is None:
        return None
    session = item.get("session", {})
    prepared = session.get("source_prepared_mapping", {})
    results = session.get("results", {})
    for source_id, output_type in (("save_image", "image_output"), ("save_video", "video_output")):
        for node_id in prepared.get(source_id, []):
            output = results.get(node_id, {})
            if output.get("type") == output_type:
                return output
    return None


async def _batch_failure(batch_id: str, queue_id: str) -> str:
    """The error InvokeAI recorded on the failed queue item, if it can be read."""
    try:
        item = await _batch_item(batch_id, queue_id) or {}
    except (ToolError, httpx.HTTPError):
        return ""
    reason = ": ".join(str(item[k]) for k in ("error_type", "error_message") if item.get(k))
    return reason[:MAX_ERROR_CHARS]


class GenerationPending(Exception):
    """The batch is still running in InvokeAI when the wait budget ran out."""

    def __init__(self, batch_id: str, elapsed: float, status: dict | None = None):
        super().__init__(f"Batch {batch_id} still running after {elapsed:g} s")
        self.batch_id = batch_id
        self.elapsed = elapsed
        self.status = status or {}


def _pending_result(exc: GenerationPending) -> list[TextContent | ImageContent]:
    """A non-error answer telling the caller how to collect a still-running job."""
    progress = ""
    if exc.status.get("total"):
        progress = (
            f" Progress: {exc.status.get('completed', 0)}/{exc.status['total']} done, "
            f"{exc.status.get('in_progress', 0)} running, {exc.status.get('pending', 0)} queued."
        )
    return [TextContent(
        type="text",
        text=(
            f"The result is still being generated in InvokeAI (waited {exc.elapsed:g} s).{progress}\n\n"
            f"Batch ID: {exc.batch_id}\n\n"
            f"Call get_generation_result with batch_id=\"{exc.batch_id}\" to wait for and fetch the result. "
            "Do not start a new generation."
        ),
    )]


async def wait_for_completion(batch_id: str, queue_id: str = DEFAULT_QUEUE_ID, timeout: float | None = None) -> dict:
    """Wait for a batch to complete and return its output image.

    Raises GenerationPending (not an error) when the wait budget is used up while the
    batch is still queued or running; the batch itself keeps running in InvokeAI.
    """
    if timeout is None:
        timeout = GENERATION_TIMEOUT
    loop = asyncio.get_running_loop()
    start_time = loop.time()

    while True:
        # Get batch status
        try:
            response = await _request("GET", f"/api/v1/queue/{queue_id}/b/{batch_id}/status")
        except InvokeAIUnavailable as exc:
            # A busy or restarting InvokeAI is worth waiting for within the budget.
            if loop.time() - start_time + 1 > timeout:
                raise InvokeAIUnavailable(
                    f"{exc} The state of batch_id {batch_id} is unknown; do not queue it again, "
                    "call get_generation_result later."
                ) from None
            await asyncio.sleep(1)
            continue
        response.raise_for_status()
        status_data = response.json()

        # Check for failures
        failed_count = status_data.get("failed", 0)
        if failed_count > 0:
            reason = await _batch_failure(batch_id, queue_id)
            raise ToolError(
                f"Generation failed with {failed_count} failed item(s). "
                f"{f'InvokeAI reports {reason}. ' if reason else ''}"
                "Check the InvokeAI logs for model or GPU errors."
            )

        if status_data.get("canceled", 0) > 0:
            raise ToolError(
                f"Batch {batch_id} was canceled and will produce no output. InvokeAI also cancels "
                "running jobs when it restarts (for example after running out of memory)."
            )

        # Check completion
        completed = status_data.get("completed", 0)
        total = status_data.get("total", 0)

        if completed == total and total > 0:
            output = await _batch_output(batch_id, queue_id)
            if output is not None:
                node_id = "save_video" if output["type"] == "video_output" else "save_image"
                return {"batch_id": batch_id, "status": "completed", "result": {"outputs": {node_id: output}}}
            raise ToolError("The batch completed without an identifiable output; inspect the InvokeAI queue item.")

        # Out of budget: the job is still running, so say so instead of failing.
        elapsed = loop.time() - start_time
        if elapsed + 1 > timeout:
            raise GenerationPending(batch_id, round(elapsed), status_data)

        # Wait before checking again
        await asyncio.sleep(1)


async def get_image_url(image_name: str) -> str:
    """Get the URL for an image."""
    response = await _request("GET", f"/api/v1/images/i/{quote(image_name, safe='')}/urls")
    response.raise_for_status()
    data = response.json()
    image_url = data.get("image_url")
    if not isinstance(image_url, str) or not image_url:
        raise ToolError("InvokeAI did not return an image URL; check the image in the gallery.")
    parsed = urlsplit(image_url)
    if parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
        raise ToolError("InvokeAI returned an image URL containing credentials or query data; check its configuration.")
    return image_url


def _upload_roots() -> list:
    """Directories uploads may be read from (INVOKEAI_UPLOAD_ROOT, os.pathsep-separated)."""
    raw = os.environ.get("INVOKEAI_UPLOAD_ROOT")
    if raw:
        return [Path(r).resolve() for r in raw.split(os.pathsep) if r]
    return [Path.home().resolve(), Path(tempfile.gettempdir()).resolve()]


def _safe_upload_path(image_path: str) -> Path:
    """Resolve symlinks and confine the path to the allowed roots and image types."""
    path = Path(image_path).expanduser().resolve()
    if not any(path.is_relative_to(root) for root in _upload_roots()):
        raise ToolError("Image path is outside the allowed upload directories (see INVOKEAI_UPLOAD_ROOT)")
    if path.suffix.lower() not in ALLOWED_IMAGE_SUFFIXES:
        raise ToolError(f"Unsupported image type: {path.suffix or '(none)'}")
    if not path.is_file():
        raise ToolError(f"Image file not found: {path.name}")
    if path.stat().st_size > MAX_UPLOAD_BYTES:
        raise ToolError("Image file is too large to upload")
    return path


async def upload_image(image_path: str) -> str:
    """Upload an image file and return its image_name."""
    image_path = str(_safe_upload_path(image_path))

    with open(image_path, 'rb') as f:
        mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".png": "image/png"}[
            Path(image_path).suffix.lower()
        ]
        files = {'file': (os.path.basename(image_path), f, mime)}
        response = await _request("POST",
            "/api/v1/images/upload",
            params={"image_category": "general", "is_intermediate": "false"},
            files=files,
        )
        response.raise_for_status()
        data = response.json()
        return data["image_name"]


async def list_models(model_type: str = "main") -> list:
    """List available models."""
    response = await _request("GET", "/api/v2/models/", params={"model_type": model_type})
    response.raise_for_status()
    data = response.json()
    return data.get("models", [])


async def get_model_info(model_key: str) -> Optional[dict]:
    """Get information about a specific model."""
    response = await _request("GET", f"/api/v2/models/i/{quote(model_key, safe='')}")
    model_data = response.json()
    if not isinstance(model_data, dict):
        raise ToolError("InvokeAI returned invalid model information; check the model installation.")
    return model_data


async def default_model_key() -> str:
    """Pick the default main model: sd-1 if installed, otherwise sdxl."""
    models = await list_models("main")
    for base in ("sd-1", "sdxl"):
        for model in models:
            if model.get("base") == base:
                return model["key"]
    raise ToolError("No suitable model found (need an sd-1 or sdxl main model)")


async def create_text2img_graph(
    prompt: str,
    negative_prompt: str = "",
    model_key: Optional[str] = None,
    lora_key: Optional[str] = None,
    lora_weight: float = 1.0,
    vae_key: Optional[str] = None,
    width: int = 512,
    height: int = 512,
    steps: int = 30,
    cfg_scale: float = 7.5,
    scheduler: str = "euler",
    seed: Optional[int] = None
) -> dict:
    """Create a text-to-image generation graph with optional LoRA and VAE support."""

    # Use default model if not specified
    if model_key is None:
        model_key = await default_model_key()

    # Get model information
    model_info = await get_model_info(model_key)
    if not model_info:
        raise ToolError(f"Model {model_key} not found")

    # Validate model info has required fields
    if not isinstance(model_info, dict):
        raise ToolError(f"Model {model_key} returned invalid data type: {type(model_info)}")

    required_fields = ["key", "hash", "name", "base", "type"]
    for field in required_fields:
        if field not in model_info or model_info[field] is None:
            raise ToolError(f"Model {model_key} is missing required field: {field}")

    # Generate random seed if not provided
    if seed is None:
        import random
        seed = random.randint(0, 2**32 - 1)

    # Detect if this is an SDXL model
    is_sdxl = model_info["base"] == "sdxl"

    # Build nodes dictionary
    nodes = {
        # Main model loader - use sdxl_model_loader for SDXL models
        "model_loader": {
            "type": "sdxl_model_loader" if is_sdxl else "main_model_loader",
            "id": "model_loader",
            "model": {
                "key": model_info["key"],
                "hash": model_info["hash"],
                "name": model_info["name"],
                "base": model_info["base"],
                "type": model_info["type"]
            }
        },

        # Positive prompt encoding - use sdxl_compel_prompt for SDXL
        "positive_prompt": {
            "type": "sdxl_compel_prompt" if is_sdxl else "compel",
            "id": "positive_prompt",
            "prompt": prompt,
            **({"style": prompt} if is_sdxl else {})
        },

        # Negative prompt encoding - use sdxl_compel_prompt for SDXL
        "negative_prompt": {
            "type": "sdxl_compel_prompt" if is_sdxl else "compel",
            "id": "negative_prompt",
            "prompt": negative_prompt,
            **({"style": ""} if is_sdxl else {})
        },

        # Noise generation
        "noise": {
            "type": "noise",
            "id": "noise",
            "seed": seed,
            "width": width,
            "height": height,
            "use_cpu": False
        },

        # Denoise latents (main generation step)
        "denoise": {
            "type": "denoise_latents",
            "id": "denoise",
            "steps": steps,
            "cfg_scale": cfg_scale,
            "scheduler": scheduler,
            "denoising_start": 0,
            "denoising_end": 1
        },

        # Convert latents to image
        "latents_to_image": {
            "type": "l2i",
            "id": "latents_to_image"
        },

        # Save image
        "save_image": {
            "type": "save_image",
            "id": "save_image",
            "is_intermediate": False
        }
    }

    # Add LoRA loader if requested
    if lora_key is not None:
        lora_info = await get_model_info(lora_key)
        if not lora_info:
            raise ToolError(f"LoRA model {lora_key} not found")

        # Validate LoRA info has required fields
        required_fields = ["key", "hash", "name", "base", "type"]
        for field in required_fields:
            if field not in lora_info or lora_info[field] is None:
                raise ToolError(f"LoRA model {lora_key} is missing required field: {field}")

        nodes["lora_loader"] = {
            "type": "lora_loader",
            "id": "lora_loader",
            "lora": {
                "key": lora_info["key"],
                "hash": lora_info["hash"],
                "name": lora_info["name"],
                "base": lora_info["base"],
                "type": lora_info["type"]
            },
            "weight": lora_weight
        }

    # Add VAE loader if requested (to override model's built-in VAE)
    if vae_key is not None:
        vae_info = await get_model_info(vae_key)
        if not vae_info:
            raise ToolError(f"VAE model {vae_key} not found")

        # Validate VAE info has required fields
        required_fields = ["key", "hash", "name", "base", "type"]
        for field in required_fields:
            if field not in vae_info or vae_info[field] is None:
                raise ToolError(f"VAE model {vae_key} is missing required field: {field}")

        nodes["vae_loader"] = {
            "type": "vae_loader",
            "id": "vae_loader",
            "vae_model": {
                "key": vae_info["key"],
                "hash": vae_info["hash"],
                "name": vae_info["name"],
                "base": vae_info["base"],
                "type": vae_info["type"]
            }
        }

    # Build edges
    edges = []

    # Determine source for UNet and CLIP (model_loader or lora_loader)
    unet_source = "lora_loader" if lora_key is not None else "model_loader"
    clip_source = "lora_loader" if lora_key is not None else "model_loader"
    # Determine source for VAE (vae_loader if specified, otherwise model_loader)
    vae_source = "vae_loader" if vae_key is not None else "model_loader"

    # If using LoRA, connect model_loader to lora_loader first
    if lora_key is not None:
        edges.extend([
            {
                "source": {"node_id": "model_loader", "field": "unet"},
                "destination": {"node_id": "lora_loader", "field": "unet"}
            },
            {
                "source": {"node_id": "model_loader", "field": "clip"},
                "destination": {"node_id": "lora_loader", "field": "clip"}
            }
        ])
        # Note: lora_loader doesn't have a clip2 field, so for SDXL we route clip2 directly from model_loader

    # Connect UNet and CLIP to downstream nodes
    edges.extend([
        # Connect UNet to denoise
        {
            "source": {"node_id": unet_source, "field": "unet"},
            "destination": {"node_id": "denoise", "field": "unet"}
        },
        # Connect CLIP to prompts
        {
            "source": {"node_id": clip_source, "field": "clip"},
            "destination": {"node_id": "positive_prompt", "field": "clip"}
        },
        {
            "source": {"node_id": clip_source, "field": "clip"},
            "destination": {"node_id": "negative_prompt", "field": "clip"}
        },
    ])

    # For SDXL models, also connect clip2
    # Note: clip2 always comes from model_loader, even when using LoRA (lora_loader doesn't support clip2)
    if is_sdxl:
        edges.extend([
            {
                "source": {"node_id": "model_loader", "field": "clip2"},
                "destination": {"node_id": "positive_prompt", "field": "clip2"}
            },
            {
                "source": {"node_id": "model_loader", "field": "clip2"},
                "destination": {"node_id": "negative_prompt", "field": "clip2"}
            },
        ])

    edges.extend([

        # Connect prompts to denoise
        {
            "source": {"node_id": "positive_prompt", "field": "conditioning"},
            "destination": {"node_id": "denoise", "field": "positive_conditioning"}
        },
        {
            "source": {"node_id": "negative_prompt", "field": "conditioning"},
            "destination": {"node_id": "denoise", "field": "negative_conditioning"}
        },

        # Connect noise to denoise
        {
            "source": {"node_id": "noise", "field": "noise"},
            "destination": {"node_id": "denoise", "field": "noise"}
        },

        # Connect denoise to latents_to_image
        {
            "source": {"node_id": "denoise", "field": "latents"},
            "destination": {"node_id": "latents_to_image", "field": "latents"}
        },
        {
            "source": {"node_id": vae_source, "field": "vae"},
            "destination": {"node_id": "latents_to_image", "field": "vae"}
        },

        # Connect latents_to_image to save_image
        {
            "source": {"node_id": "latents_to_image", "field": "image"},
            "destination": {"node_id": "save_image", "field": "image"}
        }
    ])

    graph = {
        "id": "text2img_graph",
        "nodes": nodes,
        "edges": edges
    }

    return graph


async def create_img2img_graph(
    image_name: str,
    prompt: str,
    negative_prompt: str = "",
    strength: float = 0.75,
    model_key: Optional[str] = None,
    lora_key: Optional[str] = None,
    lora_weight: float = 1.0,
    vae_key: Optional[str] = None,
    steps: int = 30,
    cfg_scale: float = 7.5,
    scheduler: str = "euler",
    seed: Optional[int] = None
) -> dict:
    """Create an image-to-image generation graph with optional LoRA and VAE support."""

    # Use default model if not specified
    if model_key is None:
        model_key = await default_model_key()

    # Get model information
    model_info = await get_model_info(model_key)
    if not model_info:
        raise ToolError(f"Model {model_key} not found")

    # Validate model info has required fields
    if not isinstance(model_info, dict):
        raise ToolError(f"Model {model_key} returned invalid data type: {type(model_info)}")

    required_fields = ["key", "hash", "name", "base", "type"]
    for field in required_fields:
        if field not in model_info or model_info[field] is None:
            raise ToolError(f"Model {model_key} is missing required field: {field}")

    # Generate random seed if not provided
    if seed is None:
        import random
        seed = random.randint(0, 2**32 - 1)

    # Calculate denoising range based on strength
    # strength of 1.0 = full denoising (like text2img)
    # strength of 0.0 = no denoising (returns original)
    denoising_start = 1.0 - strength
    denoising_end = 1.0

    # Detect if this is an SDXL model
    is_sdxl = model_info["base"] == "sdxl"

    # Build nodes dictionary
    nodes = {
        # Image to latents - convert input image
        "image_to_latents": {
            "type": "i2l",
            "id": "image_to_latents",
            "image": {
                "image_name": image_name
            }
        },

        # Main model loader - use sdxl_model_loader for SDXL models
        "model_loader": {
            "type": "sdxl_model_loader" if is_sdxl else "main_model_loader",
            "id": "model_loader",
            "model": {
                "key": model_info["key"],
                "hash": model_info["hash"],
                "name": model_info["name"],
                "base": model_info["base"],
                "type": model_info["type"]
            }
        },

        # Positive prompt encoding - use sdxl_compel_prompt for SDXL
        "positive_prompt": {
            "type": "sdxl_compel_prompt" if is_sdxl else "compel",
            "id": "positive_prompt",
            "prompt": prompt,
            **({"style": prompt} if is_sdxl else {})
        },

        # Negative prompt encoding - use sdxl_compel_prompt for SDXL
        "negative_prompt": {
            "type": "sdxl_compel_prompt" if is_sdxl else "compel",
            "id": "negative_prompt",
            "prompt": negative_prompt,
            **({"style": ""} if is_sdxl else {})
        },

        # Noise generation
        "noise": {
            "type": "noise",
            "id": "noise",
            "seed": seed,
            "use_cpu": False
        },

        # Denoise latents (transformation step)
        "denoise": {
            "type": "denoise_latents",
            "id": "denoise",
            "steps": steps,
            "cfg_scale": cfg_scale,
            "scheduler": scheduler,
            "denoising_start": denoising_start,
            "denoising_end": denoising_end
        },

        # Convert latents to image
        "latents_to_image": {
            "type": "l2i",
            "id": "latents_to_image"
        },

        # Save image
        "save_image": {
            "type": "save_image",
            "id": "save_image",
            "is_intermediate": False
        }
    }

    # Add LoRA loader if requested
    if lora_key is not None:
        lora_info = await get_model_info(lora_key)
        if not lora_info:
            raise ToolError(f"LoRA model {lora_key} not found")

        # Validate LoRA info has required fields
        required_fields = ["key", "hash", "name", "base", "type"]
        for field in required_fields:
            if field not in lora_info or lora_info[field] is None:
                raise ToolError(f"LoRA model {lora_key} is missing required field: {field}")

        nodes["lora_loader"] = {
            "type": "lora_loader",
            "id": "lora_loader",
            "lora": {
                "key": lora_info["key"],
                "hash": lora_info["hash"],
                "name": lora_info["name"],
                "base": lora_info["base"],
                "type": lora_info["type"]
            },
            "weight": lora_weight
        }

    # Add VAE loader if requested (to override model's built-in VAE)
    if vae_key is not None:
        vae_info = await get_model_info(vae_key)
        if not vae_info:
            raise ToolError(f"VAE model {vae_key} not found")

        # Validate VAE info has required fields
        required_fields = ["key", "hash", "name", "base", "type"]
        for field in required_fields:
            if field not in vae_info or vae_info[field] is None:
                raise ToolError(f"VAE model {vae_key} is missing required field: {field}")

        nodes["vae_loader"] = {
            "type": "vae_loader",
            "id": "vae_loader",
            "vae_model": {
                "key": vae_info["key"],
                "hash": vae_info["hash"],
                "name": vae_info["name"],
                "base": vae_info["base"],
                "type": vae_info["type"]
            }
        }

    # Build edges
    edges = []

    # Determine source for UNet and CLIP (model_loader or lora_loader)
    unet_source = "lora_loader" if lora_key is not None else "model_loader"
    clip_source = "lora_loader" if lora_key is not None else "model_loader"
    # Determine source for VAE (vae_loader if specified, otherwise model_loader)
    vae_source = "vae_loader" if vae_key is not None else "model_loader"

    # If using LoRA, connect model_loader to lora_loader first
    if lora_key is not None:
        edges.extend([
            {
                "source": {"node_id": "model_loader", "field": "unet"},
                "destination": {"node_id": "lora_loader", "field": "unet"}
            },
            {
                "source": {"node_id": "model_loader", "field": "clip"},
                "destination": {"node_id": "lora_loader", "field": "clip"}
            }
        ])
        # Note: lora_loader doesn't have a clip2 field, so for SDXL we route clip2 directly from model_loader

    # Connect image_to_latents edges
    edges.extend([
        # Connect image_to_latents to denoise (provides starting latents)
        {
            "source": {"node_id": "image_to_latents", "field": "latents"},
            "destination": {"node_id": "denoise", "field": "latents"}
        },
        {
            "source": {"node_id": "image_to_latents", "field": "width"},
            "destination": {"node_id": "noise", "field": "width"}
        },
        {
            "source": {"node_id": "image_to_latents", "field": "height"},
            "destination": {"node_id": "noise", "field": "height"}
        },

        # Connect UNet to denoise
        {
            "source": {"node_id": unet_source, "field": "unet"},
            "destination": {"node_id": "denoise", "field": "unet"}
        },
        # Connect CLIP to prompts
        {
            "source": {"node_id": clip_source, "field": "clip"},
            "destination": {"node_id": "positive_prompt", "field": "clip"}
        },
        {
            "source": {"node_id": clip_source, "field": "clip"},
            "destination": {"node_id": "negative_prompt", "field": "clip"}
        },
    ])

    # For SDXL models, also connect clip2
    # Note: clip2 always comes from model_loader, even when using LoRA (lora_loader doesn't support clip2)
    if is_sdxl:
        edges.extend([
            {
                "source": {"node_id": "model_loader", "field": "clip2"},
                "destination": {"node_id": "positive_prompt", "field": "clip2"}
            },
            {
                "source": {"node_id": "model_loader", "field": "clip2"},
                "destination": {"node_id": "negative_prompt", "field": "clip2"}
            },
        ])

    edges.extend([
        # Connect prompts to denoise
        {
            "source": {"node_id": "positive_prompt", "field": "conditioning"},
            "destination": {"node_id": "denoise", "field": "positive_conditioning"}
        },
        {
            "source": {"node_id": "negative_prompt", "field": "conditioning"},
            "destination": {"node_id": "denoise", "field": "negative_conditioning"}
        },

        # Connect noise to denoise
        {
            "source": {"node_id": "noise", "field": "noise"},
            "destination": {"node_id": "denoise", "field": "noise"}
        },

        # Connect denoise to latents_to_image
        {
            "source": {"node_id": "denoise", "field": "latents"},
            "destination": {"node_id": "latents_to_image", "field": "latents"}
        },
        {
            "source": {"node_id": vae_source, "field": "vae"},
            "destination": {"node_id": "latents_to_image", "field": "vae"}
        },
        {
            "source": {"node_id": "model_loader", "field": "vae"},
            "destination": {"node_id": "image_to_latents", "field": "vae"}
        },

        # Connect latents_to_image to save_image
        {
            "source": {"node_id": "latents_to_image", "field": "image"},
            "destination": {"node_id": "save_image", "field": "image"}
        }
    ])

    graph = {
        "id": "img2img_graph",
        "nodes": nodes,
        "edges": edges
    }

    return graph


async def upscale_image(image_name: str, model_key: Optional[str] = None) -> str:
    """Upscale an image using Spandrel image-to-image models."""
    client = get_client()

    # Get available upscaling models if no model specified
    if model_key is None:
        models = await list_models("spandrel_image_to_image")
        if not models:
            raise ToolError("No upscaling models available")
        model_key = models[0]["key"]  # Use first available model

    # Get model information
    model_info = await get_model_info(model_key)
    if not model_info:
        raise ToolError(f"Upscaling model {model_key} not found")

    # Validate model info has required fields
    required_fields = ["key", "hash", "name", "base", "type"]
    for field in required_fields:
        if field not in model_info or model_info[field] is None:
            raise ToolError(f"Upscaling model {model_key} is missing required field: {field}")

    # Create simple upscaling graph
    graph = {
        "id": "upscale_graph",
        "nodes": {
            "load_image": {
                "type": "image",
                "id": "load_image",
                "image": {"image_name": image_name}
            },
            "upscale": {
                "type": "spandrel_image_to_image",
                "id": "upscale",
                # The default 512 px tiles make SwinIR run out of memory on 16 GB cards.
                "tile_size": 256,
                "image_to_image_model": {
                    "key": model_info["key"],
                    "hash": model_info["hash"],
                    "name": model_info["name"],
                    "base": model_info["base"],
                    "type": model_info["type"]
                }
            },
            "save_image": {
                "type": "save_image",
                "id": "save_image",
                "is_intermediate": False
            }
        },
        "edges": [
            {
                "source": {"node_id": "load_image", "field": "image"},
                "destination": {"node_id": "upscale", "field": "image"}
            },
            {
                "source": {"node_id": "upscale", "field": "image"},
                "destination": {"node_id": "save_image", "field": "image"}
            }
        ]
    }

    # Enqueue and wait for completion
    result = await enqueue_graph(graph)
    batch_id = result["batch"]["batch_id"]
    completed = await wait_for_completion(batch_id)

    # Extract image name from result
    if "result" in completed and "outputs" in completed["result"]:
        outputs = completed["result"]["outputs"]
        for node_id, output in outputs.items():
            if output.get("type") == "image_output":
                return output["image"]["image_name"]

    raise ToolError("Upscaling failed: no output image found")


Scheduler = Literal["euler","euler_k","lms","ddim","ddpm","deis","pndm","heun","dpm_2","dpm_2_a","dpmpp_2s","dpmpp_2m","dpmpp_2m_k","dpmpp_sde","dpmpp_sde_k","unipc","lcm"]


def _view_url(image_name: str) -> str:
    return urljoin(INVOKEAI_BASE_URL, f"/api/v1/images/i/{quote(image_name, safe='')}/full")


async def _run_graph(graph: dict) -> tuple[str, Optional[str]]:
    """Enqueue a graph, wait for it and return (batch_id, output image name)."""
    result = await enqueue_graph(graph)
    batch_id = result["batch"]["batch_id"]
    logger.info(f"Enqueued batch {batch_id}, waiting for completion...")
    completed = await wait_for_completion(batch_id)
    for output in completed.get("result", {}).get("outputs", {}).values():
        if output.get("type") == "image_output":
            return batch_id, output["image"]["image_name"]
    raise ToolError("InvokeAI completed the batch without an output image; inspect the queue item.")


async def _resolve_image(image_path: str) -> str:
    """Upload a local file, or pass through an existing InvokeAI image_name."""
    if "/" in image_path or "\\" in image_path:
        logger.info("Uploading a local source image")
        return await upload_image(image_path)
    return image_path


async def _wan_model(model_type: str, expert: Optional[str] = None) -> dict:
    """Find the installed Wan 2.2 A14B component for one graph node."""
    for model in await list_models(model_type):
        if model_type != "wan_t5_encoder" and model.get("base") != "wan":
            continue
        if expert and model.get("expert") != expert:
            continue
        if model_type == "main" and model.get("variant") != "i2v_a14b":
            continue
        return {k: model[k] for k in ("key", "hash", "name", "base", "type")}
    role = f"{expert}-noise {model_type}" if expert else model_type
    raise ToolError(f"InvokeAI has no Wan 2.2 image-to-video model for: {role}.")


async def create_video_graph(
    image_name: str, prompt: str, width: int, height: int, num_frames: int,
    steps: int, seed: int, fps: int,
) -> dict:
    """Wan 2.2 A14B image-to-video with the step-distilled LoRA pair (guidance 1)."""
    nodes = {
        "load": {
            "type": "wan_model_loader",
            "model": await _wan_model("main", "high"),
            "transformer_low_noise_model": await _wan_model("main", "low"),
            "vae_model": await _wan_model("vae"),
            "wan_t5_encoder_model": await _wan_model("wan_t5_encoder"),
        },
        "lora_high": {"type": "wan_lora_loader", "lora": await _wan_model("lora", "high"), "weight": 1.0},
        "lora_low": {"type": "wan_lora_loader", "lora": await _wan_model("lora", "low"), "weight": 1.0},
        "prompt": {"type": "wan_text_encoder", "prompt": prompt},
        "ref": {
            "type": "wan_ref_image_encoder", "image": {"image_name": image_name},
            "width": width, "height": height, "num_frames": num_frames,
        },
        "denoise": {
            "type": "wan_video_denoise", "width": width, "height": height, "num_frames": num_frames,
            "steps": steps, "guidance_scale": 1.0, "guidance_scale_low_noise": 1.0, "seed": seed,
        },
        "save_video": {"type": "wan_l2v", "fps": fps},
    }
    for node_id, node in nodes.items():
        node["id"] = node_id
        node["is_intermediate"] = node_id != "save_video"
    links = (
        ("load", "transformer", "lora_high", "transformer"),
        ("lora_high", "transformer", "lora_low", "transformer"),
        ("lora_low", "transformer", "denoise", "transformer"),
        ("load", "wan_t5_encoder", "prompt", "wan_t5_encoder"),
        ("prompt", "conditioning", "denoise", "positive_conditioning"),
        ("load", "vae", "ref", "vae"),
        ("ref", "ref_image", "denoise", "ref_image"),
        ("denoise", "latents", "save_video", "latents"),
        ("load", "vae", "save_video", "vae"),
    )
    return {
        "id": str(uuid.uuid4()),
        "nodes": nodes,
        "edges": [
            {"source": {"node_id": a, "field": b}, "destination": {"node_id": c, "field": d}}
            for a, b, c, d in links
        ],
    }


async def generate_video(
    image_path: Annotated[str, Field(description="image_name of a previous generation, or a path to the first frame on the server", min_length=1, max_length=4096)],
    prompt: Annotated[str, Field(description="What should move and how", min_length=1, max_length=10000)],
    width: Annotated[int, Field(description="Video width in pixels", ge=256, le=1280, multiple_of=16)] = 832,
    height: Annotated[int, Field(description="Video height in pixels", ge=256, le=1280, multiple_of=16)] = 480,
    num_frames: Annotated[int, Field(description="Frame count, 4n+1 (33 = about 2 s at 16 fps)", ge=5, le=81)] = 33,
    fps: Annotated[int, Field(description="Frames per second", ge=8, le=30)] = 16,
    steps: Annotated[int, Field(description="Denoising steps (the installed LoRA is made for 4)", ge=2, le=20)] = 4,
    seed: Annotated[Optional[int], Field(description="Random seed for reproducibility (optional)", ge=0, le=4294967295)] = None,
) -> str:
    if (num_frames - 1) % 4:
        raise ToolError("num_frames must be 4n+1, for example 17, 33, 49, 65 or 81.")
    logger.info("Queuing a video")
    graph = await create_video_graph(
        await _resolve_image(image_path), prompt, width, height, num_frames, steps,
        random.randrange(2**32) if seed is None else seed, fps,
    )
    batch_id = (await enqueue_graph(graph))["batch"]["batch_id"]
    return (
        f"Video generation queued. It usually takes many minutes.\n\nBatch ID: {batch_id}\n\n"
        f"Call get_generation_result with batch_id=\"{batch_id}\" to check for the video. "
        "Do not queue it again."
    )


@mcp.tool(
    title="Get Queue Status",
    description="Get the status of the InvokeAI processing queue.",
    annotations=READ_ONLY_ANNOTATIONS,
)
async def get_queue_status(
    queue_id: Annotated[str, Field(description="Queue identifier", min_length=1, max_length=128, pattern=IDENTIFIER_PATTERN)] = DEFAULT_QUEUE_ID,
) -> str:
    response = await _request("GET", f"/api/v1/queue/{queue_id}/status")
    response.raise_for_status()
    return _bounded_output(f"Queue Status:\n\n{json.dumps(response.json(), indent=2)}")


@mcp.tool(
    name="list_models",
    title="List Models",
    description="List available AI models in InvokeAI.",
    annotations=READ_ONLY_ANNOTATIONS,
)
async def list_models_tool(
    model_type: Annotated[
        Literal["main", "vae", "lora", "controlnet", "embedding", "spandrel_image_to_image"],
        Field(description="Type of models to list"),
    ] = "main",
) -> str:
    models = await list_models(model_type)
    lines = [
        f"- {m.get('name', 'Unknown')} (key: {m.get('key', 'unknown')}, base: {m.get('base', 'unknown')})"
        for m in models
    ]
    return _bounded_output(f"Available {model_type} models:\n\n" + "\n".join(lines))


@mcp.tool(
    name="get_generation_result",
    title="Get Generation Result",
    description=(
        "Wait for and fetch the result of a video queued by generate_video, or of an image that generate_image, "
        "img2img or upscale_image reported as still running. Pass the batch_id they returned; repeat the call while it is still pending."
    ),
    annotations=READ_ONLY_ANNOTATIONS,
)
async def get_generation_result(
    batch_id: Annotated[str, Field(description="Batch ID returned by a generation that was still running", min_length=1, max_length=128, pattern=IDENTIFIER_PATTERN)],
    wait_seconds: Annotated[int, Field(description="Seconds to wait for the job to finish (0 = just check)", ge=0, le=300)] = 120,
) -> list[TextContent | ImageContent]:
    # Only the 50 newest queue items are searched for the output image, so fetch results soon after completion.
    try:
        completed = await wait_for_completion(batch_id, timeout=wait_seconds)
    except GenerationPending as pending:
        return _pending_result(pending)
    for output in completed.get("result", {}).get("outputs", {}).values():
        if output.get("type") == "video_output":
            video_name = output["video"]["video_name"]
            video_url = urljoin(INVOKEAI_BASE_URL, f"/api/v1/videos/i/{quote(video_name, safe='')}/full")
            return [TextContent(type="text", text=_bounded_output(
                f"Video generated successfully!\n\nBatch ID: {batch_id}\nVideo Name: {video_name}\n"
                f"Size: {output.get('width')}x{output.get('height')}, {output.get('num_frames')} frames\n\n"
                f"Video URL (needs an InvokeAI sign-in): {video_url}"
            ))]
        if output.get("type") == "image_output":
            image_name = output["image"]["image_name"]
            image_url = await get_image_url(image_name)
            return [
                TextContent(
                    type="text",
                    text=_bounded_output(
                        f"Image generated successfully!\n\nBatch ID: {batch_id}\nImage Name: {image_name}\n"
                        f"Image URL: {image_url}\n\nYou can view the image at: {_view_url(image_name)}"
                    ),
                ),
                await _image_content(image_name),
            ]
    raise ToolError("InvokeAI completed the batch without an output image; inspect the queue item.")


async def generate_image(
    prompt: Annotated[str, Field(description="The text prompt describing the image to generate", min_length=1, max_length=10000)],
    negative_prompt: Annotated[str, Field(description="Negative prompt (things to avoid in the image)", max_length=10000)] = "",
    width: Annotated[int, Field(description="Image width in pixels", ge=64, le=2048)] = 512,
    height: Annotated[int, Field(description="Image height in pixels", ge=64, le=2048)] = 512,
    steps: Annotated[int, Field(description="Number of denoising steps", ge=1, le=150)] = 30,
    cfg_scale: Annotated[float, Field(description="Classifier-free guidance scale", ge=1.0, le=20.0)] = 7.5,
    scheduler: Annotated[Scheduler, Field(description="Sampling scheduler")] = "euler",
    seed: Annotated[Optional[int], Field(description="Random seed for reproducibility (optional)", ge=0, le=4294967295)] = None,
    model_key: Annotated[Optional[str], Field(description="Model identifier (optional, uses default if not specified)", min_length=1, max_length=256, pattern=IDENTIFIER_PATTERN)] = None,
    lora_key: Annotated[Optional[str], Field(description="LoRA model identifier (optional, for fine-tuned style control)", min_length=1, max_length=256, pattern=IDENTIFIER_PATTERN)] = None,
    lora_weight: Annotated[float, Field(description="LoRA weight/strength", ge=0.0, le=2.0)] = 1.0,
    vae_key: Annotated[Optional[str], Field(description="VAE model identifier (optional, overrides model's built-in VAE)", min_length=1, max_length=256, pattern=IDENTIFIER_PATTERN)] = None,
) -> list[TextContent | ImageContent]:
    logger.info("Generating an image")
    graph = await create_text2img_graph(
        prompt=prompt, negative_prompt=negative_prompt, model_key=model_key,
        lora_key=lora_key, lora_weight=lora_weight, vae_key=vae_key,
        width=width, height=height, steps=steps, cfg_scale=cfg_scale,
        scheduler=scheduler, seed=seed,
    )
    try:
        batch_id, image_name = await _run_graph(graph)
    except GenerationPending as pending:
        return _pending_result(pending)
    if image_name is None:
        raise ToolError("Image generation returned no output image; inspect the InvokeAI queue.")
    image_url = await get_image_url(image_name)
    return [
        TextContent(
            type="text",
            text=_bounded_output(
                f"Image generated successfully!\n\nImage Name: {image_name}\nImage URL: {image_url}\n\n"
                f"You can view the image at: {_view_url(image_name)}"
            ),
        ),
        await _image_content(image_name),
    ]


async def img2img(
    image_path: Annotated[str, Field(description="Path to the source image file to transform, OR image_name from a previous generation", min_length=1, max_length=4096)],
    prompt: Annotated[str, Field(description="The text prompt describing the desired transformation", min_length=1, max_length=10000)],
    negative_prompt: Annotated[str, Field(description="Negative prompt (things to avoid)", max_length=10000)] = "",
    strength: Annotated[float, Field(description="How much to transform the image (0.0-1.0). Higher = more changes. Typical: 0.6-0.8", ge=0.0, le=1.0)] = 0.75,
    steps: Annotated[int, Field(description="Number of denoising steps", ge=1, le=150)] = 30,
    cfg_scale: Annotated[float, Field(description="Classifier-free guidance scale", ge=1.0, le=20.0)] = 7.5,
    scheduler: Annotated[Scheduler, Field(description="Sampling scheduler")] = "euler",
    seed: Annotated[Optional[int], Field(description="Random seed for reproducibility (optional)", ge=0, le=4294967295)] = None,
    model_key: Annotated[Optional[str], Field(description="Model identifier (optional, uses default if not specified)", min_length=1, max_length=256, pattern=IDENTIFIER_PATTERN)] = None,
    lora_key: Annotated[Optional[str], Field(description="LoRA model identifier (optional, for fine-tuned style control)", min_length=1, max_length=256, pattern=IDENTIFIER_PATTERN)] = None,
    lora_weight: Annotated[float, Field(description="LoRA weight/strength", ge=0.0, le=2.0)] = 1.0,
    vae_key: Annotated[Optional[str], Field(description="VAE model identifier (optional, overrides model's built-in VAE)", min_length=1, max_length=256, pattern=IDENTIFIER_PATTERN)] = None,
) -> list[TextContent | ImageContent]:
    logger.info("Transforming an image")
    image_name = await _resolve_image(image_path)
    graph = await create_img2img_graph(
        image_name=image_name, prompt=prompt, negative_prompt=negative_prompt,
        strength=strength, model_key=model_key, lora_key=lora_key,
        lora_weight=lora_weight, vae_key=vae_key, steps=steps,
        cfg_scale=cfg_scale, scheduler=scheduler, seed=seed,
    )
    try:
        batch_id, result_name = await _run_graph(graph)
    except GenerationPending as pending:
        return _pending_result(pending)
    if result_name is None:
        raise ToolError("Image transformation returned no output image; inspect the InvokeAI queue.")
    image_url = await get_image_url(result_name)
    return [
        TextContent(
            type="text",
            text=_bounded_output(
                f"Image transformation completed!\n\nOriginal: {image_name}\nResult: {result_name}\n"
                f"Strength: {strength}\n\nImage URL: {image_url}\n\nView at: {_view_url(result_name)}"
            ),
        ),
        await _image_content(result_name),
    ]


async def upscale_image_tool(
    image_path: Annotated[str, Field(description="Path to the image file to upscale, OR image_name from a previous generation", min_length=1, max_length=4096)],
    model_key: Annotated[Optional[str], Field(description="Upscaling model key to use (optional, uses default if not specified)", min_length=1, max_length=256, pattern=IDENTIFIER_PATTERN)] = None,
) -> list[TextContent | ImageContent]:
    logger.info("Upscaling an image")
    image_name = await _resolve_image(image_path)
    try:
        upscaled = await upscale_image(image_name, model_key)
    except GenerationPending as pending:
        return _pending_result(pending)
    image_url = await get_image_url(upscaled)
    return [
        TextContent(
            type="text",
            text=_bounded_output(
                f"Image upscaled successfully!\n\nOriginal: {image_name}\nUpscaled: {upscaled}\n\n"
                f"Image URL: {image_url}\n\nView at: {_view_url(upscaled)}"
            ),
        ),
        await _image_content(upscaled),
    ]


if not READ_ONLY:
    mcp.tool(
        name="generate_video", title="Generate Video",
        description="Queue a short video that animates a start image (Wan 2.2 image-to-video). Returns a batch ID at once; fetch the result later with get_generation_result.",
        annotations=CREATE_ANNOTATIONS,
    )(generate_video)
    mcp.tool(
        name="generate_image", title="Generate Image",
        description="Generate an image from a text prompt using InvokeAI (enqueues a job and creates a new image). Returns the generated image URL.",
        annotations=CREATE_ANNOTATIONS,
    )(generate_image)
    mcp.tool(
        name="img2img", title="Image to Image",
        description="Transform an existing image using a text prompt (image-to-image generation). Creates a new image; useful for refining, modifying, or stylizing existing images.",
        annotations=CREATE_ANNOTATIONS,
    )(img2img)
    mcp.tool(
        name="upscale_image", title="Upscale Image",
        description="Upscale an image to higher resolution using AI upscaling (typically 2x-4x). Creates a new image.",
        annotations=CREATE_ANNOTATIONS,
    )(upscale_image_tool)

def main() -> None:
    """Run the MCP server over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
