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
import re
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal, Optional
from urllib.parse import quote, urljoin, urlsplit

import httpx
from PIL import Image
from fastmcp import FastMCP
from fastmcp.exceptions import ResourceError, ToolError
from fastmcp.server.dependencies import get_context
from mcp.types import (
    BlobResourceContents, EmbeddedResource, ImageContent, ResourceLink, TextContent, ToolAnnotations,
)
from pydantic import Field

from mcp_server_invokeai import media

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
# How long one tool call may wait. Proxies and clients between the caller and this
# server cut silent requests off at limits the server cannot know, so stay short.
MAX_WAIT_SECONDS = _positive_seconds(
    "INVOKEAI_MAX_WAIT_SECONDS", os.environ.get("INVOKEAI_MAX_WAIT_SECONDS"), 25.0,
)


def _byte_limit(name: str, raw: str | None, default: int) -> int:
    """Parse a byte count read from the environment (0 switches the transfer off)."""
    raw = (raw or "").strip()
    if not raw:
        return default
    if not raw.isdecimal():
        logger.warning("%s must be a whole number of bytes; using %d", name, default)
        return default
    return int(raw)


# Largest file sent whole (before base64, which adds a third). The default leaves room
# under mcprack's PROXY_MAX_RESPONSE_BYTES (16 MiB) for base64 and the preview.
MAX_INLINE_BYTES = _byte_limit(
    "INVOKEAI_MAX_INLINE_BYTES", os.environ.get("INVOKEAI_MAX_INLINE_BYTES"), 8 * 1024 * 1024,
)
POLL_SECONDS = 2.0  # never ask InvokeAI about a batch more often than this
PROGRESS_SECONDS = 5.0  # nor send MCP progress more often than this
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
MAX_VIDEO_PREVIEW_SIDE = 768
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


class InvokeAIHTTPError(ToolError):
    """InvokeAI answered with an error status."""

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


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
                raise InvokeAIHTTPError(
                    f"InvokeAI returned HTTP {response.status_code}{f': {detail}' if detail else ''}. "
                    "Check the selected image/model/queue and the InvokeAI service configuration.",
                    response.status_code,
                )
            if response.status_code == 204:
                return httpx.Response(204, request=response.request)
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


def _preview(data: bytes, max_side: int = MAX_PREVIEW_SIDE) -> bytes:
    """A downscaled JPEG copy of an image, small enough for the tool result."""
    try:
        with Image.open(io.BytesIO(data)) as source:
            image = source.convert("RGBA")
        image.thumbnail((max_side, max_side))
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


class MediaTooLarge(ToolError):
    """A download stopped at its size limit; `size` is None when InvokeAI did not declare it."""

    def __init__(self, what: str, size: Optional[int] = None):
        super().__init__(f"The {what} is too large to transfer; open its URL instead.")
        self.size = size


async def _download(path: str, limit: int, what: str) -> bytes:
    """Fetch a file with this server's own sign-in, reading at most `limit` bytes."""
    try:
        async with get_client().stream("GET", path) as response:
            if not response.is_success:
                raise ToolError(f"InvokeAI returned HTTP {response.status_code} while downloading the {what}.")
            declared = response.headers.get("content-length", "")
            if declared.isdecimal() and int(declared) > limit:
                raise MediaTooLarge(what, int(declared))
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > limit:
                    raise MediaTooLarge(what)
                body.extend(chunk)
    except httpx.HTTPError:
        raise ToolError(f"Cannot download the {what} from InvokeAI.") from None
    if not body:
        raise ToolError(f"InvokeAI returned an empty {what}.")
    return bytes(body)


def _file_path(kind: str, name: str, part: str = "full") -> str:
    return f"/api/v1/{kind}/i/{quote(name, safe='')}/{part}"


def _jpeg_content(data: bytes) -> ImageContent:
    return ImageContent(type="image", data=base64.b64encode(data).decode("ascii"), mimeType="image/jpeg")


async def _image_content(image_name: str) -> ImageContent:
    """Return a preview of the output so the MCP client need not reach InvokeAI."""
    data = await _download(_file_path("images", image_name), MAX_IMAGE_BYTES, "generated image")
    return _jpeg_content(await asyncio.to_thread(_preview, data))


def _resource_link(kind: str, name: str, mime_type: str, size: Optional[int] = None) -> ResourceLink:
    return ResourceLink(
        type="resource_link", uri=f"invokeai://{kind}/{quote(name, safe='')}", name=name,
        mimeType=mime_type, size=size,
        description="Read this resource to fetch the file through the MCP server.",
    )


async def _video_preview(video_name: str, video: Optional[bytes], num_frames: Any,
                         no_video: str) -> tuple[Optional[ImageContent], str]:
    """(preview, note). Frames showing the motion if possible, else InvokeAI's thumbnail. Never raises."""
    reason = no_video
    try:
        if video is not None:
            grid = await asyncio.to_thread(media.frame_grid, video, num_frames)
            data = await asyncio.to_thread(_preview, grid, MAX_VIDEO_PREVIEW_SIDE)
            return _jpeg_content(data), (
                "Preview: frames from the start to the end of the video, left to right, top to bottom."
            )
    except (media.FrameError, ToolError) as exc:
        reason = str(exc)
    except Exception as exc:  # a preview must not cost the caller the result
        logger.warning("Frame preview failed: %s", type(exc).__name__)
        reason = "the frames could not be processed"
    try:
        thumbnail = await _download(_file_path("videos", video_name, "thumbnail"), MAX_IMAGE_BYTES, "thumbnail")
        data = await asyncio.to_thread(_preview, thumbnail, MAX_VIDEO_PREVIEW_SIDE)
    except Exception as exc:
        logger.warning("Video thumbnail unavailable: %s", type(exc).__name__)
        return None, f"No preview: {reason}, and InvokeAI's thumbnail is unavailable."
    return _jpeg_content(data), (
        f"Preview: InvokeAI's thumbnail, a single frame that does not show the motion ({reason})."
    )


async def _video_size(video_name: str) -> Optional[int]:
    try:
        response = await _request("GET", f"/api/v1/videos/i/{quote(video_name, safe='')}")
        size = response.json().get("file_size_bytes")
    except (ToolError, ValueError, AttributeError):
        return None
    return size if isinstance(size, int) else None


async def _video_result(batch_id: str, output: dict, include_media: str) -> list:
    video_name = output["video"]["video_name"]
    video_url = urljoin(INVOKEAI_BASE_URL, _file_path("videos", video_name))
    text = (
        f"Video generated successfully!\n\nBatch ID: {batch_id}\nVideo Name: {video_name}\n"
        f"Size: {output.get('width')}x{output.get('height')}, {output.get('num_frames')} frames\n\n"
        f"Video URL (internal network only, needs an InvokeAI sign-in): {video_url}"
    )
    if include_media == "none":
        return [TextContent(type="text", text=_bounded_output(text))]

    inline = include_media == "inline"
    video, size, problem = None, None, ""
    frames_possible = media.ffmpeg_path() is not None
    if frames_possible or inline:
        limit = max(MAX_IMAGE_BYTES, MAX_INLINE_BYTES) if frames_possible else MAX_INLINE_BYTES
        try:
            video = await _download(_file_path("videos", video_name), limit, "video")
            size = len(video)
        except MediaTooLarge as exc:
            size, problem = exc.size, str(exc)
        except ToolError as exc:
            problem = str(exc)
    preview, note = await _video_preview(
        video_name, video if frames_possible else None, output.get("num_frames"),
        problem or "ffmpeg is not installed",
    )
    notes = [note]
    if size is None:
        size = await _video_size(video_name)

    embedded = None
    too_large = size is not None and size > MAX_INLINE_BYTES
    if inline and video is not None and not too_large:
        embedded = EmbeddedResource(type="resource", resource=BlobResourceContents(
            uri=f"invokeai://videos/{quote(video_name, safe='')}", mimeType="video/mp4",
            blob=base64.b64encode(video).decode("ascii"),
        ))
    elif inline:
        if too_large or (video is None and "too large" in problem):
            measured = f"{size} bytes" if size is not None else "size unknown"
            notes.append(
                f"The video is too large for inline transfer ({measured}, limit INVOKEAI_MAX_INLINE_BYTES="
                f"{MAX_INLINE_BYTES}), so it was not included; resources/read has the same limit."
            )
        else:
            notes.append(f"The video was not included: {problem}")
    elif size is not None:
        notes.append(
            f"The video has {size} bytes; "
            + (f"that is over the {MAX_INLINE_BYTES}-byte limit for transfer through this server."
               if too_large else "read the linked resource to fetch it.")
        )

    content = [TextContent(type="text", text=_bounded_output("\n\n".join([text, *notes])))]
    content += [block for block in (preview, embedded) if block is not None]
    content.append(_resource_link("videos", video_name, "video/mp4", size))
    return content


def _bounded_output(text: str) -> str:
    notice = "\n\n[Output truncated to 16000 characters.]"
    if len(text) > MAX_OUTPUT_CHARS:
        return text[:MAX_OUTPUT_CHARS - len(notice)] + notice
    return text


# batch_id -> queue item id, to match denoising previews without searching the queue
_ITEM_IDS: dict[str, int] = {}


def _remember_item(batch_id: str, item_ids: Any) -> None:
    if isinstance(item_ids, list) and item_ids:
        _ITEM_IDS[batch_id] = item_ids[0]
        while len(_ITEM_IDS) > 100:
            del _ITEM_IDS[next(iter(_ITEM_IDS))]


def _queue_key(tool: str, idempotency_key: str) -> str:
    """The key as InvokeAI stores it; scoped by tool so one key cannot mix two kinds of job."""
    return f"mcp:{tool}:{idempotency_key}"


async def _queued_batch(key: str, queue_id: str = DEFAULT_QUEUE_ID) -> Optional[str]:
    """The batch InvokeAI already accepted under this key, or None.

    InvokeAI keeps the receipt in its database (7 days after it is acknowledged), so this
    survives a restart of the MCP server.
    """
    try:
        response = await _request(
            "GET", f"/api/v1/queue/{queue_id}/enqueue_batch/receipt", params={"idempotency_key": key},
        )
    except InvokeAIHTTPError as exc:
        if exc.status_code == 404:
            return None
        raise
    receipt = response.json()
    _remember_item(receipt["batch_id"], receipt.get("item_ids"))
    return receipt["batch_id"]


async def _lookup(tool: str, idempotency_key: Optional[str]) -> Optional[str]:
    """Ask before building the job: a repeat must not upload or queue anything again."""
    if not idempotency_key:
        return None
    return await _queued_batch(_queue_key(tool, idempotency_key))


async def enqueue_graph(graph: dict, tool: str, idempotency_key: Optional[str] = None,
                        queue_id: str = DEFAULT_QUEUE_ID) -> str:
    """Enqueue a graph and return its batch_id, never queuing one key twice."""
    # Without a caller's key, make one: it settles whether a lost answer had queued the job.
    idempotency_key = idempotency_key or uuid.uuid4().hex
    key = _queue_key(tool, idempotency_key)
    batch = {"batch": {"graph": graph, "runs": 1, "data": None, "idempotency_key": key}}
    try:
        response = await _request("POST", f"/api/v1/queue/{queue_id}/enqueue_batch", json=batch)
    except ToolError as exc:
        # A lost answer, or a concurrent call with the same key (HTTP 409).
        try:
            existing = await _queued_batch(key, queue_id)
        except ToolError:
            existing = None
        if existing:
            return existing
        if not isinstance(exc, InvokeAIUnavailable):
            raise
        raise InvokeAIUnavailable(
            f"{exc} It is unknown whether the job was queued, so there is no batch_id. To retry, call {tool} "
            f"again with idempotency_key=\"{idempotency_key}\" and the same arguments; that cannot queue it twice."
        ) from None
    result = response.json()
    batch_id = result["batch"]["batch_id"]
    _remember_item(batch_id, result.get("item_ids"))
    try:
        # Lets InvokeAI collect the receipt after its retention period.
        await _request(
            "POST", f"/api/v1/queue/{queue_id}/enqueue_batch/acknowledge", json={"idempotency_key": key},
        )
    except ToolError:
        logger.warning("InvokeAI did not acknowledge the enqueue receipt; idempotency keys may not work")
    return batch_id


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
            f"The job is running: call get_generation_result with batch_id=\"{exc.batch_id}\" again to wait for "
            "and fetch the result. Do not queue it again."
        ),
    )]


def _progress_context():
    """The FastMCP context when the client asked for progress (sent a progressToken), else None."""
    try:
        context = get_context()
        request = context.request_context
        meta = getattr(request, "_srctx", request).meta
    except (RuntimeError, LookupError, AttributeError, ValueError):
        return None
    if isinstance(meta, dict):
        token = meta.get("progress_token", meta.get("progressToken"))
    else:
        token = getattr(meta, "progressToken", None)
    return None if token is None else context


async def _denoising_step(batch_id: str, queue_id: str) -> str:
    """What InvokeAI is doing on this batch right now, or "" when it does not say."""
    try:
        item_id = _ITEM_IDS.get(batch_id)
        if item_id is None:
            item = await _batch_item(batch_id, queue_id)
            if item is None:
                return ""
            _remember_item(batch_id, [item.get("item_id")])
            item_id = item.get("item_id")
        previews = (await _request("GET", f"/api/v1/queue/{queue_id}/previews", timeout=5)).json()
        for preview in previews:
            if preview.get("item_id") == item_id:
                percentage = preview.get("percentage")
                done = f" {percentage:.0%}" if isinstance(percentage, (int, float)) else ""
                return f"{str(preview.get('message', ''))[:100]}{done}"
    except (ToolError, ValueError, TypeError, AttributeError):
        pass
    return ""


async def wait_for_completion(batch_id: str, queue_id: str = DEFAULT_QUEUE_ID, timeout: float | None = None) -> dict:
    """Wait for a batch to complete and return its output.

    The wait never exceeds MAX_WAIT_SECONDS. Raises GenerationPending (not an error) when it
    is used up while the batch is still queued or running; the batch keeps running in InvokeAI.
    """
    if timeout is None:
        timeout = GENERATION_TIMEOUT
    timeout = min(timeout, MAX_WAIT_SECONDS)
    loop = asyncio.get_running_loop()
    start_time = loop.time()
    context = _progress_context()
    reported = None
    unknown = f"The state of batch_id {batch_id} is unknown; do not queue it again, call get_generation_result later."

    while True:
        # A hung API must not stretch the call far beyond the wait budget.
        request_timeout = min(REQUEST_TIMEOUT, max(5.0, timeout - (loop.time() - start_time)))
        try:
            response = await _request(
                "GET", f"/api/v1/queue/{queue_id}/b/{batch_id}/status", timeout=request_timeout,
            )
        except InvokeAIUnavailable as exc:
            # A busy or restarting InvokeAI is worth waiting for within the budget.
            if loop.time() - start_time + POLL_SECONDS > timeout:
                raise InvokeAIUnavailable(f"{exc} {unknown}") from None
            await asyncio.sleep(POLL_SECONDS)
            continue
        except ToolError as exc:
            raise ToolError(f"{exc} {unknown}") from None
        status_data = response.json()

        # Check for failures
        failed_count = status_data.get("failed", 0)
        if failed_count > 0:
            reason = await _batch_failure(batch_id, queue_id)
            raise ToolError(
                f"Generation failed with {failed_count} failed item(s) in batch_id {batch_id}. "
                f"{f'InvokeAI reports {reason}. ' if reason else ''}"
                "Check the InvokeAI logs for model or GPU errors. Queue it again only after fixing the cause, "
                "with a new idempotency_key."
            )

        if status_data.get("canceled", 0) > 0:
            raise ToolError(
                f"Batch {batch_id} was canceled and will produce no output. InvokeAI also cancels "
                "running jobs when it restarts (for example after running out of memory). "
                "Queue it again only if you still want the result, with a new idempotency_key."
            )

        # Check completion
        completed = status_data.get("completed", 0)
        total = status_data.get("total", 0)

        if total == 0:
            raise ToolError(
                f"InvokeAI has no queue item for batch_id {batch_id}: the ID is wrong, the queue was cleared, or "
                "it belongs to another account. Its state is unknown; check the InvokeAI gallery before "
                "queuing the job again."
            )

        if completed == total:
            output = await _batch_output(batch_id, queue_id)
            if output is not None:
                node_id = "save_video" if output["type"] == "video_output" else "save_image"
                return {"batch_id": batch_id, "status": "completed", "result": {"outputs": {node_id: output}}}
            raise ToolError(
                f"Batch {batch_id} completed without an identifiable output; inspect the InvokeAI queue item "
                "or gallery. Do not queue it again before that."
            )

        # Out of budget: the job is still running, so say so instead of failing.
        elapsed = loop.time() - start_time
        if elapsed + POLL_SECONDS > timeout:
            raise GenerationPending(batch_id, round(elapsed), status_data)

        if context is not None and (reported is None or loop.time() - reported >= PROGRESS_SECONDS):
            reported = loop.time()
            state = "running" if status_data.get("in_progress") else "queued"
            step = await _denoising_step(batch_id, queue_id) if state == "running" else ""
            await context.report_progress(
                elapsed, timeout, f"Batch {batch_id} {state}{f': {step}' if step else ''}, waited {elapsed:.0f} s",
            )

        # Wait before checking again
        await asyncio.sleep(POLL_SECONDS)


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


async def upscale_image(image_name: str, model_key: Optional[str] = None, idempotency_key: Optional[str] = None) -> str:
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
    batch_id = await enqueue_graph(graph, "upscale_image", idempotency_key)
    completed = await wait_for_completion(batch_id)

    # Extract image name from result
    if "result" in completed and "outputs" in completed["result"]:
        outputs = completed["result"]["outputs"]
        for node_id, output in outputs.items():
            if output.get("type") == "image_output":
                return output["image"]["image_name"]

    raise ToolError("Upscaling failed: no output image found")


IncludeMedia = Annotated[Literal["preview", "inline", "none"], Field(
    description=(
        "What to attach to a finished result. preview: a small picture (for a video, frames showing the motion) "
        "and a resource link. inline: also the whole video as an embedded resource, only up to "
        f"{MAX_INLINE_BYTES} bytes - it can cost the model many tokens. none: text only."
    ),
)]


Scheduler = Literal["euler","euler_k","lms","ddim","ddpm","deis","pndm","heun","dpm_2","dpm_2_a","dpmpp_2s","dpmpp_2m","dpmpp_2m_k","dpmpp_sde","dpmpp_sde_k","unipc","lcm"]


def _view_url(image_name: str) -> str:
    return urljoin(INVOKEAI_BASE_URL, f"/api/v1/images/i/{quote(image_name, safe='')}/full")


IdempotencyKey = Annotated[Optional[str], Field(
    description=(
        "Retry key of your choice. Repeating a call with the same key queues nothing new and returns the "
        "batch already queued under it, even if other arguments differ (kept about 7 days by InvokeAI)."
    ),
    min_length=1, max_length=128, pattern=IDENTIFIER_PATTERN,
)]


async def _run_graph(graph: dict, tool: str, idempotency_key: Optional[str] = None) -> tuple[str, Optional[str]]:
    """Enqueue a graph, wait for it and return (batch_id, output image name)."""
    batch_id = await enqueue_graph(graph, tool, idempotency_key)
    logger.info(f"Enqueued batch {batch_id}, waiting for completion...")
    return await _wait_for_image(batch_id)


async def _wait_for_image(batch_id: str) -> tuple[str, str]:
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
    idempotency_key: IdempotencyKey = None,
    include_media: IncludeMedia = "preview",
) -> str | list:
    existing = await _lookup("generate_video", idempotency_key)
    if existing:
        return await _existing_video(existing, include_media)
    if (num_frames - 1) % 4:
        raise ToolError("num_frames must be 4n+1, for example 17, 33, 49, 65 or 81.")
    logger.info("Queuing a video")
    graph = await create_video_graph(
        await _resolve_image(image_path), prompt, width, height, num_frames, steps,
        random.randrange(2**32) if seed is None else seed, fps,
    )
    batch_id = await enqueue_graph(graph, "generate_video", idempotency_key)
    return (
        f"Video generation queued. It usually takes many minutes.\n\nBatch ID: {batch_id}\n\n"
        f"Call get_generation_result with batch_id=\"{batch_id}\" to check for the video. "
        "Do not queue it again."
    )


async def _existing_video(batch_id: str, include_media: str = "preview") -> str | list:
    """Answer a repeated generate_video with the state of the batch queued the first time."""
    head = f"Nothing new was queued: this idempotency_key already belongs to batch_id {batch_id}.\n\n"
    try:
        completed = await wait_for_completion(batch_id, timeout=0)
    except GenerationPending as pending:
        return head + _pending_result(pending)[0].text
    except ToolError as exc:
        return head + str(exc)
    for output in completed.get("result", {}).get("outputs", {}).values():
        if output.get("type") == "video_output":
            return [TextContent(type="text", text=head.strip()),
                    *await _video_result(batch_id, output, include_media)]
    return head + f"It has completed: call get_generation_result with batch_id=\"{batch_id}\" for the result."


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
        "img2img or upscale_image reported as still running. Pass the batch_id they returned; repeat the call while it is still pending. "
        f"One call waits at most {MAX_WAIT_SECONDS:g} s. A finished video comes with a preview picture and a "
        "resource link; see include_media."
    ),
    annotations=READ_ONLY_ANNOTATIONS,
    output_schema=None,  # no structured copy of the base64 media
)
async def get_generation_result(
    batch_id: Annotated[str, Field(description="Batch ID returned by a generation that was still running", min_length=1, max_length=128, pattern=IDENTIFIER_PATTERN)],
    wait_seconds: Annotated[int, Field(
        description=(
            f"Seconds to wait for the job to finish (0 = just check). At most {MAX_WAIT_SECONDS:g}; "
            "longer values are shortened. Call again while the job is running."
        ),
        ge=0, json_schema_extra={"maximum": int(MAX_WAIT_SECONDS)},  # advertised, clipped rather than rejected
    )] = int(MAX_WAIT_SECONDS),
    include_media: IncludeMedia = "preview",
) -> list:
    # Only the 50 newest queue items are searched for the output image, so fetch results soon after completion.
    try:
        completed = await wait_for_completion(batch_id, timeout=wait_seconds)
    except GenerationPending as pending:
        return _pending_result(pending)
    for output in completed.get("result", {}).get("outputs", {}).values():
        if output.get("type") == "video_output":
            return await _video_result(batch_id, output, include_media)
        if output.get("type") == "image_output":
            image_name = output["image"]["image_name"]
            image_url = await get_image_url(image_name)
            content = [
                TextContent(
                    type="text",
                    text=_bounded_output(
                        f"Image generated successfully!\n\nBatch ID: {batch_id}\nImage Name: {image_name}\n"
                        f"Image URL (internal network only): {image_url}\n\nYou can view the image at (internal network only): {_view_url(image_name)}"
                    ),
                ),
            ]
            if include_media != "none":
                content += [await _image_content(image_name), _resource_link("images", image_name, "image/png")]
            return content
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
    idempotency_key: IdempotencyKey = None,
) -> list[TextContent | ImageContent]:
    existing = await _lookup("generate_image", idempotency_key)
    if existing:
        return await get_generation_result(existing, int(MAX_WAIT_SECONDS))
    logger.info("Generating an image")
    graph = await create_text2img_graph(
        prompt=prompt, negative_prompt=negative_prompt, model_key=model_key,
        lora_key=lora_key, lora_weight=lora_weight, vae_key=vae_key,
        width=width, height=height, steps=steps, cfg_scale=cfg_scale,
        scheduler=scheduler, seed=seed,
    )
    try:
        batch_id, image_name = await _run_graph(graph, "generate_image", idempotency_key)
    except GenerationPending as pending:
        return _pending_result(pending)
    if image_name is None:
        raise ToolError("Image generation returned no output image; inspect the InvokeAI queue.")
    image_url = await get_image_url(image_name)
    return [
        TextContent(
            type="text",
            text=_bounded_output(
                f"Image generated successfully!\n\nBatch ID: {batch_id}\nImage Name: {image_name}\nImage URL (internal network only): {image_url}\n\n"
                f"You can view the image at (internal network only): {_view_url(image_name)}"
            ),
        ),
        await _image_content(image_name),
        _resource_link("images", image_name, "image/png"),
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
    idempotency_key: IdempotencyKey = None,
) -> list[TextContent | ImageContent]:
    existing = await _lookup("img2img", idempotency_key)
    if existing:
        return await get_generation_result(existing, int(MAX_WAIT_SECONDS))
    logger.info("Transforming an image")
    image_name = await _resolve_image(image_path)
    graph = await create_img2img_graph(
        image_name=image_name, prompt=prompt, negative_prompt=negative_prompt,
        strength=strength, model_key=model_key, lora_key=lora_key,
        lora_weight=lora_weight, vae_key=vae_key, steps=steps,
        cfg_scale=cfg_scale, scheduler=scheduler, seed=seed,
    )
    try:
        batch_id, result_name = await _run_graph(graph, "img2img", idempotency_key)
    except GenerationPending as pending:
        return _pending_result(pending)
    if result_name is None:
        raise ToolError("Image transformation returned no output image; inspect the InvokeAI queue.")
    image_url = await get_image_url(result_name)
    return [
        TextContent(
            type="text",
            text=_bounded_output(
                f"Image transformation completed!\n\nBatch ID: {batch_id}\nOriginal: {image_name}\nResult: {result_name}\n"
                f"Strength: {strength}\n\nImage URL (internal network only): {image_url}\n\nView at (internal network only): {_view_url(result_name)}"
            ),
        ),
        await _image_content(result_name),
        _resource_link("images", result_name, "image/png"),
    ]


async def upscale_image_tool(
    image_path: Annotated[str, Field(description="Path to the image file to upscale, OR image_name from a previous generation", min_length=1, max_length=4096)],
    model_key: Annotated[Optional[str], Field(description="Upscaling model key to use (optional, uses default if not specified)", min_length=1, max_length=256, pattern=IDENTIFIER_PATTERN)] = None,
    idempotency_key: IdempotencyKey = None,
) -> list[TextContent | ImageContent]:
    existing = await _lookup("upscale_image", idempotency_key)
    if existing:
        return await get_generation_result(existing, int(MAX_WAIT_SECONDS))
    logger.info("Upscaling an image")
    image_name = await _resolve_image(image_path)
    try:
        upscaled = await upscale_image(image_name, model_key, idempotency_key)
    except GenerationPending as pending:
        return _pending_result(pending)
    image_url = await get_image_url(upscaled)
    return [
        TextContent(
            type="text",
            text=_bounded_output(
                f"Image upscaled successfully!\n\nOriginal: {image_name}\nUpscaled: {upscaled}\n\n"
                f"Image URL (internal network only): {image_url}\n\nView at (internal network only): {_view_url(upscaled)}"
            ),
        ),
        await _image_content(upscaled),
        _resource_link("images", upscaled, "image/png"),
    ]


def _resource_name(name: str) -> str:
    if len(name) > 256 or not re.fullmatch(IDENTIFIER_PATTERN, name):
        raise ResourceError("Invalid file name.")
    return name


async def _resource_file(kind: str, name: str, what: str) -> bytes:
    name = _resource_name(name)
    try:
        return await _download(_file_path(kind, name), MAX_INLINE_BYTES, what)
    except MediaTooLarge as exc:
        measured = f"{exc.size} bytes" if exc.size is not None else "size unknown"
        raise ResourceError(
            f"The {what} is too large to transfer ({measured}, limit INVOKEAI_MAX_INLINE_BYTES={MAX_INLINE_BYTES})."
        ) from None
    except ToolError as exc:
        raise ResourceError(str(exc)) from None


@mcp.resource(
    "invokeai://videos/{video_name}", name="video", title="Generated Video",
    description="A finished InvokeAI video (MP4) by its Video Name.", mime_type="video/mp4",
)
async def video_resource(video_name: str) -> bytes:
    return await _resource_file("videos", video_name, "video")


@mcp.resource(
    "invokeai://images/{image_name}", name="image", title="Generated Image",
    description="A full-size InvokeAI image by its Image Name.", mime_type="image/png",
)
async def image_resource(image_name: str) -> bytes:
    return await _resource_file("images", image_name, "image")


_WAIT_NOTE = (
    f" Waits at most {MAX_WAIT_SECONDS:g} s, then returns the batch_id of the still running job for "
    "get_generation_result; do not queue it again. To retry a call safely, pass the same idempotency_key."
)

if not READ_ONLY:
    mcp.tool(
        name="generate_video", title="Generate Video",
        description="Queue a short video that animates a start image (Wan 2.2 image-to-video). Returns a batch ID at once; fetch the result later with get_generation_result. "
        "To retry a call safely, pass the same idempotency_key: it queues nothing twice and returns the batch with its state.",
        annotations=CREATE_ANNOTATIONS, output_schema=None,
    )(generate_video)
    mcp.tool(
        name="generate_image", title="Generate Image",
        description="Generate an image from a text prompt using InvokeAI (enqueues a job and creates a new image). Returns the generated image URL." + _WAIT_NOTE,
        annotations=CREATE_ANNOTATIONS, output_schema=None,
    )(generate_image)
    mcp.tool(
        name="img2img", title="Image to Image",
        description="Transform an existing image using a text prompt (image-to-image generation). Creates a new image; useful for refining, modifying, or stylizing existing images." + _WAIT_NOTE,
        annotations=CREATE_ANNOTATIONS, output_schema=None,
    )(img2img)
    mcp.tool(
        name="upscale_image", title="Upscale Image",
        description="Upscale an image to higher resolution using AI upscaling (typically 2x-4x). Creates a new image." + _WAIT_NOTE,
        annotations=CREATE_ANNOTATIONS, output_schema=None,
    )(upscale_image_tool)

def main() -> None:
    """Run the MCP server over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
