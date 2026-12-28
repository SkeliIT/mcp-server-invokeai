"""ControlNet in generate_image and img2img, against a mocked InvokeAI."""

import asyncio
import importlib
import json
from pathlib import Path
import sys
from urllib.parse import unquote

import httpx
import pytest
from fastmcp import Client

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REFERENCE = json.loads((ROOT / "tests/data/graphs_without_controlnet.json").read_text())
PNG = __import__("base64").b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")


def _model(key, base, kind):
    return {"key": key, "hash": f"h-{key}", "name": f"Name {key}", "base": base, "type": kind}


MODELS = {m["key"]: m for m in (
    _model("xl", "sdxl", "main"), _model("sd1", "sd-1", "main"), _model("flux", "flux", "main"),
    _model("pose", "sdxl", "controlnet"), _model("depth", "sdxl", "controlnet"),
    _model("canny", "sdxl", "controlnet"), _model("old", "sd-1", "controlnet"), _model("lora", "sdxl", "lora"),
)}


class Backend:
    def __init__(self):
        self.graphs, self.uploads, self.receipts, self.pending = [], 0, {}, False

    def __call__(self, request):
        path = unquote(request.url.path)
        if path == "/openapi.json":
            return httpx.Response(200, json={"paths": {"/r": {"get": {"operationId": "get_enqueue_batch_receipt"}}}})
        if path.endswith("/enqueue_batch/receipt"):
            key = request.url.params["idempotency_key"]
            return httpx.Response(200, json=self.receipts[key]) if key in self.receipts else httpx.Response(404)
        if path.endswith("/enqueue_batch/acknowledge"):
            return httpx.Response(204)
        if path.endswith("/enqueue_batch"):
            batch = json.loads(request.content)["batch"]
            self.graphs.append(batch["graph"])
            self.receipts[batch["idempotency_key"]] = {"batch_id": "batch-1", "item_ids": [5]}
            return httpx.Response(201, json={"batch": {"batch_id": "batch-1"}, "item_ids": [5]})
        if path == "/api/v1/images/upload":
            self.uploads += 1
            return httpx.Response(201, json={"image_name": f"uploaded-{self.uploads}.png"})
        if path.startswith("/api/v2/models/i/"):
            model = MODELS.get(path.rsplit("/", 1)[1])
            return httpx.Response(200, json=model) if model else httpx.Response(404, json={"detail": "Not Found"})
        if path == "/api/v2/models/":
            return httpx.Response(200, json={"models": [MODELS["xl"]]})
        if path.endswith("/b/batch-1/status"):
            state = {"pending": 1} if self.pending else {"completed": 1}
            return httpx.Response(200, json={**state, "total": 1})
        if path.endswith("/item_ids"):
            return httpx.Response(200, json={"item_ids": [5]})
        if path.endswith("/i/5"):
            return httpx.Response(200, json={"batch_id": "batch-1", "session": {
                "graph": self.graphs[-1], "source_prepared_mapping": {"save_image": ["p"]},
                "results": {"p": {"type": "image_output", "image": {"image_name": "pic.png"}}}}})
        if path.endswith("/urls"):
            return httpx.Response(200, json={"image_url": "api/v1/images/i/pic.png/full"})
        if path.endswith("/full"):
            return httpx.Response(200, content=PNG)
        return httpx.Response(404, json={"detail": "Not Found"})


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.delenv("INVOKEAI_READ_ONLY", raising=False)
    monkeypatch.setenv("INVOKEAI_UPLOAD_ROOT", str(tmp_path / "uploads"))
    (tmp_path / "uploads").mkdir()
    mod = importlib.reload(importlib.import_module("mcp_server_invokeai.server"))
    backend = Backend()
    monkeypatch.setattr(mod, "get_client", lambda: httpx.AsyncClient(
        base_url="http://invoke.test", transport=httpx.MockTransport(backend)))
    monkeypatch.setattr(mod, "POLL_SECONDS", 0.01)
    monkeypatch.setattr(mod, "MAX_WAIT_SECONDS", 0.05)
    return mod, backend, tmp_path


TOOLS = {"generate_image": {"prompt": "egg", "model_key": "xl"},
         "img2img": {"prompt": "egg", "model_key": "xl", "image_path": "src.png"}}


def call(mod, tool, arguments):
    async def run():
        async with Client(mod.mcp) as client:
            return await client.call_tool(tool, arguments, raise_on_error=False)
    return asyncio.run(run())


def text_of(result):
    return "\n".join(block.text for block in result.content if block.type == "text")


def link(source, field, destination, target):
    return {"source": {"node_id": source, "field": field},
            "destination": {"node_id": destination, "field": target}}


@pytest.mark.parametrize("name", sorted(REFERENCE))
def test_graph_without_controlnet_is_what_it_was(server, monkeypatch, name):
    mod = server[0]

    async def info(key):
        base = "sdxl" if key.split("-")[0] == "xl" else "sd-1"
        return {"key": key, "hash": "h-" + key, "name": "n-" + key, "base": base, "type": "main"}

    monkeypatch.setattr(mod, "get_model_info", info)
    build = mod.create_text2img_graph if name.startswith("text2img") else mod.create_img2img_graph
    for extra in ({}, {"controlnets": None}, {"controlnets": []}):
        graph = asyncio.run(build(**REFERENCE[name]["kwargs"], **extra))
        assert json.dumps(graph) == json.dumps(REFERENCE[name]["graph"])


@pytest.mark.parametrize("tool", sorted(TOOLS))
@pytest.mark.parametrize("controlnets", [None, []])
def test_no_controlnet_adds_no_node_and_no_text(server, tool, controlnets):
    mod, backend, _ = server
    result = call(mod, tool, {**TOOLS[tool], "controlnets": controlnets})
    assert not result.is_error, text_of(result)
    assert not {"control_collect", "controlnet_0"} & set(backend.graphs[0]["nodes"])
    assert "control" not in {edge["destination"]["field"] for edge in backend.graphs[0]["edges"]}
    assert "ControlNet" not in text_of(result)


@pytest.mark.parametrize("tool", sorted(TOOLS))
def test_one_controlnet_with_defaults(server, tool):
    mod, backend, _ = server
    result = call(mod, tool, {**TOOLS[tool], "controlnets": [{"model_key": "pose", "image": "ref.png"}]})
    assert not result.is_error, text_of(result)
    graph = backend.graphs[0]
    assert graph["nodes"]["controlnet_0"] == {
        "type": "controlnet", "id": "controlnet_0", "control_model": MODELS["pose"], "control_weight": 1.0,
        "begin_step_percent": 0.0, "end_step_percent": 1.0, "control_mode": "balanced",
        "resize_mode": "crop_resize", "is_intermediate": True, "image": {"image_name": "ref.png"},
    }
    assert "control_preprocess_0" not in graph["nodes"]
    assert link("controlnet_0", "control", "control_collect", "item") in graph["edges"]
    assert link("control_collect", "collection", "denoise", "control") in graph["edges"]
    assert "ControlNet: Name pose (key pose, base sdxl)" in text_of(result)
    assert backend.uploads == 0
    assert [block.type for block in result.content] == ["text", "image", "resource_link"]


@pytest.mark.parametrize("preprocess, node_type", [
    ("canny", "canny_edge_detection"), ("depth", "depth_anything_depth_estimation"),
    ("openpose", "dw_openpose_detection"), ("hed", "hed_edge_detection"), ("pidi", "pidi_edge_detection"),
    ("lineart", "lineart_edge_detection"), ("lineart_anime", "lineart_anime_edge_detection"),
    ("mlsd", "mlsd_detection"), ("normal", "normal_map"), ("shuffle", "content_shuffle"),
    ("face", "mediapipe_face_detection"), ("color", "color_map"),
])
def test_every_preprocessor_feeds_its_controlnet(server, preprocess, node_type):
    mod, backend, _ = server
    result = call(mod, "generate_image", {**TOOLS["generate_image"], "controlnets": [
        {"model_key": "canny", "image": "ref.png", "preprocess": preprocess}]})
    assert not result.is_error, text_of(result)
    graph = backend.graphs[0]
    assert graph["nodes"]["control_preprocess_0"] == {
        "type": node_type, "id": "control_preprocess_0", "image": {"image_name": "ref.png"},
        "is_intermediate": True,
    }
    assert "image" not in graph["nodes"]["controlnet_0"]
    assert link("control_preprocess_0", "image", "controlnet_0", "image") in graph["edges"]


def test_the_list_of_preprocessors_is_complete(server):
    mod = server[0]
    assert len(mod.CONTROL_PREPROCESSORS) == 12


@pytest.mark.parametrize("tool", sorted(TOOLS))
def test_three_controlnets_and_one_upload_per_file(server, tool):
    mod, backend, tmp_path = server
    sketch = tmp_path / "uploads" / "sketch.png"
    sketch.write_bytes(PNG)
    result = call(mod, tool, {**TOOLS[tool], "controlnets": [
        {"model_key": "depth", "image": str(sketch), "preprocess": "depth", "weight": 0.5,
         "begin": 0.1, "end": 0.9, "control_mode": "more_control"},
        {"model_key": "canny", "image": str(sketch), "preprocess": "canny", "control_mode": "more_prompt"},
        {"model_key": "pose", "image": "pose.png"},
    ]})
    assert not result.is_error, text_of(result)
    nodes = backend.graphs[0]["nodes"]
    assert backend.uploads == 1
    assert nodes["control_preprocess_0"]["image"] == nodes["control_preprocess_1"]["image"]
    first = nodes["controlnet_0"]
    assert (first["control_weight"], first["begin_step_percent"], first["end_step_percent"],
            first["control_mode"]) == (0.5, 0.1, 0.9, "more_control")
    assert sum(1 for edge in backend.graphs[0]["edges"] if edge["destination"] ==
               {"node_id": "control_collect", "field": "item"}) == 3
    for key in ("depth", "canny", "pose"):
        assert f"ControlNet: Name {key} (key {key}, base sdxl)" in text_of(result)


def test_default_main_model_is_checked_and_used(server):
    mod, backend, _ = server
    result = call(mod, "generate_image", {"prompt": "egg", "controlnets": [{"model_key": "pose", "image": "a.png"}]})
    assert not result.is_error, text_of(result)
    assert backend.graphs[0]["nodes"]["model_loader"]["model"]["key"] == "xl"


GOOD = {"model_key": "pose", "image": "ref.png"}


@pytest.mark.parametrize("tool", sorted(TOOLS))
@pytest.mark.parametrize("controlnets, model_key, message", [
    ([{**GOOD, "model_key": "nothing"}], "xl", "not found"),
    ([{**GOOD, "model_key": "lora"}], "xl", "not controlnet"),
    ([{**GOOD, "model_key": "old"}], "xl", "is for sd-1"),
    ([GOOD], "sd1", "is for sdxl"),
    ([GOOD], "flux", "needs an sd-1, sd-2 or sdxl"),
    ([{**GOOD, "begin": 0.5, "end": 0.5}], "xl", "must be lower than end"),
    ([{**GOOD, "begin": 0.8, "end": 0.2}], "xl", "must be lower than end"),
    ([GOOD, GOOD, GOOD, GOOD], "xl", "at most 3"),
    ([{**GOOD, "weight": 2.5}], "xl", "less than or equal to 2"),
    ([{**GOOD, "control_mode": "unbalanced"}], "xl", "control_mode"),
    ([{**GOOD, "preprocess": "tile"}], "xl", "preprocess"),
    ([{**GOOD, "resize_mode": "just_resize"}], "xl", "resize_mode"),
    ([GOOD, {**GOOD, "image": "/etc/outside.png"}], "xl", "outside the allowed upload"),
])
def test_rejected_before_anything_reaches_invokeai(server, tool, controlnets, model_key, message):
    mod, backend, tmp_path = server
    source = tmp_path / "uploads" / "src.png"
    source.write_bytes(PNG)
    arguments = {**TOOLS[tool], "model_key": model_key, "controlnets": controlnets}
    if tool == "img2img":
        arguments["image_path"] = str(source)  # a real file: it must not be uploaded either
    result = call(mod, tool, arguments)
    assert result.is_error and message in text_of(result), text_of(result)
    assert backend.uploads == 0 and backend.graphs == []


@pytest.mark.parametrize("tool", sorted(TOOLS))
def test_pending_repeat_and_later_result_name_the_controlnet(server, tool):
    mod, backend, _ = server
    arguments = {**TOOLS[tool], "controlnets": [GOOD], "idempotency_key": "one"}
    line = "ControlNet: Name pose (key pose, base sdxl)"
    backend.pending = True
    assert line in text_of(call(mod, tool, arguments))
    backend.pending = False
    assert line in text_of(call(mod, tool, arguments))  # the repeat queues nothing
    assert line in text_of(call(mod, "get_generation_result", {"batch_id": "batch-1"}))
    assert len(backend.graphs) == 1
