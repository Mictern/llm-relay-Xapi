import json
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib

HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}


@dataclass(frozen=True)
class ForwarderConfig:
    upstream_base_url: str
    upstream_x_api_key: str
    upstream_timeout_seconds: float
    server_host: str
    server_port: int
    source_path: Path


def _load_config(config_path: Path) -> ForwarderConfig:
    if not config_path.exists():
        raise RuntimeError(
            f"Config file not found: {config_path}. Copy config.example.toml to config.toml first."
        )

    with config_path.open("rb") as f:
        raw = tomllib.load(f)

    upstream = raw.get("upstream", {})
    server = raw.get("server", {})

    base_url = str(upstream.get("base_url", "http://7.150.8.95:28082/glm5/v1")).rstrip("/")
    x_api_key = str(upstream.get("x_api_key", "")).strip()
    timeout_seconds = float(upstream.get("timeout_seconds", 300))

    host = str(server.get("host", "127.0.0.1"))
    port_value: Any = server.get("port", 8010)
    port = int(port_value)

    if not x_api_key:
        raise RuntimeError("`upstream.x_api_key` is required in config.toml")
    if port < 1 or port > 65535:
        raise RuntimeError(f"Invalid `server.port`: {port}")

    return ForwarderConfig(
        upstream_base_url=base_url,
        upstream_x_api_key=x_api_key,
        upstream_timeout_seconds=timeout_seconds,
        server_host=host,
        server_port=port,
        source_path=config_path,
    )


def _resolve_config_path() -> Path:
    from_env = os.getenv("FORWARDER_CONFIG", "").strip()
    if from_env:
        return Path(from_env).expanduser().resolve()
    return Path(__file__).with_name("config.toml").resolve()


CONFIG = _load_config(_resolve_config_path())


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(CONFIG.upstream_timeout_seconds),
        follow_redirects=False,
        trust_env=False,
    )
    try:
        yield
    finally:
        await app.state.http_client.aclose()


app = FastAPI(title="GLM OpenAI Forwarder", version="1.1.0", lifespan=lifespan)


def _filtered_request_headers(request: Request) -> dict[str, str]:
    headers: dict[str, str] = {}
    for key, value in request.headers.items():
        if key.lower() in HOP_BY_HOP_HEADERS:
            continue
        headers[key] = value

    # Force the custom header expected by upstream service.
    headers["X-Api-Key"] = CONFIG.upstream_x_api_key
    return headers


def _filtered_response_headers(headers: httpx.Headers) -> dict[str, str]:
    filtered: dict[str, str] = {}
    for key, value in headers.items():
        if key.lower() in HOP_BY_HOP_HEADERS:
            continue
        filtered[key] = value
    return filtered


def _is_stream_request(request: Request, raw_body: bytes) -> bool:
    accept = request.headers.get("accept", "")
    if "text/event-stream" in accept:
        return True

    content_type = request.headers.get("content-type", "")
    if "application/json" not in content_type or not raw_body:
        return False

    try:
        data = json.loads(raw_body)
    except json.JSONDecodeError:
        return False

    return isinstance(data, dict) and data.get("stream") is True


async def _stream_and_close(upstream_response: httpx.Response) -> AsyncIterator[bytes]:
    try:
        async for chunk in upstream_response.aiter_raw():
            yield chunk
    finally:
        await upstream_response.aclose()


async def _forward(request: Request, upstream_path: str) -> Response:
    client: httpx.AsyncClient = request.app.state.http_client
    target_url = (
        CONFIG.upstream_base_url
        if not upstream_path
        else f"{CONFIG.upstream_base_url}/{upstream_path}"
    )

    outgoing_headers = _filtered_request_headers(request)
    body = await request.body()

    try:
        if _is_stream_request(request, body):
            upstream_request = client.build_request(
                method=request.method,
                url=target_url,
                params=request.query_params,
                headers=outgoing_headers,
                content=body,
            )
            upstream_response = await client.send(upstream_request, stream=True)
            return StreamingResponse(
                _stream_and_close(upstream_response),
                status_code=upstream_response.status_code,
                headers=_filtered_response_headers(upstream_response.headers),
                media_type=upstream_response.headers.get("content-type"),
            )

        upstream_response = await client.request(
            method=request.method,
            url=target_url,
            params=request.query_params,
            headers=outgoing_headers,
            content=body,
        )
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail=f"Upstream request failed: {exc}") from exc

    return Response(
        content=upstream_response.content,
        status_code=upstream_response.status_code,
        headers=_filtered_response_headers(upstream_response.headers),
        media_type=upstream_response.headers.get("content-type"),
    )


@app.get("/healthz")
async def healthz() -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "config_path": str(CONFIG.source_path),
            "upstream_base_url": CONFIG.upstream_base_url,
            "x_api_key_configured": bool(CONFIG.upstream_x_api_key),
        }
    )


@app.api_route(
    "/v1",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"],
)
async def proxy_v1_root(request: Request) -> Response:
    return await _forward(request, "")


@app.api_route(
    "/v1/{upstream_path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"],
)
async def proxy_v1_path(upstream_path: str, request: Request) -> Response:
    return await _forward(request, upstream_path)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host=CONFIG.server_host, port=CONFIG.server_port)
