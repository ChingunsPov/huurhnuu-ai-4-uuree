import asyncio
import httpx
import websockets
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

# ЭНЭ МӨР ДЭЭР ӨӨРИЙНХӨӨ ЯГ ЗӨВ HUGGING FACE ХАЯГИЙГ ТАВИАРАЙ (https://-гүй)
TARGET_HOST = "chingun1-huurhnuu-ai-4-uuree.hf.space"
TARGET_HTTP = f"https://{TARGET_HOST}"
TARGET_WS = f"wss://{TARGET_HOST}"

app = FastAPI()
client = httpx.AsyncClient(base_url=TARGET_HTTP, timeout=120.0, follow_redirects=True)


@app.websocket("/ws/live")
async def proxy_ws(ws: WebSocket):
    await ws.accept()
    try:
        async with websockets.connect(
            f"{TARGET_WS}/ws/live",
            origin=TARGET_HTTP,
            ping_interval=20,
            ping_timeout=20,
        ) as upstream:

            async def client_to_upstream():
                try:
                    while True:
                        msg = await ws.receive()
                        if "text" in msg and msg["text"] is not None:
                            await upstream.send(msg["text"])
                        elif "bytes" in msg and msg["bytes"] is not None:
                            await upstream.send(msg["bytes"])
                        elif msg.get("type") == "websocket.disconnect":
                            break
                except Exception:
                    pass

            async def upstream_to_client():
                try:
                    async for data in upstream:
                        if isinstance(data, bytes):
                            await ws.send_bytes(data)
                        else:
                            await ws.send_text(data)
                except Exception:
                    pass

            await asyncio.gather(client_to_upstream(), upstream_to_client())
    except Exception:
        pass
    finally:
        try:
            await ws.close()
        except Exception:
            pass


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
async def proxy_http(path: str, request: Request):
    url = f"/{path}"
    if request.url.query:
        url += f"?{request.url.query}"

    excluded = {"host", "content-length", "transfer-encoding", "connection", "origin", "referer"}
    headers = {k: v for k, v in request.headers.items() if k.lower() not in excluded}
    headers["host"] = TARGET_HOST
    headers["origin"] = TARGET_HTTP
    headers["referer"] = f"{TARGET_HTTP}/"

    body = await request.body()
    req = client.build_request(request.method, url, headers=headers, content=body)
    resp = await client.send(req, stream=True)

    resp_headers = {
        k: v
        for k, v in resp.headers.items()
        if k.lower() not in {"content-encoding", "content-length", "transfer-encoding", "connection"}
    }
    return StreamingResponse(
        resp.aiter_bytes(),
        status_code=resp.status_code,
        headers=resp_headers,
        background=BackgroundTask(resp.aclose),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=10000)
