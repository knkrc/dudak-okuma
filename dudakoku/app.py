"""The app: a local web page that opens the camera and shows what the lips say.

    python -m dudakoku.app

The page and the model run on this computer. Camera frames travel only between
the browser and this process, and the server accepts only local connections.
"""
import argparse
import asyncio
import json
import struct
import webbrowser
from pathlib import Path

from aiohttp import WSMsgType, web

from .live import Readers, Session
from .reader import ROOT, available_languages, best_device

WEB = Path(__file__).parent / "web"


def lines(path):
    path = ROOT / path
    return [x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def content():
    return {"type": "hello", "languages": available_languages(),
            "prompts": {k: lines(f"assets/{k}/prompts.txt") for k in ("tr", "en")},
            "commands": {k: lines(f"assets/{k}/commands.txt") for k in ("tr", "en")}}


def local(request):
    """Only pages served by this app may connect (blocks other web sites and DNS tricks)."""
    allowed = {f"{host}:{request.app['port']}" for host in ("127.0.0.1", "localhost")}
    origin = request.headers.get("Origin", "")
    return request.host in allowed and (not origin or origin.split("://")[-1] in allowed)


async def page(request):
    if not local(request):
        raise web.HTTPForbidden()
    return web.FileResponse(WEB / "index.html", headers={"Cache-Control": "no-store"})


async def connect(request):
    if not local(request):
        raise web.HTTPForbidden()
    socket = web.WebSocketResponse(max_msg_size=8 << 20)
    await socket.prepare(request)
    loop, outbox = asyncio.get_running_loop(), asyncio.Queue()

    def send(message):  # called from the session's threads
        loop.call_soon_threadsafe(outbox.put_nowait, message)

    async def deliver():
        while True:
            message = await outbox.get()
            if message["type"] == "crop":
                await socket.send_bytes(message["jpeg"])
            else:
                await socket.send_str(json.dumps(message, ensure_ascii=False))

    sender = asyncio.create_task(deliver())
    await socket.send_str(json.dumps(content(), ensure_ascii=False))
    session = None
    try:
        session = await asyncio.to_thread(Session, request.app["readers"], send)

        async def load():
            language = session.settings["language"]
            send({"type": "loading", "language": language})
            reader = await asyncio.to_thread(request.app["readers"].get, language)
            send({"type": "ready", "language": language, "device": reader.device.type})

        await load()
        async for message in socket:
            if message.type == WSMsgType.BINARY and len(message.data) > 8:
                session.push(struct.unpack("<d", message.data[:8])[0], message.data[8:])
            elif message.type == WSMsgType.TEXT:
                data = json.loads(message.data)
                if data["type"] == "settings":
                    session.configure(data)
                    if "language" in data:
                        await load()
                elif data["type"] == "talk":
                    session.talk(bool(data["on"]))
                elif data["type"] == "cancel":
                    session.cancel()
                    session.resampler.next = None
    except (FileNotFoundError, IndexError) as error:
        send({"type": "error", "text": "no_model" if isinstance(error, IndexError) else str(error)})
        await asyncio.sleep(0.2)
    finally:
        if session:
            session.close()
        sender.cancel()
    return socket


def build(port, device=None):
    app = web.Application()
    app["port"], app["readers"] = port, Readers(device)
    app.router.add_get("/", page)
    app.router.add_get("/live", connect)
    app.router.add_static("/web", WEB)
    return app


def main():
    parser = argparse.ArgumentParser(description="Read lips from the camera")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", help="mps, cuda or cpu (default: the fastest one)")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not available_languages():
        raise SystemExit("No model found. Run: python scripts/download_models.py")
    url = f"http://127.0.0.1:{args.port}"
    print(f"{url}  ({args.device or best_device()})  Ctrl+C to quit")

    async def opened(_):
        if not args.no_browser:
            asyncio.get_running_loop().call_later(0.5, webbrowser.open, url)

    app = build(args.port, args.device)
    app.on_startup.append(opened)
    web.run_app(app, host="127.0.0.1", port=args.port, print=None)


if __name__ == "__main__":
    main()
