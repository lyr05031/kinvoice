"""Progress-only streaming for both protocols.

``ccare-stream-v1`` keeps the v0.5 event set; ``ccare-stream-v2`` adds ``role``
events for the pipeline. In both cases only the checked final response is sent.
"""
import asyncio
import json

import anyio
from starlette.responses import StreamingResponse

from .provider import ProviderUnavailable


class TurnStreamResponse(StreamingResponse):
    def __init__(self, responder, request, authorized, release, arm="ccare"):
        self.release = release
        self.arm = arm
        self.protocol = "ccare-stream-v1" if arm == "ccare" else "ccare-stream-v2"
        super().__init__(self.events(responder, request, authorized, self.protocol),
                         media_type="application/x-ndjson",
                         headers={"X-Accel-Buffering": "no"})

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Starlette can cancel while sending a yielded event. Explicitly close
            # the generator as well as its worker before releasing the account slot.
            with anyio.CancelScope(shield=True):
                try:
                    await self.body_iterator.aclose()
                finally:
                    self.release()

    @staticmethod
    async def events(responder, request, authorized, protocol):
        v2 = protocol == "ccare-stream-v2"
        # v1 keeps the small bounded queue; v2 emits role/stage/result events and
        # must never drop a progress event under load.
        queue = asyncio.Queue() if v2 else asyncio.Queue(maxsize=32)
        sequence = 0

        async def run():
            try:
                result = await responder(request, on_event=queue.put_nowait)
                if await authorized():
                    queue.put_nowait({"type": "result", "result": result.model_dump()})
                else:
                    queue.put_nowait({"type": "error", "code": "session_expired"})
            except ProviderUnavailable:
                queue.put_nowait({"type": "error", "code": "model_unavailable"})
            except Exception:
                # Never send upstream exception bodies or private text to the browser.
                queue.put_nowait({"type": "error", "code": "processing_failed"})
            finally:
                queue.put_nowait(None)

        worker = asyncio.create_task(run())
        try:
            event = {"type": "start", "protocol": protocol}
            while event is not None:
                sequence += 1
                yield json.dumps({"sequence": sequence, **event}, ensure_ascii=False) + "\n"
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=8)
                except TimeoutError:
                    event = {"type": "heartbeat"}
        finally:
            worker.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(worker, return_exceptions=True)
