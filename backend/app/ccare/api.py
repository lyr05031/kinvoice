from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
import os
import sqlite3
import time

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .config import Settings
from .agent_runtime import RUNTIME
from .engine import Engine
from .offline import OfflineProvider
from .personal import PersonalStore, install_personal
from .rehearsal import install_rehearsal
from ..pipeline.config import PipelineConfig, load_pipeline_config
from ..pipeline.kb_adapter import RetrieverAdapter, kb_stats, load_knowledge_base, load_retrieval_config
from ..pipeline.orchestrator import Orchestrator
from ..pipeline.personalization import scene_for
from .provider import ProviderUnavailable, RemoteProvider
from .schemas import Credentials, TurnRequest, TurnResponse
from .streaming import TurnStreamResponse

WEB = Path(__file__).parent / "web"
APP_VERSION = "0.8.0"


class BodyLimit:
    def __init__(self, app, limit=65536):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        chunks, size = [], 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            size += len(message.get("body", b""))
            if size > self.limit:
                return await JSONResponse({"detail": "请求过大"}, 413)(scope, receive, send)
            chunks.append(message)
            if not message.get("more_body", False):
                break

        async def replay():
            return chunks.pop(0) if chunks else await receive()

        await self.app(scope, replay, send)


class Limiter:
    """Single-process development limiter. Production needs shared storage."""
    def __init__(self):
        self.events = defaultdict(deque)

    def check(self, key, count, window):
        now = time.monotonic()
        # Bound unique keys without evicting active limits.
        for stale in [k for k, v in self.events.items() if not v or v[-1] < now - 3600]:
            del self.events[stale]
        if key not in self.events and len(self.events) >= 5000:
            raise HTTPException(429, "服务繁忙，请稍后再试")
        queue = self.events[key]
        while queue and queue[0] < now - window:
            queue.popleft()
        if len(queue) >= count:
            raise HTTPException(429, "请求过于频繁，请稍后再试")
        queue.append(now)


def create_app(config=None, provider=None, kb=None, retriever=None, pipeline_config=None):
    config = config or Settings()
    store = PersonalStore(config.auth_db, config.session_seconds)
    engine = Engine(config, provider or (RemoteProvider(config) if config.mode in ("remote", "local") else None))
    limiter, active = Limiter(), set()

    kb_cache = {"loaded": kb is not None, "kb": kb}
    pipeline_config_cache: dict[str, PipelineConfig | None] = {"value": pipeline_config}
    retriever_cache: dict[str, object | None] = {"value": retriever}

    def get_kb():
        if not kb_cache["loaded"]:
            kb_cache["kb"] = load_knowledge_base()
            kb_cache["loaded"] = True
        return kb_cache["kb"]

    def get_pipeline_config():
        if pipeline_config_cache["value"] is None:
            pipeline_config_cache["value"] = load_pipeline_config()
        return pipeline_config_cache["value"]

    def get_retriever():
        if retriever_cache["value"] is None:
            retriever_cache["value"] = RetrieverAdapter(get_kb(), load_retrieval_config())
        return retriever_cache["value"]

    def pipeline_provider():
        """A real provider if configured, otherwise the deterministic offline stand-in."""
        if provider is not None:
            return provider
        if config.mode in ("remote", "local"):
            return RemoteProvider(config)
        if config.mode in ("demo", "offline"):
            return OfflineProvider()
        return None

    def build_orchestrator():
        selected = pipeline_provider()
        if selected is None:
            return None
        return Orchestrator(config, selected, get_kb(), get_pipeline_config(), retriever=get_retriever())

    async def run_ccare(req: TurnRequest, on_event=None):
        """The ccare arm keeps the v0.5 Engine untouched (baseline for evaluation)."""
        if config.mode in ("offline", "local"):
            # Neither path leaves the machine: consent is moot, and the Engine gets
            # its remote code path via a shadow config. The response keeps an honest label.
            shadow = config.model_copy(update={"mode": "remote"})
            selected = provider or (OfflineProvider() if config.mode == "offline" else RemoteProvider(config))
            result = await Engine(shadow, selected).respond(
                req.model_copy(update={"external_consent": True}), on_event=on_event)
            if result.mode == "remote":
                label = "offline" if config.mode == "offline" else "local"
                result = result.model_copy(update={"mode": label,
                                                   "checks": list(result.checks) + [label + "_provider"]})
            return result
        return await engine.respond(req, on_event=on_event)

    async def execute(req: TurnRequest, auth, on_event=None):
        if req.arm == "ccare":
            return await run_ccare(req, on_event=on_event)
        orchestrator = build_orchestrator()
        if orchestrator is None:
            raise ProviderUnavailable("pipeline_unavailable")
        if config.mode == "remote" and not req.external_consent:
            raise ProviderUnavailable("external_consent_required")
        scene = scene_for(req.message)
        personal = await store.context(auth[0], scene) if req.arm == "both" else None
        result = await orchestrator.respond(req, on_event=on_event, personal=personal)
        if (personal is not None and result.mode not in ("safe_fallback", "safety_template")
                and not result.state.family_unsafe
                and any(check in result.checks for check in ("model_verify_passed", "rule_review_passed"))
                and await store.resolve(auth[1]) == auth[0]):
            source_ids = result.citation.cited_ids if result.citation and result.citation.ok else ()
            draft = result.personalization.get("draft", {})
            result.feedback = store.offer_feedback(
                auth, scene, source_ids=source_ids, draft_style=draft.get("selected"),
                preference=scene != "general")
        return result

    @asynccontextmanager
    async def lifespan(app):
        await store.initialize()
        yield

    app = FastAPI(title="KinVoice C-CARE 个人版", version=APP_VERSION, lifespan=lifespan,
                  docs_url=None, redoc_url=None)
    app.state.store, app.state.engine = store, engine
    app.add_middleware(BodyLimit)
    # Keep personal use on loopback, including Host/DNS rebinding protection.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and origin != str(request.base_url).rstrip("/"):
            return JSONResponse({"detail": "只接受本地同源请求"}, 403)
        response = await call_next(request)
        response.headers.update({
            "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY",
            "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        })
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        # FastAPI's default validation errors can echo passwords and conversation text.
        return JSONResponse({"detail": "输入格式或长度不符合要求"}, 422)

    @app.exception_handler(Exception)
    async def internal_error(request, exc):
        return JSONResponse({"detail": "服务暂时不可用"}, 500)

    async def identity(authorization: str | None = Header(default=None)):
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(401, "请先登录")
        token = authorization[7:]
        if not 30 <= len(token) <= 100:
            raise HTTPException(401, "登录已失效")
        uid = await store.resolve(token)
        if not uid:
            raise HTTPException(401, "登录已失效")
        return uid, token

    install_personal(app, identity, store, limiter)
    forget_rehearsal = install_rehearsal(app, identity, store, get_retriever, limiter)

    def forget_ephemeral(token, uid):
        forget_rehearsal(token, uid)
        store.forget_feedback(token)

    def auth_limit(request):
        limiter.check(("auth", request.client.host if request.client else "local"), 20, 300)

    @app.get("/ping")
    async def ping():
        entries, verified = kb_stats(get_kb())
        return {"status": "ok", "version": APP_VERSION, "mode": config.mode,
                "sansi": {"runtime": RUNTIME, "selector": "rules"},
                "progress_stream": "ccare-stream-v1",
                "progress_streams": ["ccare-stream-v1", "ccare-stream-v2"],
                "pipeline": "rag-mas-1.0",
                "kb_entries": entries,
                "kb_sources_verified": verified,
                "model": config.model if config.mode in ("remote", "local") else "",
                "turn_timeout_seconds": config.turn_timeout,
                "provider": config.provider_label if config.mode in ("remote", "local") else "",
                "provider_privacy_url": config.provider_privacy_url if config.mode == "remote" else "",
                "local_endpoint": config.api_base if config.mode == "local" else "",
                "conversation_storage": "none", "professional_review": "pending"}

    @app.post("/auth/register", status_code=201)
    async def register(req: Credentials, request: Request):
        auth_limit(request)
        try:
            uid = await store.register(req.username.lower(), req.password)
        except sqlite3.IntegrityError:
            raise HTTPException(409, "用户名不可用") from None
        return {"access_token": await store.issue(uid), "token_type": "bearer", "expires_in": config.session_seconds}

    @app.post("/auth/login")
    async def login(req: Credentials, request: Request):
        auth_limit(request)
        uid = await store.login(req.username.lower(), req.password)
        if not uid:
            raise HTTPException(401, "用户名或密码错误")
        return {"access_token": await store.issue(uid), "token_type": "bearer", "expires_in": config.session_seconds}

    @app.post("/auth/logout")
    async def logout(auth=Depends(identity)):
        await store.revoke(auth[1])
        forget_ephemeral(auth[1], auth[0])
        return {"ok": True}

    @app.delete("/account")
    async def erase_account(auth=Depends(identity)):
        await store.erase(auth[0])
        forget_ephemeral(auth[1], auth[0])
        return {"ok": True}

    @app.get("/account/export")
    async def export_account(auth=Depends(identity)):
        return {"account_id": auth[0], "conversation_storage": "none", "conversations": [],
                **await store.export_personal(auth[0]),
                "notice": "本页对话和三思练习没有写入账号数据库。导出包含个人记忆及反馈。"}

    def admit(req, auth):
        # The single-step reference arm has no policy/review; only expose it locally.
        if req.arm == "single_step" and config.mode not in ("offline", "demo"):
            raise HTTPException(403, "单步参考臂仅在本地离线或演示模式开放")
        limiter.check(("turn", auth[0]), 30, 60)
        if auth[0] in active or len(active) >= 2:
            raise HTTPException(409, "上一条请求尚未完成，请稍后再试")
        active.add(auth[0])

    @app.post("/support/stream")
    async def stream(req: TurnRequest, auth=Depends(identity)):
        admit(req, auth)

        async def authorized():
            return await store.resolve(auth[1]) == auth[0]

        async def respond(current, on_event):
            return await execute(current, auth, on_event=on_event)

        return TurnStreamResponse(respond, req, authorized, lambda: active.discard(auth[0]), arm=req.arm)

    @app.post("/support/turn")
    async def turn(req: TurnRequest, auth=Depends(identity)):
        admit(req, auth)
        try:
            result = await execute(req, auth)
            # Logout/deletion while the model is running invalidates the response.
            if await store.resolve(auth[1]) != auth[0]:
                raise HTTPException(401, "登录已失效")
            return result
        except ProviderUnavailable:
            raise HTTPException(503, "模型未启用或尚未同意外部处理；未发送对话到模型服务") from None
        finally:
            active.discard(auth[0])

    app.mount("/assets", StaticFiles(directory=WEB), name="assets")

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(WEB / "site.html")

    return app
