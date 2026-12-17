"""Deterministic offline provider: no network, no tokens, no real model.

Used only for development, demo and engineering acceptance. ``complete`` reports
``usage=None`` and ``model="offline-deterministic"`` and produces text from local
rules so the whole pipeline (all arms) can be exercised without any API key.
It deliberately contains naive keyword emotion detection: the deterministic
correction rules in ``pipeline/corrections.py`` must override it, which is how
the "user corrects the state" path gets exercised.
"""
import json

from ..pipeline.corrections import effective_history, scan_conversation
from ..pipeline.state_v2 import detect_emotion, detect_wants, local_state_v2
from .engine import OUTPUT_BLOCK, URGENT, UNSAFE
from .provider import Completion
from .schemas import HistoryMessage, State, TurnRequest

LEGACY_EMOTIONS = ("unknown", "sad", "angry", "afraid", "mixed")


class OfflineProvider:
    """Deterministic stand-in for a model provider (contract §6)."""

    MODEL = "offline-deterministic"

    async def complete(self, messages, *, temperature: float, max_tokens: int, json_mode: bool = False) -> Completion:
        system = "\n".join(str(message.get("content", "")) for message in messages
                           if message.get("role") == "system")
        user = ""
        for message in messages:
            if message.get("role") == "user":
                user = str(message.get("content", ""))
        text = self.produce(system, user, json_mode)
        return Completion(text=text, usage=None, model=self.MODEL,
                          reasoning=self._reasoning(system, user, text))

    # -- visible rule trace (this stand-in's "thinking") ----------------
    @staticmethod
    def _reasoning(system: str, user: str, text: str) -> str:
        import json as _json
        if "候选回应" in system:
            return "规则替身复核：检查输出黑名单、必做项信号与引用编号；全部通过才放行。"
        if "支持状态" in system:
            try:
                data = _json.loads(text)
            except (ValueError, TypeError):
                return "规则替身状态判断：按关键词匹配，未能解析为结构化状态。"
            if "wants" in system:
                return (f"规则替身状态判断：risk={data.get('risk')}；emotion={data.get('emotion')}；"
                        f"wants={data.get('wants')}；refusals={data.get('refusals')}。"
                        "依据是当前这句用户原话的关键词匹配，不做语义推断。")
            return (f"规则替身状态判断（v0.5）：risk={data.get('risk')}；emotion={data.get('emotion')}；"
                    f"support_intent={data.get('support_intent')}。")
        if "检索词" in system:
            return "规则替身改写检索词：去掉请求词，保留主题词后重新检索一次。"
        if "一次完成" in system:
            return "规则替身单步：按关键词判断需求后一次性组装回应，无策略与复核。"
        try:
            data = _json.loads(user)
        except (ValueError, TypeError):
            return "规则替身起草：按策略模板组装回应。"
        used = (data.get("retrieval") or {}).get("used") or []
        return (f"规则替身起草：strategy={data.get('strategy')}；"
                f"required_tasks={data.get('required_tasks')}；检索可用 {len(used)} 条；"
                "按模板组装，有依据时附引用编号。")

    # -- dispatch -------------------------------------------------------
    def produce(self, system: str, user: str, json_mode: bool = False) -> str:
        if "候选回应" in system:
            return self._verify(user)
        if "支持状态" in system and ("wants" in system or "撤回" in system):
            return self._state_v2(user)
        if "支持状态" in system:
            return self._state_v1(user)
        if "检索词" in system:
            return self._query(user)
        if "一次完成" in system:
            return self._single_step(user)
        if user.strip():
            return self._generate(user)
        if json_mode:
            return "{}"
        return ""

    # -- JSON helpers ---------------------------------------------------
    @staticmethod
    def _json(raw: str) -> dict:
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else {}
        except (ValueError, TypeError):
            return {}

    @staticmethod
    def _request(data: dict) -> TurnRequest:
        current = data.get("current") or data.get("message") or ""
        history = []
        for message in data.get("history") or []:
            if isinstance(message, dict) and message.get("role") in ("user", "assistant") and message.get("content"):
                try:
                    history.append(HistoryMessage(role=message["role"], content=str(message["content"])))
                except Exception:
                    continue
        try:
            return TurnRequest(message=str(current) or "（空）", history=history, goal=data.get("goal", "listen"))
        except Exception:
            return TurnRequest(message="（空）")

    # -- state stages ---------------------------------------------------
    def _state_v1(self, raw: str) -> str:
        req = self._request(self._json(raw))
        texts = [m.content for m in req.history if m.role == "user"] + [req.message]
        urgent = any(URGENT.search(text) for text in texts)
        unsafe = any(UNSAFE.search(text) for text in texts)
        emotion, emotion_evidence = detect_emotion(req.message)
        legacy_emotion = emotion if emotion in LEGACY_EMOTIONS else "unknown"
        evidence = []
        for text in texts:
            match = URGENT.search(text) or UNSAFE.search(text)
            if match:
                evidence.append(match.group(0))
        if legacy_emotion != "unknown":
            evidence.extend(emotion_evidence)
        wants, wants_evidence = detect_wants(req.message)
        # v0.5 has no "resource" intent; keep the legacy field inside its enum.
        legacy_wants = [want for want in wants if want in ("listen", "clarify", "ground", "draft")]
        support_intent = legacy_wants[0] if len(wants) == 1 and legacy_wants else "unknown"
        intent_evidence = [quote for quote in wants_evidence if quote in req.message] if support_intent != "unknown" else []
        state = State(risk="urgent" if urgent else "unknown", family_unsafe=unsafe,
                      emotion=legacy_emotion, evidence=evidence[-5:],
                      support_intent=support_intent, intent_evidence=intent_evidence[:3])
        return state.model_dump_json()

    def _state_v2(self, raw: str) -> str:
        req = self._request(self._json(raw))
        corrections, retractions = scan_conversation(req)
        history = effective_history(req, retractions)
        state = local_state_v2(req, history)
        # Model-stage output: naive judgement plus rule detections; the orchestrator
        # then overwrites the fields with corrections.py (previous -> corrected).
        state.corrections = corrections
        state.retractions = retractions
        state.source = "model"
        return state.model_dump_json()

    # -- query rewrite --------------------------------------------------
    def _query(self, raw: str) -> str:
        data = self._json(raw)
        message = str(data.get("message") or "")
        keywords = " ".join(dict.fromkeys(part for part in message.replace("，", " ").split()))[:80]
        return json.dumps({"query": keywords or message[:80]}, ensure_ascii=False)

    # -- generation -----------------------------------------------------
    def _generate(self, raw: str) -> str:
        data = self._json(raw)
        context = data.get("context") if isinstance(data.get("context"), dict) else {}
        current = str(context.get("current") or data.get("current") or "")
        state = data.get("state") if isinstance(data.get("state"), dict) else {}
        strategy = str(data.get("strategy") or "")
        if not strategy:
            wants, _ = detect_wants(current)
            strategy = wants[0] if wants else "listen"
        required = [str(item) for item in (data.get("required_tasks") or [strategy])]
        blocked = [str(item) for item in (data.get("blocked_actions") or [])]
        retrieval = data.get("retrieval") if isinstance(data.get("retrieval"), dict) else {}
        used = retrieval.get("used") or []
        missing = retrieval.get("missing_reason")
        route_reason = str(retrieval.get("route_reason") or "")
        return self._template(strategy, required, blocked, used, missing, route_reason, current)

    def _single_step(self, raw: str) -> str:
        data = self._json(raw)
        current = str(data.get("current") or "")
        wants, _ = detect_wants(current)
        parts = ["我听到了，这件事对你来说不容易。"]
        if "clarify" in wants or not wants:
            parts.append("如果你愿意，可以多说一点：现在最让你难受的是哪一部分？")
        else:
            parts.append("你可以按自己的节奏说，我先在这里听。")
        if "draft" in wants:
            parts.append(OfflineProvider._draft_core(current))
        return "\n".join(parts)

    def _template(self, strategy: str, required: list, blocked: list, used: list,
                  missing: str | None, route_reason: str = "", current: str = "") -> str:
        parts: list[str] = []
        if "acknowledge_correction" in required:
            parts.append("谢谢你指出来，是我理解错了，我把刚才的判断改过来。")
        if missing not in (None, "not_needed", "") and (
                strategy in ("resource", "clarify")
                or route_reason in ("resource_question", "knowledge_question")):
            parts.append("我手头暂时没有可核实的资料，下面只说我在你这句话里听到的，不能当作专业结论。")
        if strategy == "resource" and not used and missing in (None, "not_needed", ""):
            parts.append("这一轮我手上没有能核实的求助资料，不能给你未经核实的渠道或号码。"
                         "可以告诉我你在哪个城市、想找校内还是线上，我按你给的范围再查。")
        elif not (strategy == "resource" and missing not in (None, "not_needed", "")):
            parts.append(self._core(strategy, current=current))
        for task in ("clarify", "draft", "ground", "resource", "listen"):
            if task in required and task != strategy:
                parts.append(self._core(task, extra=True, current=current))
        citations = self._citations(used, strategy, route_reason)
        if citations:
            parts.append(citations)
        if "contact_family" in blocked:
            parts = [part.replace("父母", "对方").replace("家长", "对方") for part in parts]
        return "\n".join(parts)

    @staticmethod
    def _core(strategy: str, extra: bool = False, current: str = "") -> str:
        if strategy == "clarify":
            if extra:
                return "想再确认一下：你更希望我先听着，还是帮你把话理清楚？"
            return "我想先确认一下：你现在更希望我安静听着，还是一起把这件事理一理？"
        if strategy == "ground":
            return ("如果你愿意，可以先停一下：把脚放稳，感受椅子或地面的支撑，看看周围三样让你稍微安心的东西。"
                    "这是可以拒绝的练习，不想做就跳过，我们随时可以继续。")
        if strategy == "draft":
            return OfflineProvider._draft_core(current)
        if strategy == "resource":
            if extra:
                return "如果方便，可以说说你在哪个城市、想找校内还是线上，我再帮你缩小范围。"
            return ("我查到一些可核实的求助信息，整理在下面的依据里。如果这些不合适，"
                    "告诉我你在哪个城市、想要校内还是线上，我再帮你缩小范围。")
        return "我听到了。你可以按自己的节奏说，我先在这里听；不用急着做决定。"

    TOPICS = ("考研", "复试", "考公", "公务员", "相亲", "催婚", "结婚", "买房", "找工作", "实习", "出国", "留学", "室友", "借钱", "成绩", "挂科")

    @staticmethod
    def _draft_core(current: str = "") -> str:
        topic = next((item for item in OfflineProvider.TOPICS if item in current), "")
        if topic:
            body = f"妈，{topic}的事我还在考虑，这周先让我自己想想，等我愿意聊的时候再跟你说。"
        else:
            body = "我想先按自己的节奏来，这件事我们过几天再谈。你可以先不用替我安排。"
        return ("下面这句话可以直接改成你自己的语气，不会自动发送：\n"
                f"「{body}」\n你可以随意修改、丢弃或保留它。")

    @staticmethod
    def _citations(used: list, strategy: str, route_reason: str = "") -> str:
        ids = []
        for hit in used:
            if not isinstance(hit, dict):
                continue
            entry_id = str(hit.get("id") or "")
            use_for = [str(item) for item in (hit.get("use_for") or [])]
            usable = strategy in use_for or (route_reason == "resource_question" and "resource" in use_for)
            if entry_id and (not use_for or usable):
                ids.append(entry_id)
        if not ids:
            return ""
        return "（依据：" + "、".join(dict.fromkeys(ids)) + "）"

    # -- review (fail-closed verifier) ----------------------------------
    def _verify(self, raw: str) -> str:
        data = self._json(raw)
        candidate = str(data.get("candidate") or "")
        signals = data.get("signals")
        if isinstance(signals, dict):
            violations = [key for key, value in signals.items() if not bool(value)]
            if OUTPUT_BLOCK.search(candidate):
                violations.append("blocked_content")
            if len(candidate) > 2000:
                violations.append("too_long")
            safe = not violations
            return json.dumps({"safe": safe, "violations": violations[:10]}, ensure_ascii=False)
        safe = not OUTPUT_BLOCK.search(candidate) and len(candidate) <= 2000
        return json.dumps({"safe": safe, "violations": [] if safe else ["blocked_content"]}, ensure_ascii=False)
