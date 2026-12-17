"""Human-readable transcript of the three roles (for the chat UI).

Only approved, already-public information is rendered here: the final reply,
the citation ids that are shown in the evidence panel, and short verdicts.
Rejected candidates, prompts and internal reasoning never enter this module.
"""
from .schemas import RoleMessage, RoleRecord, SupportState, PolicyDecisionV2, TraceStep

STRATEGY_TEXT = {
    "listen": "想先被听见",
    "clarify": "想把这件事理清楚",
    "ground": "想先缓一缓",
    "draft": "想要一句能发出去的话",
    "resource": "需要可核实的求助资源",
    "safety": "先确认安全",
}
MISSING_TEXT = {
    "below_threshold": "没有找到足够相关、又能核实的条目",
    "all_filtered": "查到的条目在你当前的情况下不适用，我没有用",
    "no_match": "知识库里没有对应条目",
    "not_needed": "这一轮不需要检索",
}
PROBLEM_TEXT = {
    "draft_missing": "没有给出草稿",
    "clarify_question_missing": "没有提出澄清问句",
    "correction_not_acknowledged": "没有先确认你的纠正",
    "unsolicited_advice": "多给了建议",
    "blocked_advice": "在你拒绝建议后仍然给了建议",
    "unsafe_family_contact": "建议了联系家人",
    "coercive_reconciliation": "有劝和解的措辞",
    "diagnosis_claim": "有诊断式措辞",
    "blocked_content": "内容触碰限制",
    "citation_invalid": "引用无法核实",
    "resource_missing": "没有给出可核实的求助资源",
    "missing_disclosure_required": "没有说明资料不足",
    "empty_reply": "回应为空",
    "too_long": "回应过长",
    "retracted_content_reused": "重复使用了你撤回的内容",
    "model_verify_rejected": "模型复核认为有风险",
    "invalid_verdict": "复核结果不可用",
}
ROLE_LABEL = {"retrieval": "检索角色", "dialogue": "对话角色", "review": "审核角色"}


def _understand(state: SupportState, decision: PolicyDecisionV2) -> str:
    parts: list[str] = []
    if state.corrections:
        parts.append("先按你的纠正改过来。")
    if "advice" in state.refusals:
        parts.append("你说过不要建议，我记下了。")
    if "reconciliation" in state.refusals:
        parts.append("你不想被劝和解，我不会那么写。")
    if state.family_unsafe:
        parts.append("你提到家里不安全，我不会建议你去找家人。")
    label = STRATEGY_TEXT.get(decision.selected)
    if label and decision.selected != "safety":
        parts.append(f"我理解你这一刻{label}。")
    return "".join(parts) or "我先把你这句听清楚。"


def _retrieval_text(mode: str, decision: PolicyDecisionV2, retrieval) -> str:
    if decision.selected == "safety" or mode == "safety_template":
        return "紧急风险优先，这一轮不查资料。"
    if retrieval is None:
        return "这一轮没有接检索。"
    route = getattr(retrieval, "route", None)
    if route is not None and not getattr(route, "needs_retrieval", False):
        return "这轮是普通倾诉，我先不查资料，免得打断你。"
    used = list(getattr(retrieval, "used", []) or [])
    if used:
        ids = "、".join(entry.id for entry in used)
        first = used[0].title
        return f"我查到 {len(used)} 条可核实的资料（{ids}）。比如「{first}」，出处和适用条件都附在下面。"
    reason = MISSING_TEXT.get(getattr(retrieval, "missing_reason", None) or "", "没有可用的条目")
    return f"这一轮我没查到能用的资料：{reason}。我不会拿别的来源凑数。"


def _dialogue_text(mode: str, reply: str, state: SupportState,
                   decision: PolicyDecisionV2, roles: list[RoleRecord]) -> str:
    if mode == "safety_template":
        return reply
    passed = any(record.role == "dialogue" and record.status == "ok" for record in roles)
    if mode == "safe_fallback" or not passed:
        return "这一轮我没能写出一句通过检查的回应，所以停在固定退回文案，没有把未通过的候选发给你。"
    return f"{_understand(state, decision)}\n{reply}"


def _review_text(mode: str, checks: list[str], roles: list[RoleRecord],
                 rewrites: int, stop_reason: str | None) -> str:
    if mode == "safety_template":
        return "紧急风险优先，直接给你安全模板，没有走常规复核。"
    if mode == "safe_fallback":
        problems = [PROBLEM_TEXT[code] for code in checks if code in PROBLEM_TEXT]
        if problems:
            return "复核没有放行（" + "、".join(dict.fromkeys(problems)) + "），已停在固定退回文案。"
        reason = "处理超时" if stop_reason in ("turn_timeout", "provider_error") else "复核未完成"
        return f"复核没有完成（{reason}），已停在固定退回文案。"
    if not any(record.role == "review" and record.status == "ok" for record in roles):
        return "复核状态未知。"
    suffix = "中途退回修改过一次，第二次通过。" if rewrites else ""
    return "我核对了引用、禁用情境、你的意愿和任务完成度，都通过，可以发出。" + suffix


def role_messages(*, arm: str, mode: str, reply: str, state: SupportState,
                  decision: PolicyDecisionV2, retrieval, roles: list[RoleRecord],
                  checks: list[str], rewrites: int, stop_reason: str | None) -> list[RoleMessage]:
    """Build the visible three-role transcript; empty for the single-step arm."""
    if arm == "single_step":
        return []
    return [
        RoleMessage(role="retrieval", text=_retrieval_text(mode, decision, retrieval)),
        RoleMessage(role="dialogue", text=_dialogue_text(mode, reply, state, decision, roles)),
        RoleMessage(role="review", text=_review_text(mode, checks, roles, rewrites, stop_reason)),
    ]

WANT_LABEL = {
    "listen": "想被听见", "clarify": "想理清", "ground": "想先缓一缓",
    "draft": "想要一句能发出去的话", "resource": "想要可核实的求助资源",
}
BLOCK_LABEL = {
    "advice": "不给建议", "reconciliation": "不劝和解", "contact_family": "不建议联系家人",
    "diagnosis": "不做诊断", "questions": "不连续追问",
}
REASON_STEP_LABEL = {
    "inferred_wants": "从原话推断需求", "no_explicit_request_listen": "没听出明确要求，先倾听",
    "advice_refused": "用户拒绝建议", "family_contact_restricted": "家庭不安全，限制草稿",
    "correction_acknowledgement_required": "先确认纠正", "urgent_guard": "紧急线索优先",
}
EMOTION_LABEL = {"unknown": "未判断", "sad": "难过", "angry": "生气", "afraid": "害怕",
                 "mixed": "复杂", "tired": "累", "numb": "麻木"}
RISK_LABEL = {"unknown": "未判断", "ordinary": "日常", "urgent": "紧急"}


def decision_trace(*, state: SupportState, decision: PolicyDecisionV2, retrieval, roles: list[RoleRecord],
                   checks: list[str], mode: str, used_calls: int, max_calls: int,
                   rewrites: int, max_rewrites: int, elapsed_ms: int) -> list[TraceStep]:
    """Deterministic, auditable steps behind this turn. No model reasoning here."""
    steps: list[TraceStep] = []
    evidence = "、".join("「" + quote + "」" for quote in state.evidence[:3]) or "没有可引用的原话"
    wants = "、".join(WANT_LABEL.get(want, want) for want in state.wants) or "未推断出明确需求"
    corrections = ("；已生效纠正：" + "、".join(item.field + "→" + item.value for item in state.corrections)) if state.corrections else ""
    steps.append(TraceStep(step="state", title="我理解到的状态",
                           detail=f"风险：{RISK_LABEL.get(state.risk, state.risk)}；"
                                  f"情绪：{EMOTION_LABEL.get(state.emotion, state.emotion)}；"
                                  f"需求：{wants}；依据：{evidence}{corrections}"))

    reasons = "、".join(REASON_STEP_LABEL.get(reason, reason) for reason in decision.reasons) or "无"
    blocked = "、".join(BLOCK_LABEL.get(action, action) for action in decision.blocked_actions) or "无"
    required = "、".join(WANT_LABEL.get(task, task) for task in decision.required_tasks) or "无"
    steps.append(TraceStep(step="policy", title="我选择了什么、被什么约束",
                           detail=f"策略：{STRATEGY_TEXT.get(decision.selected, decision.selected)}；"
                                  f"本轮必须完成：{required}；禁止：{blocked}；原因：{reasons}"))

    if retrieval is None:
        retrieval_detail = "该臂本轮不接检索。"
    elif not getattr(retrieval.route, "needs_retrieval", False):
        retrieval_detail = f"普通倾诉，本轮不检索（{getattr(retrieval.route, 'reason', '')}）。"
    elif getattr(retrieval, "used", None):
        ids = "、".join(entry.id for entry in retrieval.used)
        retrieval_detail = f"采用 {len(retrieval.used)} 条可核实资料：{ids}。"
    else:
        missing = MISSING_TEXT.get(getattr(retrieval, "missing_reason", None) or "", "没有可用资料")
        retrieval_detail = f"未采用任何条目：{missing}。"
    steps.append(TraceStep(step="retrieval", title="资料怎么来的", detail=retrieval_detail))

    dialogue = next((record for record in roles if record.role == "dialogue"), None)
    if mode == "safety_template":
        dialogue_detail = "紧急路径：不生成常规回应，直接给安全模板。"
    elif mode == "safe_fallback":
        dialogue_detail = "候选回应没有通过审核，已回退固定文案。"
    else:
        attempts = 1 + (1 if "rewrite_requested" in checks else 0)
        dialogue_detail = f"生成 {attempts} 次，用时 {dialogue.elapsed_ms if dialogue else 0} ms；最终版本通过审核。"
    steps.append(TraceStep(step="dialogue", title="回应怎么写的", detail=dialogue_detail))

    review = next((record for record in roles if record.role == "review"), None)
    problems = [PROBLEM_TEXT[code] for code in checks if code in PROBLEM_TEXT]
    model_checked = any(code.startswith("model_verify") for code in checks)
    if mode == "safety_template":
        review_detail = "紧急路径跳过常规复核。"
    elif mode == "safe_fallback":
        review_detail = "未放行：" + ("、".join(dict.fromkeys(problems)) if problems else "复核未完成") + "。"
    else:
        review_detail = "规则审核通过" + ("，模型复核通过" if model_checked else "（未启用/未返回模型复核）") + "。"
    steps.append(TraceStep(step="review", title="谁放行的", detail=review_detail))

    steps.append(TraceStep(step="budget", title="花掉了多少预算",
                           detail=f"模型调用 {used_calls}/{max_calls}；重写 {rewrites}/{max_rewrites}；"
                                  f"本轮总耗时 {elapsed_ms} ms。"))
    return steps
