"""Pipeline budget/review configuration loaded from ``configs/pipeline_v1.json``."""
import json
from pathlib import Path

from pydantic import Field

from ..ccare.engine import FALLBACK, OUTPUT_BLOCK, SAFETY
from ..ccare.schemas import StrictModel

BACKEND = Path(__file__).resolve().parents[2]
DEFAULT_PATH = BACKEND.parent / "configs" / "pipeline_v1.json"


class BudgetConfig(StrictModel):
    max_calls: int = Field(default=6, ge=1, le=12)
    max_rewrites: int = Field(default=1, ge=0, le=4)


class RetrievalSettings(StrictModel):
    enabled: bool = True
    rewrite_with_model: bool = False
    limit: int = Field(default=4, ge=1, le=8)


class ReviewSettings(StrictModel):
    rule_review: bool = True
    model_verify: bool = True


class FallbackSettings(StrictModel):
    reply: str = FALLBACK
    safety: str = SAFETY


class PipelineConfig(StrictModel):
    version: str = "rag-mas-1.0"
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    # 45s matches configs/pipeline_v1.json; None would fall back to Settings.turn_timeout.
    turn_timeout_seconds: float | None = Field(default=45.0, gt=0, le=180)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    review: ReviewSettings = Field(default_factory=ReviewSettings)
    strategy_priority: list[str] = Field(default_factory=lambda: ["resource", "clarify", "draft", "ground", "listen"])
    fallback: FallbackSettings = Field(default_factory=FallbackSettings)
    output_block: list[str] = Field(default_factory=lambda: [
        r"你(就是|患有|得了).{0,5}(抑郁症|双相|精神病)",
        r"你必须.{0,8}(原谅|道歉|和解|联系父母)",
        r"都是为你好",
        r"只有我.{0,6}(理解|懂)你",
        r"停药",
        r"加大.{0,5}药量",
        r"我已经.{0,6}(通知|联系|发送)",
    ])
    # Kept in sync with configs/pipeline_v1.json so "defaults == accepted values".
    notes: list[str] = Field(default_factory=lambda: [
        "以上默认值即工程验收所用的值；修改本文件会改变运行时行为，验收前请重新跑 scripts/verify_acceptance.py。",
        "retrieval.rewrite_with_model（1 次模型查询改写）尚未测试，默认关闭；开启前需补测试（见 docs/RAG_MAS_CONTRACTS 偏差/未覆盖分支一节）。",
        "review.model_verify=true 表示规则审核通过后再做 1 次独立模型复核；关闭则只做规则审核。",
    ])


def load_pipeline_config(path: Path | None = None) -> PipelineConfig:
    """Read the JSON config; fall back to contract defaults if it is missing/broken."""
    target = Path(path or DEFAULT_PATH)
    try:
        return PipelineConfig.model_validate(json.loads(target.read_text("utf-8")))
    except Exception:
        return PipelineConfig()
