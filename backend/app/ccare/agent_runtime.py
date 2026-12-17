"""Run the rehearsal graph directly in the local application."""
from time import perf_counter
from uuid import uuid4
import logging

from fastapi import HTTPException

from .sansi import build_graph

RUNTIME = "langgraph"
logger = logging.getLogger(__name__)


async def choose(state):
    index = state["selected"]
    return {
        "next_line": state["candidates"][index],
        "selector": "rules",
        "selected": index,
        "steps": state["steps"] + ["select"],
    }


class AgentClient:
    def __init__(self, get_retriever):
        self.graph = build_graph(get_retriever, choose)

    async def invoke(self, req):
        started = perf_counter()
        try:
            result = await self.graph.ainvoke({"req": req})
        except Exception as exc:
            logger.error("Rehearsal graph failed (%s)", type(exc).__name__)
            raise HTTPException(503, "本轮演练暂时没有完成，请保留原话重试。") from None
        output = {key: result[key] for key in ("route", "partner", "coach", "boundary", "next_line")
                  if key in result}
        output["trace"] = {
            "id": uuid4().hex,
            "runtime": RUNTIME,
            "steps": result["steps"],
            "ms": round(1000 * (perf_counter() - started), 1),
            "selector": result.get("selector"),
            "candidates": len(result.get("candidates", [])),
            "selection": result.get("selected"),
        }
        return output
