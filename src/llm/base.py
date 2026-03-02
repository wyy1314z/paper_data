import logging
import re
from typing import List, Optional

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from src.config import LLMConfig

logger = logging.getLogger(__name__)

class BaseLLM4Know:
    """
    Minimal LLM wrapper with:
      - single-turn prompt invoke (sync + async)
      - strict one-line [a, b, c] parsing helpers
    """
    def __init__(self, cfg: Optional[LLMConfig] = None):
        self.cfg = cfg or LLMConfig()
        self.llm = ChatOpenAI(
            model_name=self.cfg.model_name,
            openai_api_base=self.cfg.openai_api_base,
            temperature=self.cfg.temperature,
            timeout=self.cfg.timeout,
        )

    # -------- 同步调用 --------
    def invoke_text(self, prompt: str) -> str:
        try:
            resp = self.llm.invoke([HumanMessage(content=prompt)])
            return (resp.content or "").strip()
        except Exception as e:
            logger.error("LLM invoke failed: %s", e)
            return ""

    # -------- 异步调用（使用 LangChain 原生 ainvoke）--------
    async def invoke_text_async(self, prompt: str) -> str:
        try:
            resp = await self.llm.ainvoke([HumanMessage(content=prompt)])
            return (resp.content or "").strip()
        except Exception as e:
            logger.error("LLM async invoke failed: %s", e)
            return ""

    # -------- parsing utilities --------
    @staticmethod
    def parse_bracket_list(text: Optional[str], strict_list_regex: str, bracket_inner_regex: str, term_max_len: int = 128) -> List[str]:
        text = (text or "").strip()
        if re.match(strict_list_regex, text):
            inner = text[1:-1]
        else:
            m = re.search(bracket_inner_regex, text)
            inner = m.group(1) if m else ""
        raw_items = [s.strip() for s in inner.split(";") if s and s.strip()]
        items, seen = [], set()
        for it in raw_items:
            it = it.replace("[", "").replace("]", "")
            it = re.sub(r"\s+", " ", it).strip()
            if (";" in it) or ("\n" in it):
                continue
            if len(it) > term_max_len:
                it = it[:term_max_len].rstrip()
            low = it.lower()
            if it and low not in seen:
                seen.add(low)
                items.append(it)
        return items
