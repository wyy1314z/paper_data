import logging
import asyncio
from typing import List, Optional, Tuple

from src.config import LLMConfig
from src.llm.base import BaseLLM4Know
from src.taxonomy.loader import Taxonomy
from src.prompts.base import PromptBuilder
from src.classifier.validator import ChoiceValidator
from src.classifier import ClassificationResult

logger = logging.getLogger(__name__)

class HierarchicalClassifier:
    def __init__(self, taxonomy: Taxonomy, prompt_builder: PromptBuilder, cfg: Optional[LLMConfig] = None):
        self.taxonomy = taxonomy
        self.prompt_builder = prompt_builder
        self.cfg = cfg or LLMConfig()
        self.llm = BaseLLM4Know(self.cfg)

    def classify(self, question: tuple, target_depth: Optional[int] = None) -> ClassificationResult:
        """同步接口，内部调用异步 classify_async"""
        return asyncio.run(self.classify_async(question, target_depth))

    async def classify_async(self, question: tuple, target_depth: Optional[int] = None) -> ClassificationResult:
        """异步 classify 方法。question 为 (title, abstract) 或 (title, abstract, introduction)"""
        depth = target_depth or self.taxonomy.depth()
        partial_paths: List[List[str]] = [[]]
        raw_outputs: List[str] = []

        introduction = question[2] if len(question) > 2 else None

        for level_idx in range(depth):
            next_partial_paths: List[List[str]] = []
            level_branch_raws: List[str] = []

            for base_path in partial_paths:
                options = self.taxonomy.children_of(base_path)
                options_exp = {_: ','.join(self.taxonomy.children_of(base_path + [_])) for _ in options}

                if not options:
                    continue

                k = self.cfg.max_choices_per_level + level_idx
                prompt = self.prompt_builder.build_level_prompt(
                    title=question[0],
                    abstract=question[1],
                    level_index=level_idx,
                    parent_path=base_path,
                    options=options,
                    options_exp=options_exp,
                    max_choices=k,
                    introduction=introduction,
                )

                validator = ChoiceValidator(options, max_k=k)
                choices: List[str] = []
                last_raw = ""

                for attempt in range(self.cfg.max_retries + 1):
                    raw = await self.llm.invoke_text_async(prompt)
                    last_raw = raw
                    items = self.llm.parse_bracket_list(
                        raw,
                        strict_list_regex=self.cfg.strict_list_regex,
                        bracket_inner_regex=self.cfg.bracket_inner_regex,
                        term_max_len=self.cfg.term_max_len,
                    )
                    valid_items = validator.validate_many(items)
                    if valid_items:
                        choices = valid_items
                        break
                    logger.warning("Level %d attempt %d/%d: no valid items, base_path=%s",
                                   level_idx, attempt + 1, self.cfg.max_retries + 1, base_path)

                if choices:
                    level_branch_raws.append(last_raw)
                    for ch in choices:
                        next_partial_paths.append(base_path + [ch])
                else:
                    logger.warning("Level %d: all retries exhausted for base_path=%s", level_idx, base_path)

            # 收集本层所有分支的 raw 输出
            raw_outputs.extend(level_branch_raws)
            partial_paths = next_partial_paths
            if not partial_paths:
                return ClassificationResult(paths=[], raw_outputs=raw_outputs, valid=False)

        # 最后统一判断 Multidisciplinary，只输出一次
        multidisciplinary_flag = "Yes" if len(partial_paths) > 1 else "No"
        raw_outputs.append(f"Multidisciplinary: {multidisciplinary_flag}")

        return ClassificationResult(paths=partial_paths, raw_outputs=raw_outputs, valid=len(partial_paths) > 0)
