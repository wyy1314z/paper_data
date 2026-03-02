from abc import ABC, abstractmethod
from typing import List, Dict, Optional

class PromptBuilder(ABC):
    @abstractmethod
    def build_level_prompt(
        self,
        title: str,
        abstract: str,
        level_index: int,
        parent_path: List[str],
        options: List[str],
        options_exp: Dict,
        max_choices: int,
        introduction: Optional[str] = None,
    ) -> str:
        """
        构造单层选择的提示词。
        - title: 论文标题
        - abstract: 论文摘要
        - level_index: 0-based
        - parent_path: 已选路径（如 [L1, L2]）
        - options: 当前层可选标签
        - options_exp: 选项的描述/子类信息
        - max_choices: 允许返回的最大候选数（1..k）
        - introduction: 论文引言（可选）
        要求模型输出：一行方括号列表，包含 1..k 个条目。
        """
        raise NotImplementedError
