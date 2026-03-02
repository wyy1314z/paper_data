from dataclasses import dataclass
from typing import Optional
import os

@dataclass
class LLMConfig:
    model_name: str
    openai_api_base: str
    temperature: float = 0.0
    timeout: Optional[float] = None  # seconds
    max_retries: int = 3             # 每层不合法时的重试次数
    term_max_len: int = 128
    max_choices_per_level: int = 3   # 每层最多返回多少个候选（1..K）

    # Output contract
    strict_list_regex: str = r'^\[(?:[^\[\]\n,]{1,128})(?:,(?:[^\[\]\n,]{1,128}))*\]$'
    bracket_inner_regex: str = r'\[([^\[\]\n]*)\]'

    def __post_init__(self):
        if not self.model_name:
            raise ValueError("LLMConfig.model_name must not be empty")
        if not self.openai_api_base:
            raise ValueError("LLMConfig.openai_api_base must not be empty")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError(f"temperature must be in [0.0, 2.0], got {self.temperature}")
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {self.max_retries}")
        if self.max_choices_per_level < 1:
            raise ValueError(f"max_choices_per_level must be >= 1, got {self.max_choices_per_level}")
        if self.term_max_len < 1:
            raise ValueError(f"term_max_len must be >= 1, got {self.term_max_len}")
