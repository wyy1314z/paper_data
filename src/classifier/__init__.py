from dataclasses import dataclass
from typing import List

@dataclass
class ClassificationResult:
    paths: List[List[str]]   # e.g., [[L1a, L2b, L3c], [L1a, L2d, L3e], ...]
    raw_outputs: List[str]   # 逐层原始输出（每层可能多个分支，合并为文本）
    valid: bool
