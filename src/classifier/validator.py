from typing import List

class ChoiceValidator:
    def __init__(self, allowed: List[str], max_k: int = 1):
        self.allowed = set(allowed)
        self.max_k = max_k

    def validate_one(self, choice: str) -> bool:
        return choice in self.allowed

    def validate_many(self, choices: List[str]) -> List[str]:
        """按顺序过滤到合法、去重且数量<=max_k 的候选列表。"""
        seen, out = set(), []
        for ch in choices:
            if ch in self.allowed and ch not in seen:
                out.append(ch); seen.add(ch)
                if len(out) >= self.max_k:
                    break
        return out