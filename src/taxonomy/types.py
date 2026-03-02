from dataclasses import dataclass, field
from typing import Dict, List, Optional

@dataclass
class TaxonNode:
    name: str
    # children: list of child node names -> nested nodes
    children: Dict[str, "TaxonNode"] = field(default_factory=dict)

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def child_names(self) -> List[str]:
        return list(self.children.keys())