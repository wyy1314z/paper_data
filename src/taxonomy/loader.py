import json
import logging
import os
from typing import Dict, List, Optional

from .types import TaxonNode

logger = logging.getLogger(__name__)

class Taxonomy:
    """
    A generic N-level taxonomy.

    Input JSON format (example from MSC-like file):
    {
      "L1 name A": {
          "L2 name a1": ["L3 leaf a1-1", "L3 leaf a1-2", ...],
          "L2 name a2": ["L3 leaf a2-1", ...]
      },
      "L1 name B": { ... }
    }

    This loader also supports deeper trees if values are nested dicts instead of lists.
    """
    def __init__(self, root: Dict[str, TaxonNode]):
        self.root = root

    @classmethod
    def from_json_file(cls, path: str) -> "Taxonomy":
        if not os.path.exists(path):
            raise FileNotFoundError(f"Taxonomy file not found: {path}")
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in taxonomy file {path}: {e}") from e

        if not isinstance(data, dict):
            raise ValueError(f"Taxonomy JSON root must be a dict, got {type(data).__name__}")

        root: Dict[str, TaxonNode] = {}
        for l1_name, l2_obj in data.items():
            root[l1_name] = cls._build_tree(l1_name, l2_obj)
        logger.info("Loaded taxonomy with %d L1 categories from %s", len(root), path)
        return cls(root)

    @classmethod
    def _build_tree(cls, name: str, obj) -> TaxonNode:
        node = TaxonNode(name=name)
        # If obj is a list -> leaf-level list of strings
        if isinstance(obj, list):
            # children as terminal leaves (no deeper levels)
            for leaf_name in obj:
                node.children[leaf_name] = TaxonNode(name=leaf_name)
            return node
        # If obj is a dict -> deeper levels
        if isinstance(obj, dict):
            for child_name, child_obj in obj.items():
                node.children[child_name] = cls._build_tree(child_name, child_obj)
            return node
        # Otherwise, treat as leaf (string)
        return node

    # -------- navigation helpers --------
    def level1_options(self) -> List[str]:
        return list(self.root.keys())

    def children_of(self, path: List[str]) -> List[str]:
        """Return child names of the node at given path.
        path: [L1, L2, ..., Lk]
        """
        if not path:
            return self.level1_options()
        node = self._find_node(path)
        return node.child_names() if node else []

    def _find_node(self, path: List[str]) -> Optional[TaxonNode]:
        if not path:
            # virtual root
            return TaxonNode(name="__ROOT__", children=self.root)
        cur_children = self.root
        cur_node = None
        for name in path:
            cur_node = cur_children.get(name)
            if cur_node is None:
                return None
            cur_children = cur_node.children
        return cur_node

    def is_valid_choice(self, path: List[str], choice: str) -> bool:
        return choice in set(self.children_of(path))

    def depth(self) -> int:
        # Approximate max depth by DFS
        def _depth(node: TaxonNode) -> int:
            if node.is_leaf:
                return 1
            return 1 + max((_depth(c) for c in node.children.values()), default=0)
        return max((_depth(n) for n in self.root.values()), default=0)
