from typing import List

def format_final_path(path: List[str]) -> str:
    inner = "; ".join(path)
    return f"[{inner}]"

def format_multiple_paths(paths: List[List[str]]) -> str:
    return "\n".join(format_final_path(p) for p in paths)