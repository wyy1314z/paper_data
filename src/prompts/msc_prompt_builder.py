from typing import List, Dict, Optional
from .base import PromptBuilder

FORMAT_RULES = (
    "Output must include three parts (ONLY output once):\n"
    " 1. Disciplines: each discipline path must be a separate ASCII one-line bracketed list: [[discipline1]; [discipline2]; ...]\n"
    "    - All items MUST come from the provided options' KEYS (discipline names), not from their VALUE descriptions.\n"
    "    - For single-discipline papers, output only one list with the main discipline.\n"
    "    - For multidisciplinary papers, output one list per clearly relevant discipline.\n"
    "    - Do NOT invent new disciplines or modify labels.\n"
    " 2. Multidisciplinary judgment:\n"
    "    - Output on a new line in format: Multidisciplinary: Yes or Multidisciplinary: No, only output once\n"
    "    - Answer 'Yes' ONLY if the paper clearly spans multiple major fields, supported by evidence in the title/abstract, "
    "and the disciplines belong to different branches of the provided academic classification.\n"
    "    - Otherwise, answer 'No'.\n"
    " 3. Main discipline (if Multidisciplinary: Yes):\n"
    "    - Output on a new line in format: Main discipline: <discipline_path>\n"
    "    - Choose the most central or primary discipline among all relevant disciplines.\n"
    "\nExample outputs:\n"
    "# Single-discipline paper\n"
    "[[劳动经济学];[劳动管理学]]\n"
    "Multidisciplinary: No\n\n"
    "# Multidisciplinary paper\n"
    "[[机械工程];[机械学];[机械原理与机构学]]\n[[数学];[代数学];[微分代数]]\n"
    "Multidisciplinary: Yes\n"
    "Main discipline: [[机械工程];[机械学];[机械原理与机构学]]\n"
    "# Multidisciplinary paper\n"
    "[[数学];[几何学];[向量和张量分析]]\n[[数学];[代数学];[微分代数]]\n"
    "Multidisciplinary: Yes\n"
    "Main discipline: [[数学];[几何学];[向量和张量分析]]\n"
)

INSTRUCTIONS = (
    "You are an expert research classifier. "
    "Your task is to determine the relevant academic discipline(s) for a given paper, "
    "and judge whether it is multidisciplinary (spanning multiple major fields).\n\n"
    "CRITICAL:\n"
    " - Output only discipline NAMES exactly as they appear in the KEYS.\n"
    " - VALUE text provides examples and must NOT be used as labels.\n"
    " - For single-discipline papers, output only one list with the main discipline.\n"
    " - For multidisciplinary papers, output one list per clearly relevant discipline.\n"
    " - If Multidisciplinary: Yes, also output the Main discipline on a new line.\n"
    "Examples:\n"
    " - Single-discipline paper: [[力学];[基础力学];[理论力学]]\nMultidisciplinary: No\n"
    " - Multidisciplinary paper: [[生物学]; [生物信息论与生物控制论]]\n[[数学];[代数学];[线性代数]]\nMultidisciplinary: Yes\nMain discipline: [[生物学]; [生物信息论与生物控制论]]\n"
    " - Incorrect (uses description text): [[AI techniques for vision tasks]]\n"
)


class DisciplinePromptBuilder(PromptBuilder):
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
        options: valid KEYS (discipline names) at this level
        options_exp: a dict mapping each KEY -> VALUE (description/hint)
        """
        level_num = level_index + 1
        parent_str = "/".join(parent_path) if parent_path else "(root)"
        final_options = {key: options_exp.get(key, "") for key in options}

        intro_block = ""
        if introduction:
            intro_block = f"Introduction:\n{introduction}\n\n"

        return (
            f"{INSTRUCTIONS}\n"
            f"Task: Select up to {max_choices} Level-{level_num} discipline labels for the paper under parent path: {parent_str}.\n"
            f"Paper title:\n{title}\n\n"
            f"Abstract:\n{abstract}\n\n"
            f"{intro_block}"
            f"Valid discipline options (choose 1..{max_choices}):\n{final_options}\n\n"
            f"K = {max_choices}. {FORMAT_RULES}"
        )

