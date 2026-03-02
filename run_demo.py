import os
import re
from collections import Counter

MODEL_NAME = os.environ.get("OPENAI_MODEL", "deepseek-v3")
API_BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://api.shubiaobiao.cn/v1")
API_KEY = os.environ.get("OPENAI_API_KEY")

if not API_KEY:
    raise RuntimeError("缺少 OPENAI_API_KEY 环境变量。")

from src.config import LLMConfig
from src.taxonomy.loader import Taxonomy
from src.prompts.msc_prompt_builder import DisciplinePromptBuilder
from src.classifier.hierarchical import HierarchicalClassifier
from src.utils.formatting import format_multiple_paths

HERE = os.path.dirname(os.path.abspath(__file__))
TAXO_PATH = os.path.join(HERE, "msc_converted.json")

if __name__ == "__main__":
    taxonomy = Taxonomy.from_json_file(TAXO_PATH)
    prompt_builder = DisciplinePromptBuilder()
    cfg = LLMConfig(
        model_name=MODEL_NAME,
        openai_api_base=API_BASE_URL,
        max_retries=3,
        temperature=0.0,
        max_choices_per_level=3
    )

    classifier = HierarchicalClassifier(taxonomy, prompt_builder, cfg)


    paper = {
        "title": "Stringy differential geometry, beyond Riemann",
        "abstract": """While the fundamental object in Riemannian geometry is a metric, closed
    string theories call for us to put a two-form gauge field and a scalar dilaton
    on an equal footing with the metric.Here we propose a novel differential
    geometry which treats the three objects in a unified manner, manifests not only
    diffeomorphism and one-form gauge symmetry but also O(D, D) T-duality, and
    enables us to rewrite the known low energy effective action of them as a single
    term.Further, we develop a corresponding vielbein formalism and gauge the
    internal symmetry which is given by a direct product of two local Lorentz
    groups, SO(1, D-1) times SO(1, D-1).We comment that the notion of cosmological
    constant naturally changes."""
    }


    def extract_multidisciplinary_and_main(raw_outputs):
        """
        从 raw_outputs 中提取：
          - Multidisciplinary 标记（Yes/No），取出现次数最多的
          - Main discipline（如果存在）
        """
        votes = []
        main_discipline = None

        for raw in raw_outputs:
            # 提取 Multidisciplinary
            m_flag = re.search(r"Multidisciplinary:\s*(Yes|No)", raw)
            if m_flag:
                votes.append(m_flag.group(1))

            # 提取 Main discipline
            m_main = re.search(r"Main discipline:\s*(\[\[.*?\]\](?:;\[.*?\])*)", raw)
            if m_main:
                main_discipline = m_main.group(1)

        multidisciplinary = Counter(votes).most_common(1)[0][0] if votes else "Unknown"
        return multidisciplinary, main_discipline


    # 使用示例
    result = classifier.classify((paper["title"], paper["abstract"]))
    print(result)
    print("Raw outputs per level:")
    for i, raw in enumerate(result.raw_outputs, start=1):
        print(f"  L{i} raw: {raw}")

    print("\nFinal paths (one per line):")
    print(format_multiple_paths(result.paths))
    print("Valid:", result.valid)

    # 提取 Multidisciplinary 和主学科
    multidisciplinary, main_discipline = extract_multidisciplinary_and_main(result.raw_outputs)
    print("Multidisciplinary:", multidisciplinary)
    if main_discipline:
        print("Main discipline:", main_discipline)



