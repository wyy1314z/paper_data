Hierarchical Classifier (LangChain, multi-level, retry-safe)

A small, extensible project that classifies a problem into the MSC-style hierarchy you already have at data/math/MSC_hierarchy_mapping.json. It uses a step-wise (CoT-style) narrowing: pick Level-1, then (constrained by Level-1) pick Level-2, then Level-3, with validation against the taxonomy and up to 3 retries per level if the model outputs a label that’s not in the allowed set.

The project is designed to work with any taxonomy depth (≥1), not just three levels, and is extensible to other domains (e.g., Biology) by swapping in another JSON mapping and prompt builder.

⸻

Project layout

msc_classifier/
├── README.md
├── pyproject.toml                   # optional; you can also use requirements.txt
├── requirements.txt
├── data/
│   └── math/
│       └── MSC_hierarchy_mapping.json  # your taxonomy file (already present)
└── src/
    ├── config.py
    ├── llm/
    │   └── base.py
    ├── taxonomy/
    │   ├── types.py
    │   └── loader.py
    ├── prompts/
    │   ├── base.py
    │   └── msc_prompt_builder.py
    ├── classifier/
    │   ├── validator.py
    │   └── hierarchical_asynchronous.py
    ├── utils/
    │   └── formatting.py
    └── run_demo.py


⸻

Installation

Use one of:

pip install -r requirements.txt
# or
pip install langchain-openai langchain-core pydantic typing-extensions

Environment:

export OPENAI_API_KEY=...
# If you use a custom gateway (your code sample suggests this):
# export OPENAI_BASE_URL=https://uni-api.cstcloud.cn/v1


⸻

requirements.txt

langchain-openai>=0.2.3
langchain-core>=0.3.5
pydantic>=2.8
typing-extensions>=4.12


⸻

src/run_math_demo.py

import os
from src.config import LLMConfig
from src.taxonomy.loader import Taxonomy
from src.prompts.msc_prompt_builder import MSCPromptBuilder
from src.classifier.hierarchical_asynchronous import HierarchicalClassifier
from src.utils.formatting import format_final_path

# Ensure env vars are set:
#   OPENAI_API_KEY
# Optional:
#   OPENAI_BASE_URL  (e.g., https://uni-api.cstcloud.cn/v1)
#   OPENAI_MODEL     (e.g., deepseek-v3:671b-gw)

HERE = os.path.dirname(os.path.abspath(__file__))
TAXO_PATH = os.path.join(HERE, "..", "data", "math", "MSC_hierarchy_mapping.json")


⸻

How it works
	1.	Taxonomy loader builds a tree from your MSC_hierarchy_mapping.json. It supports arbitrarily deep nesting.
	2.	PromptBuilder (here: MSCPromptBuilder) constructs a level-specific prompt that lists only the valid options for that level. The output contract is a single-item bracket list ([choice]).
	3.	Classifier asks the model one level at a time. After each response, it parses the bracketed list, validates that the single choice is in the allowed set, and if not, retries up to 3 times.
	4.	After reaching the target depth (default = taxonomy max depth), it returns the final path, e.g., [Level-1, Level-2, Level-3].


⸻

Notes & Tips
	•	If some Level-1 names are long/similar, consider adding short codes to your JSON and print them alongside names in prompts to reduce model confusion.
	•	You can clamp temperature to 0.0 for determinism.
	•	If you want to cap the depth (e.g., only L1→L2 for certain pipelines), pass target_depth=2 to classify().
	•	If you need the model to explain its reasoning, collect it in a separate message. Keep the selection output strictly [choice] so the parser stays robust.