# -*- coding: utf-8 -*-
"""
eval_acc/eval.py
- 读取英文 prompt（math_prompt.txt）
- 提供评测相关函数：读取/去重、调用模型、解析 LLM 返回、写出 is_match、计算分层准确率
- 依赖 eval_acc/client.py 中的 UniChatClient
"""
from __future__ import annotations
import os
import json
import re
from typing import List, Optional, Dict, Any
from tqdm import tqdm
from .client import UniChatClient  # 确保 main.py 与 eval_acc 同级

# ============== 基础工具 ==============

def read_prompt(prompt_path: str) -> str:
    if not os.path.exists(prompt_path):
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()

def load_problem_statements_list(output_path: str) -> List[str]:
    """获取已处理列表（用于跳过重复 problem_statement）。"""
    if not os.path.exists(output_path):
        return []
    seen: List[str] = []
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                if "problem_statement" in data:
                    seen.append(data["problem_statement"])
            except json.JSONDecodeError:
                continue
    return seen

# ============== 模型调用 & 解析 ==============

def check_knowledge_match(
    data: Dict[str, Any],
    client: UniChatClient,
    *,
    provider: str,
    model: str,
    system_prompt: str,
) -> Optional[str]:
    """
    调用大模型判断题目与知识路径是否匹配。
    传入 data（包含 problem_statement/golden_answer/knowlege_paths），
    使用 system_prompt 作为 system 指令。
    返回原始字符串（由 process_llm_judge 解析）。
    """
    user_input = json.dumps(data, ensure_ascii=False)
    ans = client.chat(
        content=user_input,
        model=model,
        provider=provider,                # "openrouter" | "openai" | "deepseek"
        image_paths=None,
        system_instruction=system_prompt,
    )
    if not ans or not isinstance(ans, str):
        print("[Error] 模型返回为空或非字符串:", ans)
        return None
    return ans.strip()

def process_llm_judge(raw: str) -> Optional[Any]:
    """
    处理 LLM 返回的数据，提取并返回 results 字段。
    兼容：纯 JSON、Markdown 包裹的 JSON、尾逗号、非法转义等。
    目标输出：results（通常为 list），若不存在则返回整个 JSON 对象。
    """
    # 1) 先尝试直接解析
    try:
        obj = json.loads(raw)
        return obj.get("results", obj)
    except Exception:
        pass

    # 2) 清理再解析
    s = raw.strip()
    s = re.sub(r"^```json", "", s, flags=re.I)
    s = re.sub(r"^```", "", s)
    s = re.sub(r"```$", "", s)
    # 去掉对象/数组结尾前多余的逗号
    s = re.sub(r",\s*([\]}])", r"\1", s)
    # 修复非法转义
    s = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', s)
    s = s.strip()
    try:
        obj = json.loads(s)
        return obj.get("results", obj)
    except Exception as e:
        print("[Parse Error]", e)
        print("Raw:", raw[:500])
        return None

# ============== 主流程 ==============

def judge_classify_true_or_false(
    input_path: str,
    output_path: str,
    prompt_path: str,
    *,
    provider: str = "openrouter",
    model: str = "gpt-4o-mini",
) -> None:
    """
    从 input.jsonl 读取题目，调用模型评判，写入 output.jsonl
    写入字段：在原数据基础上新增 "is_match": <results或对象>
    """
    system_prompt = read_prompt(prompt_path)
    client = UniChatClient(default_provider=provider)

    processed = load_problem_statements_list(output_path)

    with open(input_path, "r", encoding="utf-8") as f:
        fin = f.readlines()
    with open(output_path, "a", encoding="utf-8") as fout:
        for line in tqdm(fin):
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)

            sample = {
                "problem_statement": data.get("problem_statement"),
                "golden_answer": data.get("golden_answer"),
                "knowlege_paths": data.get("knowlege_paths"),
            }

            if not sample["problem_statement"]:
                print("缺少 problem_statement，跳过")
                continue
            if sample["problem_statement"] in processed:
                print("已处理，跳过")
                continue

            raw = check_knowledge_match(
                sample, client,
                provider=provider, model=model, system_prompt=system_prompt
            )
            if raw is None:
                print("模型返回空，跳过")
                continue

            parsed = process_llm_judge(raw)
            if parsed is None:
                print("解析失败，跳过")
                continue

            out_item = {**data, "is_match": parsed}
            fout.write(json.dumps(out_item, ensure_ascii=False) + "\n")

def calculate_accuracy(path: str) -> Dict[str, Any]:
    """
    统计逐级/总体准确率。
    期望 is_match 为列表，列表元素含键 is_matchz.level1/2/3（bool/字符串均可）
    """
    count = {
        "total": 0,
        "total_true": 0,
        "total_acc": 0.0,
        "level1_total": 0, "level1_true": 0, "level1_acc": 0.0,
        "level2_total": 0, "level2_true": 0, "level2_acc": 0.0,
        "level3_total": 0, "level3_true": 0, "level3_acc": 0.0,
    }

    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line: 
                    continue
                data = json.loads(line)
                if "is_match" not in data:
                    continue

                total_true = True
                items = data["is_match"]

                # 允许 is_match 是对象（含 results）或列表，尽量兼容
                if isinstance(items, dict) and "results" in items:
                    items = items["results"]

                if not isinstance(items, list):
                    continue

                count["total"] += 1

                for i in items:
                    # 某些模型可能不返回 is_matchz，这里做健壮性判断
                    imz = (i or {}).get("is_matchz", {})
                    # 每条路径都有 1/2/3 级
                    count["level1_total"] += 1
                    count["level2_total"] += 1
                    count["level3_total"] += 1

                    def _truthy(x): 
                        return str(x).lower() == "true"

                    if "level1" in imz:
                        if _truthy(imz["level1"]):
                            count["level1_true"] += 1
                        else:
                            total_true = False
                    else:
                        total_true = False

                    if "level2" in imz:
                        if _truthy(imz["level2"]):
                            count["level2_true"] += 1
                        else:
                            total_true = False
                    else:
                        total_true = False

                    if "level3" in imz:
                        if _truthy(imz["level3"]):
                            count["level3_true"] += 1
                        else:
                            total_true = False
                    else:
                        total_true = False

                if total_true:
                    count["total_true"] += 1

        if count["total"] > 0:
            count["total_acc"] = round(count["total_true"] / count["total"], 2)
        if count["level1_total"] > 0:
            count["level1_acc"] = round(count["level1_true"] / count["level1_total"], 2)
        if count["level2_total"] > 0:
            count["level2_acc"] = round(count["level2_true"] / count["level2_total"], 2)
        if count["level3_total"] > 0:
            count["level3_acc"] = round(count["level3_true"] / count["level3_total"], 2)

    except Exception as e:
        print("出现错误：", e)
    finally:
        print(count)
        print("total_acc", count["total_acc"])
        print("level1_acc", count["level1_acc"])
        print("level2_acc", count["level2_acc"])
        print("level3_acc", count["level3_acc"])
        return count