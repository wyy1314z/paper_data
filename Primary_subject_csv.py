import os
import re
import json
import csv
import asyncio
from collections import Counter
from tqdm.asyncio import tqdm_asyncio

from src.config import LLMConfig
from src.taxonomy.loader import Taxonomy
from src.prompts.msc_prompt_builder import DisciplinePromptBuilder
from src.classifier.hierarchical_asynchronous import HierarchicalClassifier


# ================= 环境变量 =================
MODEL_NAME = os.environ.get("OPENAI_MODEL", "deepseek-v3")
API_BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://api.shubiaobiao.cn/v1")
API_KEY = os.environ.get("OPENAI_API_KEY")

if not API_KEY:
    raise RuntimeError("缺少 OPENAI_API_KEY 环境变量。")

INPUT_JSON_PATH = "introductions.json"
OUTPUT_CSV_PATH = "intro_test.csv"
TAXO_PATH = "msc_converted.json"


# ================= 工具函数 =================
def extract_multidisciplinary(raw_outputs):
    """通过投票判断 Multidisciplinary 状态"""
    votes = []
    for raw in raw_outputs:
        m = re.search(r"Multidisciplinary:\s*(Yes|No)", raw)
        if m:
            votes.append(m.group(1))
    if not votes:
        return "Unknown"
    return Counter(votes).most_common(1)[0][0]


def parse_levels(block):
    """
    修正版 parse_levels：
    输入 [[生物学];[生态学];[微生物学]] 或 [[药学];[药物化学]]
    返回 [('1','生物学'), ('2','生态学'), ('3','微生物学')]
    """
    levels = []
    # 匹配 [[…]] 内部内容
    pattern = r"\[\[(.*?)\]\]"
    matches = re.findall(pattern, block)
    for m in matches:
        # 按分号分割每级学科
        parts = [p.strip() for p in m.split(';')]
        for i, p in enumerate(parts, start=1):
            if i > 3:
                break
            # 去掉多余方括号 [ ] 并清理空格
            p_clean = p.strip('[]').strip()
            if p_clean:  # 非空才加入
                levels.append((str(i), p_clean))
    return levels





def extract_discipline_levels(raw_outputs):
    """
    修正版：每条 [[...]] 独立解析，不会拼接成混乱块。
    """
    main_levels, non_main_levels = [], []

    for raw in raw_outputs:
        m = re.search(r"Multidisciplinary:\s*(Yes|No)", raw)
        if not m or m.group(1) != "Yes":
            continue

        # 提取主学科块
        main_match = re.search(r"Main discipline:\s*(\[\[.*?\]\])", raw, re.DOTALL)
        main_blocks = re.findall(r"\[\[.*?\]\]", main_match.group(1)) if main_match else []

        # 提取全部 [[...]] 学科
        all_blocks = re.findall(r"\[\[.*?\]\]", raw)

        # 解析主学科
        for blk in main_blocks:
            main_levels.extend(parse_levels(blk))

        # 解析非主学科
        for blk in all_blocks:
            if blk not in main_blocks:
                non_main_levels.extend(parse_levels(blk))

    return main_levels, non_main_levels


def extract_main_discipline(raw_outputs):
    for raw in raw_outputs:
        m = re.search(r"Main discipline:\s*(\[\[.*?\]\](?:;\[.*?\])*)", raw, re.DOTALL)
        if m:
            return m.group(1).strip()
    return "Unknown"

def extract_raw_outputs(raw_outputs):
    if not raw_outputs:
        return ["Unknown"]
    return raw_outputs


# ================= 主逻辑 =================
async def classify_paper(classifier, paper):
    """调用分类器并解析结果"""
    title = paper.get("title", "")
    abstract = paper.get("abstract", "")
    introduction = paper.get("introduction", "")
    if not title or not abstract:
        return "Unknown", [], [], ["Unknown"]

    result = await classifier.classify_async((title, abstract, introduction))
    multi_flag = extract_multidisciplinary(result.raw_outputs)
    main_levels, non_main_levels = extract_discipline_levels(result.raw_outputs)
    main_discipline = extract_main_discipline(result.raw_outputs)
    raws = extract_raw_outputs(result.raw_outputs)
    return multi_flag, main_levels, non_main_levels, raws, main_discipline


async def main():
    taxonomy = Taxonomy.from_json_file(TAXO_PATH)
    prompt_builder = DisciplinePromptBuilder()
    cfg = LLMConfig(
        model_name=os.environ['OPENAI_MODEL'],
        openai_api_base=os.environ['OPENAI_BASE_URL'],
        max_retries=3,
        temperature=0.0,
        max_choices_per_level=3
    )
    classifier = HierarchicalClassifier(taxonomy, prompt_builder, cfg)

    with open(INPUT_JSON_PATH, "r", encoding="utf-8") as f:
        papers = [json.loads(line) for line in f]

    total = len(papers)
    multidisciplinary_count = 0
    level_counters = {
        "main": {1: Counter(), 2: Counter(), 3: Counter()},
        "non_main": {1: Counter(), 2: Counter(), 3: Counter()}
    }

    sem = asyncio.Semaphore(10)
    csv_lock = asyncio.Lock()
    processed_titles = set()
    main_discipline_counter = Counter()

    # 初始化 CSV 文件
    if not os.path.exists(OUTPUT_CSV_PATH):
        with open(OUTPUT_CSV_PATH, "w", encoding="utf-8-sig", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["title", "abstract", "introduction","journal", "field","main_discipline", "main_levels", "non_main_levels", "pdf_url","status"])
    else:
        with open(OUTPUT_CSV_PATH, "r", encoding="utf-8-sig") as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                processed_titles.add(row["title"])
        print(f"🔁 检测到已有 {len(processed_titles)} 条结果，将从未处理部分继续。")

    async def sem_classify(paper):
        async with sem:
            title = paper.get("title", "")
            if title in processed_titles:
                return None

            # classify_paper 返回多学科标志、1/2/3级主/非主学科、raw_outputs、主学科文本
            multi_flag, main_levels, non_main_levels, raws, main_discipline = await classify_paper(classifier, paper)
            abstract = paper.get("abstract", "")
            introduction = paper.get("introduction", "")
            journal = paper.get("journal", "")
            field = paper.get("field", "")
            pdf_url = paper.get("pdf_url", "")
            status = paper.get("status", "")

            # ========== 调试输出部分（保留） ==========
            print(
                f"\nTitle: {title}\n"
                f"Abstract: {abstract}\n"
                f"Introduction: {introduction}\n"
                f"Journal: {journal}\n"
                f"Field: {field}\n"
                f"Multidisciplinary: {multi_flag}\n"
                f"Main discipline (extract_main_discipline): {main_discipline}\n"
                f"Main levels (1/2/3): {main_levels}\n"
                f"Non-main levels (1/2/3): {non_main_levels}\n"
                f"Raw outputs: {raws}\n"
            )

            # ========== 保存至 CSV（加锁防止并发写入竞态）==========
            async with csv_lock:
                with open(OUTPUT_CSV_PATH, "a", encoding="utf-8-sig", newline="") as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow([
                        title,
                        abstract,
                        introduction,
                        journal,
                        field,
                        main_discipline,
                        "; ".join([f"L{lvl}:{name}" for lvl, name in main_levels]),
                        "; ".join([f"L{lvl}:{name}" for lvl, name in non_main_levels]),
                        pdf_url,
                        status
                    ])

            processed_titles.add(title)

            # ========== 更新统计 ==========
            if multi_flag == "Yes":
                # 更新 1/2/3 级统计
                for lvl, name in main_levels:
                    level_counters["main"][int(lvl)][name] += 1
                for lvl, name in non_main_levels:
                    level_counters["non_main"][int(lvl)][name] += 1

                # 更新原主学科统计
                if main_discipline != "Unknown":
                    main_discipline_counter[main_discipline] += 1
                return 1  # 表示此论文为多学科
            return 0

    # 执行异步任务
    tasks = [sem_classify(p) for p in papers if p.get("title", "") not in processed_titles]
    total_multi = 0

    for r in tqdm_asyncio.as_completed(tasks, total=len(tasks)):
        result = await r
        if result:
            total_multi += result

    # ========== 输出统计结果 ==========
    print("\n========== 统计结果 ==========")
    print(f"总论文数: {total}")
    print(f"多学科论文数: {total_multi}")
    print(f"多学科比例: {total_multi / total:.4f}\n")

    # 原主学科统计
    print("📊 Top 20 主学科统计 (extract_main_discipline):")
    for i, (discipline, count) in enumerate(main_discipline_counter.most_common(20), start=1):
        print(f"{i}. {discipline} — {count} 篇")

    # 1/2/3 级主/非主学科统计
    for category in ["main", "non_main"]:
        print(f"\n📊 Top 20 {'主学科' if category == 'main' else '非主学科'}分布（按级别）:")
        for lvl in [1, 2, 3]:
            print(f"  ▪ Level {lvl}:")
            for i, (name, count) in enumerate(level_counters[category][lvl].most_common(20), start=1):
                print(f"    {i}. {name} — {count}")

    print(f"\n📁 CSV 数据集已保存至: {OUTPUT_CSV_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
