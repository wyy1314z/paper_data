import argparse
import logging
import os

import pandas as pd
import json
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# === 要提取的字段 ===
COLUMNS_TO_EXTRACT = [
    "title",
    "abstract",
    "primary_location.source.display_name",
    "topics.field.display_name",
    "best_oa_location.pdf_url",
    "primary_location.pdf_url",
    "best_oa_location.landing_page_url",
    "publication_year"
]

# === 工具函数 ===
def safe_str(x):
    """安全转换为字符串"""
    if isinstance(x, str):
        return x.strip()
    elif pd.isna(x):
        return ""
    else:
        return str(x).strip()

def fetch_pdf_from_landing(landing_url):
    """尝试从 landing_page_url 页面中抓取 .pdf 链接"""
    if not landing_url:
        return ""
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(landing_url, headers=headers, timeout=8)
        if resp.status_code != 200:
            return ""
        soup = BeautifulSoup(resp.text, "html.parser")

        # 查找直接的 PDF 链接
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if ".pdf" in href.lower():
                return urljoin(landing_url, href)

        # 某些网站的 PDF 链接藏在 meta/script 里
        for tag in soup.find_all(["meta", "script"]):
            content = tag.get("content") or str(tag)
            if ".pdf" in content.lower():
                start = content.lower().find("http")
                end = content.lower().find(".pdf") + 4
                if start != -1:
                    return content[start:end]
    except Exception as e:
        logger.warning("Failed to fetch PDF from landing page %s: %s", landing_url, e)
        return ""
    return ""

# === 主流程 ===
def extract_paper_info(input_csv, output_json, max_workers=50):
    logger.info("Reading CSV file: %s", input_csv)
    df = pd.read_csv(input_csv, usecols=COLUMNS_TO_EXTRACT, dtype=str)

    # 重命名列
    df.rename(columns={
        "primary_location.source.display_name": "journal",
        "topics.field.display_name": "field",
        "best_oa_location.pdf_url": "pdf_best",
        "primary_location.pdf_url": "pdf_primary",
        "best_oa_location.landing_page_url": "landing_url",
        "publication_year": "year"
    }, inplace=True)

    # 删除摘要或标题为空的行
    df = df.dropna(subset=["abstract", "title"])
    df = df[df["abstract"].str.strip() != ""]
    df = df[df["title"].str.strip() != ""]

    logger.info("Loaded %d valid records, starting PDF link extraction...", len(df))

    results = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {}

        for idx, row in df.iterrows():
            title = safe_str(row["title"])
            abstract = safe_str(row["abstract"])
            journal = safe_str(row.get("journal", ""))
            field = safe_str(row.get("field", ""))
            year = safe_str(row.get("year", ""))
            # 优先已有 PDF 链接
            pdf_url = safe_str(row.get("pdf_best")) or safe_str(row.get("pdf_primary"))
            landing_url = safe_str(row.get("landing_url"))

            # 如果没有 pdf_url，则提交抓取任务
            if not pdf_url and landing_url:
                future = executor.submit(fetch_pdf_from_landing, landing_url)
                future_to_index[future] = (idx, title, abstract, journal, field, year, landing_url)
            else:
                results.append({
                    "title": title,
                    "abstract": abstract,
                    "journal": journal,
                    "field": field,
                    "year": year,
                    "pdf_url": pdf_url
                })

        # 处理异步任务
        for future in tqdm(as_completed(future_to_index), total=len(future_to_index), desc="Fetching PDFs"):
            idx, title, abstract, journal, field, year, landing_url = future_to_index[future]
            pdf_url = ""
            try:
                pdf_url = future.result()
            except Exception as e:
                logger.warning("PDF fetch future failed for %s: %s", landing_url, e)
                pdf_url = ""
            results.append({
                "title": title,
                "abstract": abstract,
                "journal": journal,
                "field": field,
                "year": year,
                "pdf_url": pdf_url
            })

    # 写出 JSON 文件
    with open(output_json, "w", encoding="utf-8") as f:
        for record in results:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info("Extraction complete: %d records written to %s", len(results), output_json)

# === 程序入口 ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract paper info from CSV")
    parser.add_argument("--input", default="nature_2025.csv", help="Input CSV path")
    parser.add_argument("--output", default="nature_extracted.json", help="Output JSON path")
    parser.add_argument("--max-workers", type=int, default=50, help="Thread pool size")
    args = parser.parse_args()

    extract_paper_info(args.input, args.output, max_workers=args.max_workers)
