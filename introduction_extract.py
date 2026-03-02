import pdfplumber
import requests
from io import BytesIO
import re
import json
import os
from urllib.parse import urljoin
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import logging
from typing import List, Dict, Any
import threading
import time
import random

# === 配置（保持不变或按需修改）===
MODEL_NAME = os.environ.get("OPENAI_MODEL", "deepseek-v3")
API_BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://api.shubiaobiao.cn/v1")
API_KEY = os.environ.get("OPENAI_API_KEY")

if not API_KEY:
    raise RuntimeError("缺少 OPENAI_API_KEY 环境变量。")
# 并发参数（按你指定）
DOWNLOAD_WORKERS = 8
MODEL_WORKERS = 20

# 输入/输出
INPUT_JSON = "nature25_extracted_wide.json"           # json lines 输入
OUTPUT_JSON = "nature25_wide_introductions.json"   # json lines 输出（断点续跑文件）

# 控制台打印长度限制
PRINT_PREVIEW_CHARS = 1000

# 日志配置
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# 写入锁与已处理集合锁
write_lock = threading.Lock()
processed_lock = threading.Lock()

def http_request_with_retry(
        method,
        url,
        max_retries=5,
        backoff_factor=1.5,
        **kwargs
):
    """
    通用 HTTP 重试机制（指数退避）
    method: requests.get 或 requests.post
    """
    for attempt in range(1, max_retries + 1):
        try:
            response = method(url, **kwargs)

            # 服务器错误 或 429（限流）→ 重试
            if response.status_code >= 500 or response.status_code == 429:
                raise requests.RequestException(
                    f"Server error {response.status_code}"
                )

            return response  # 成功

        except Exception as e:
            if attempt >= max_retries:
                logger.error(f"❌ 请求失败且达到最大重试次数: {url} - {e}")
                return None

            sleep_time = min(backoff_factor ** attempt, 60.0) + random.uniform(0, 0.5)
            logger.warning(
                f"⚠️ 第 {attempt} 次请求失败，将在 {sleep_time:.2f}s 后重试: {url} ({e})"
            )
            time.sleep(sleep_time)

    return None

# ========== 断点续跑相关 ==========
def load_processed(output_file: str) -> set:
    """读取已存在的输出文件，收集已处理的 pdf_url"""
    processed = set()
    if os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                pdf_url = obj.get("pdf_url") or obj.get("original_pdf_url") or obj.get("input_pdf_url")
                # 优先使用 pdf_url 字段，如果不同格式则尝试其它键
                if pdf_url:
                    processed.add(pdf_url)
    return processed

def save_result_atomic(result_obj: Dict[str, Any], output_file: str):
    """线程安全地将单条结果 append 到 output_file，并 fsync 强制落盘"""
    with write_lock:
        with open(output_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(result_obj, ensure_ascii=False) + "\n")
            f.flush()
            try:
                os.fsync(f.fileno())
            except Exception:
                # 在某些环境下 fsync 可能不被允许，忽略但记录
                logger.warning("fsync failed (ignored) -- data may not be persisted to disk")


# ====== 辅助函数（与你原逻辑保持兼容） ======
def get_real_pdf_url(article_url: str) -> str:
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        if not article_url.endswith('.pdf'):
            response = http_request_with_retry(
                requests.get, article_url,
                headers=headers, timeout=20
            )
            if response is None:
                return article_url

            if 'application/pdf' in response.headers.get('content-type', '').lower():
                return article_url

            from bs4 import BeautifulSoup
            soup = BeautifulSoup(response.text, 'html.parser')
            meta_pdf = soup.find('meta', attrs={'name': 'citation_pdf_url'})
            if meta_pdf and meta_pdf.get('content'):
                return meta_pdf['content']

            pdf_link = soup.find('a', href=re.compile(r'\.pdf(\?.*)?$'))
            if pdf_link and pdf_link.get('href'):
                return urljoin(article_url, pdf_link['href'])

        return article_url
    except Exception as e:
        logger.warning(f"解析 PDF URL 失败 ({article_url}): {e}")
        return article_url


def extract_full_text_from_pdf(pdf_url: str) -> str:
    try:
        logger.info(f"📥 正在下载 PDF: {pdf_url}")
        response = http_request_with_retry(
            requests.get, pdf_url,
            headers={'User-Agent': 'Mozilla/5.0'}, timeout=30
        )
        if response is None:
            logger.error(f"PDF 下载失败（重试后仍失败）: {pdf_url}")
            return None

        pdf_file = BytesIO(response.content)
        full_text = ""

        with pdfplumber.open(pdf_file) as pdf:
            for page_num, page in enumerate(pdf.pages[:4]):  # 只取前4页（引言通常在前面）
                if page_num == 0 and len(getattr(page, "chars", [])) < 100:
                    continue

                width = page.width
                height = page.height
                body_top = 80
                body_bottom = height - 80
                mid_gap = 20
                left_col_right = (width - mid_gap) / 2
                right_col_left = (width + mid_gap) / 2

                left_bbox = (0, body_top, left_col_right, body_bottom)
                left_crop = page.crop(left_bbox)
                left_text = left_crop.extract_text(x_tolerance=1, y_tolerance=2) or ""

                right_bbox = (right_col_left, body_top, width, body_bottom)
                right_crop = page.crop(right_bbox)
                right_text = right_crop.extract_text(x_tolerance=1, y_tolerance=2) or ""

                page_text = left_text + "\n\n" + right_text
                if page_text.strip():
                    full_text += page_text + "\n\n"

        lines = full_text.split('\n')
        clean_lines = []
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            if (len(stripped) < 15 or
                    re.match(r'^\d+$', stripped) or
                    'doi.org' in stripped or
                    re.search(r'(University|Department|Accepted|Received|e\.?mail|&|,\s*[A-Z]\.)', stripped,
                              re.IGNORECASE)):
                continue
            clean_lines.append(stripped)

        return "\n".join(clean_lines).strip()[:30000]

    except Exception as e:
        logger.error(f"PDF 提取失败 ({pdf_url}): {e}")
        return None


def extract_introduction_with_deepseek(text: str) -> str:
    """调用 DeepSeek-V3 提取引言"""
    if not text:
        return None

    prompt = f"""
你是一名熟悉 Nature 主刊及其子刊结构的论文结构分析器。输入文本来自 pdfplumber 抽取的 PDF 内容，包含行断裂与不规则排版。你的任务是严格按照规则，从中基于语义与结构位置精确提取论文的引言（Introduction）部分，而非依赖加粗或字号等样式线索。

核心结构知识（必须遵守）
1) Nature 主刊及多数子刊通常没有显式小节标题“Introduction”。
2) 引言的位置定义：摘要（Abstract）结束之后，到第一个明确的小节标题之前的全部连续段落。
3) 如存在显式“Introduction”标题，则以该标题为起点，在下一个小节标题前结束。

章节的语义判定与边界识别（不使用加粗/字号作决定性依据）
4) 摘要识别（语义）：
   - 起点关键词（大小写忽略）：Abstract、ABSTRACT、Summary。
   - 摘要文本特征：高度概括、少引文回顾、少方法细节，常出现目的/结论型句式。
   - 摘要结束：摘要标记后，直到出现首个非摘要风格的正文段落为止。
5) 引言语义特征（满足其一或多项）：
   - 提供研究背景与动机，回顾相关工作与知识缺口（gap）。
   - 引出研究问题与重要性，提出研究目标与总体贡献。
   - 常以“Here we (show/report/demonstrate/introduce/present) ...”过渡到工作概述；该类句子通常属于引言末段，应计入引言，除非已进入明确的小节标题之后。
6) 非引言/后续小节的语义特征（出现即触发引言结束）：
   - 结果/主体：Results、Main、Results and Discussion、Findings 等。
   - 方法：Methods、Materials and Methods、Method、Experimental、Experimental Procedures。
   - 讨论/结论：Discussion、Conclusion、Conclusions。
   - 其它常见小节：Data availability、Code availability、Acknowledgements、Author contributions、Competing interests、References、Supplementary、Extended Data、Appendix。
   - 标题语义模式：短语化、名词化、无连续长句；独立成行或与上下文语义断裂。
   - 若无明确标题，但段落以大量具体实验步骤、试剂配比、样本量与统计检验细节（n=、p<、试剂名、温度/时间/浓度）起始，可视为方法学段落，标记为引言结束。
7) 若无法可靠识别标题，使用语义优先策略：
   - 从摘要后连续收集背景/综述/问题陈述/研究目标类段落。
   - 一旦出现连续的结果陈述（大量定量结果、图表指代如“Fig. 1a, Extended Data Fig. 2, Table 1”在正文句中频繁出现）或方法细节，即判定为后续小节并结束引言。

图片与表格图注处理（图注可能插入引言中间）
8) 图注/表注判定（出现其一即可认定为图注/表注，并从引言中剔除）：
   - 开头模式（大小写忽略，允许编号与连字符）：Fig., Figure, Extended Data Fig(ure), Supplementary Fig(ure), Table, Extended Data Table, 图, 表。
   - 典型格式：如“Figure 1 | …”“Fig. 2: …”“Extended Data Fig. 3 …”“Table 1 …”。
   - 内容特征：包含多个面板指代（a, b, c, …）、比例尺与误差描述（Scale bar…, Error bars indicate…, mean ± s.e.m.）、大量图内标注说明（Left/Right/Top panel…）。
   - 引用密集且指向图面板（Fig. 1a、b；Fig. S1；Extended Data Fig. 2c）。
9) 图注/表注剔除规则：
   - 若图注独立成段，整段删除。
   - 若图注被插入引言段落中部，删除图注片段并将剩余正文两侧自然拼接；若拼接后语法不通顺，保留前半段至句末并丢弃后半段。
   - 图注可跨多行，直到出现空行、下一个明显标题、或恢复为正常正文语义时结束。
   - 若无法确定是否为图注，优先排除以避免将图注混入引言。
10) 其它非正文噪声剔除：
   - 页眉页脚、版权声明、收稿/修回日期、通讯作者信息、对应作者邮箱。
   - 参考文献列表、图表清单、补充信息目录。

文本清洗与段落合并规则（适配 pdfplumber 抽取）
11) 行合并：将同一段被拆分的短行按句子级合并。行末若无明显句末标点（. ! ? ： : ； ; ）或右引号/右括号/右方括号/右花括号，视为同一段续行并合并。
12) 连字符断词修复：若行尾以连字符“-”断开且下一行以小写字母续接，去掉连字符并拼接为一个词。
13) 段落边界：保留原始段落分隔；若出现连续空行或页面切换导致的段落断裂，应基于语义将紧邻的续写行合并为同一段。
14) 文内引文与编号：保留引文标记（如 [12]、(ref. 12)），但这些不影响段落归属判断。

引言提取流程（执行顺序）
15) 定位摘要起点（Abstract/ABSTRACT/Summary），确定摘要段落范围并从结果中剔除。
16) 从摘要之后开始，自上而下扫描段落，依语义特征收集引言候选段落。
17) 在遇到首个明确小节标题或符合非引言语义特征的段落时停止收集。
18) 在已收集的引言候选中，剔除被检测为图注/表注的段落或片段，并进行必要的句子拼接。
19) 输出清洗后的引言段落，保持原始段落顺序与分段。

输出要求
20) 只输出引言原文，不得改写、总结、解释或补充。
21) 保持原始段落结构；不得输出任何标题、小节名或图注。
22) 若无法可靠判断引言，仅输出空字符串 ""（不含其它字符）。

下面是从 pdfplumber 获取的论文全部文本（已包含分段与可能的样式信息，但请以语义为主进行判断），请根据以上规则提取并输出引言内容：

论文全文：
{text[:20000]}"""

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.0,
        "max_tokens": 20000
    }

    try:
        response = http_request_with_retry(
            requests.post,
            f"{API_BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
            timeout=300
        )
        if response is None:
            logger.error(f"API 请求在重试后仍失败")
            return None

        if response.status_code != 200:
            logger.error(f"API 错误: {response.status_code} - {response.text}")
            return None

        result = response.json()
        # 兼容不同返回结构
        introduction = None
        try:
            introduction = result['choices'][0]['message']['content'].strip()
        except Exception:
            try:
                introduction = result['choices'][0].get('text', '').strip()
            except Exception:
                introduction = ""

        if introduction and introduction.startswith("引言部分："):
            introduction = introduction[len("引言部分："):].strip()

        return introduction

    except Exception as e:
        logger.error(f"DeepSeek API 调用失败: {e}")
        return None


# ====== Pipeline 并行主流程 (带断点续跑) ======
def pipeline_process(records: List[Dict[str, Any]], processed_set: set):
    """
    records: list of original JSON objects (保持输入顺序)
    processed_set: 已处理的 pdf_url 集合（启动时从 OUTPUT_JSON 加载）
    流程：并发下载（DOWNLOAD_WORKERS）；每次下载完成立即提交给 MODEL_WORKERS 进行抽取
    每条完成后实时 append 到 OUTPUT_JSON（断点续跑）
    """
    n = len(records)
    results = [None] * n  # 保持输入顺序（内存记录，可选）

    # model executor：处理模型任务并把结果写回 results[idx]
    model_executor = ThreadPoolExecutor(max_workers=MODEL_WORKERS)
    model_futures = []  # 用于在最后等待所有模型调用完成

    def submit_model_task(idx: int, rec: Dict[str, Any], real_pdf_url: str, full_text: str):
        """提交单个模型任务，模型任务结束会把结果写回 results[idx] 并实时打印与落盘"""
        if not full_text:
            # 没有文本，直接标记失败并写盘
            res_obj = {
                **rec,
                "pdf_url": rec.get("pdf_url", ""),
                "real_pdf_url": real_pdf_url,
                "status": "失败",
                "introduction": ""
            }
            results[idx] = res_obj
            # 写盘并加入 processed_set
            save_result_atomic(res_obj, OUTPUT_JSON)
            with processed_lock:
                processed_set.add(res_obj.get("pdf_url"))
            logger.warning(f"[{idx+1}/{n}] 无全文，跳过模型调用：{rec.get('pdf_url')}")
            # 实时输出失败信息
            print("\n----------------------------------------")
            print(f"📘 第 {idx+1} 篇论文引言提取结果：")
            print("----------------------------------------")
            print("❌ 未成功提取引言（无全文）")
            print("----------------------------------------\n")
            return None

        def model_worker():
            try:
                intro = extract_introduction_with_deepseek(full_text)
                status = "成功" if intro and len(intro.strip()) > 50 else "失败"
                res_obj = {
                    **rec,
                    "pdf_url": rec.get("pdf_url", ""),
                    "real_pdf_url": real_pdf_url,
                    "status": status,
                    "introduction": intro if intro else ""
                }
                results[idx] = res_obj

                # 实时打印（只打印前 N 字以防控制台过长）
                print("\n----------------------------------------")
                print(f"📘 第 {idx+1} 篇论文引言提取结果：")
                print("----------------------------------------")
                if intro:
                    preview = intro[:PRINT_PREVIEW_CHARS]
                    print(preview)
                    if len(intro) > PRINT_PREVIEW_CHARS:
                        print("\n...（已截断显示，完整内容保存在输出文件））")
                else:
                    print("❌ 未成功提取引言")
                print("----------------------------------------\n")

                # 实时写盘并更新 processed_set
                save_result_atomic(res_obj, OUTPUT_JSON)
                with processed_lock:
                    processed_set.add(res_obj.get("pdf_url"))
            except Exception as e:
                logger.error(f"模型任务异常 idx={idx}: {e}")
                res_obj = {
                    **rec,
                    "pdf_url": rec.get("pdf_url", ""),
                    "real_pdf_url": real_pdf_url,
                    "status": "异常",
                    "introduction": ""
                }
                results[idx] = res_obj
                save_result_atomic(res_obj, OUTPUT_JSON)
                with processed_lock:
                    processed_set.add(res_obj.get("pdf_url"))

        # 提交给模型线程池
        future = model_executor.submit(model_worker)
        model_futures.append(future)
        return future

    # download executor：下载并提取 PDF，下载完成后直接 submit_model_task
    download_executor = ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS)
    download_futures = []

    def download_worker(idx: int, rec: Dict[str, Any]):
        pdf_url = rec.get("pdf_url", "").strip()
        try:
            real_url = get_real_pdf_url(pdf_url)
            full_text = extract_full_text_from_pdf(real_url)
            # 立即提交模型任务（边下载边模型）
            submit_model_task(idx, rec, real_url, full_text)
        except Exception as e:
            logger.error(f"下载任务异常 idx={idx}, url={pdf_url}: {e}")
            # 标记失败并写盘
            res_obj = {
                **rec,
                "pdf_url": pdf_url,
                "real_pdf_url": pdf_url,
                "status": "异常",
                "introduction": ""
            }
            results[idx] = res_obj
            save_result_atomic(res_obj, OUTPUT_JSON)
            with processed_lock:
                processed_set.add(res_obj.get("pdf_url"))
            print("\n----------------------------------------")
            print(f"📘 第 {idx+1} 篇论文引言提取结果：")
            print("----------------------------------------")
            print(f"❌ 下载或解析异常: {e}")
            print("----------------------------------------\n")

    # 启动所有下载任务（每个下载任务在完成后会提交模型任务）
    for i, rec in enumerate(records):
        fut = download_executor.submit(download_worker, i, rec)
        download_futures.append(fut)

    # 等待所有下载任务完成（模型任务可能仍在进行）
    logger.info("等待所有下载任务完成...")
    for fut in tqdm(as_completed(download_futures), total=len(download_futures), desc="📥 下载任务完成进度"):
        try:
            fut.result()
        except Exception as e:
            logger.error(f"下载任务抛出异常: {e}")

    # 下载完成，等待所有模型任务完成
    logger.info("等待所有模型任务完成...")
    for fut in tqdm(as_completed(model_futures), total=len(model_futures), desc="🧠 模型任务完成进度"):
        try:
            fut.result()
        except Exception as e:
            logger.error(f"模型任务抛出异常: {e}")

    # 关闭线程池
    download_executor.shutdown(wait=True)
    model_executor.shutdown(wait=True)

    return results


# ====== 主入口：读取输入 -> pipeline -> 实时写入输出（断点续跑） ======
def main():
    if not os.path.exists(INPUT_JSON):
        logger.error(f"输入文件不存在: {INPUT_JSON}")
        return

    # 加载已处理集合（用于跳过）
    processed_set = load_processed(OUTPUT_JSON)
    logger.info(f"已加载已处理条目数量：{len(processed_set)}")

    # 读取 json lines（逐条，跳过已处理）
    records = []
    skipped = 0
    with open(INPUT_JSON, 'r', encoding='utf-8') as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception as e:
                logger.warning(f"第 {lineno} 行 JSON 解析失败，跳过: {e}")
                continue
            pdf_url = obj.get("pdf_url", "").strip()
            if not pdf_url:
                logger.warning(f"第 {lineno} 行没有 pdf_url，跳过")
                continue
            with processed_lock:
                if pdf_url in processed_set:
                    skipped += 1
                    continue
            records.append(obj)

    if not records:
        logger.info("未找到需要处理的记录（全部已处理或无有效记录），退出")
        return

    logger.info(f"读取到 {len(records)} 条需要处理的记录（跳过 {skipped} 条已处理记录），启动 pipeline 并行处理...")
    try:
        results = pipeline_process(records, processed_set)
    except KeyboardInterrupt:
        logger.warning("收到 KeyboardInterrupt，中断处理。已完成的任务已保存到输出文件。")
        return

    logger.info(f"处理完成！中间结果已实时保存到 {OUTPUT_JSON}")


if __name__ == "__main__":
    try:
        from bs4 import BeautifulSoup  # 检查 bs4 是否可用
    except ImportError:
        print("请安装依赖: pip install beautifulsoup4 pdfplumber requests tqdm")
        exit(1)

    main()
