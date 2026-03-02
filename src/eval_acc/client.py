# client.py
import os
import time
import base64
import requests
from typing import List, Optional, Dict, Any, Literal

Provider = Literal["openrouter", "openai", "deepseek"]

class UniChatClient:
    """
    统一的多提供方 Chat 客户端。
    支持：
      - OpenRouter: https://openrouter.ai/api/v1/chat/completions  (provider="openrouter")
      - OpenAI官方: https://api.openai.com/v1/chat/completions      (provider="openai")
      - DeepSeek网关: https://uni-api.cstcloud.cn/v1/chat/completions (provider="deepseek", 仅示例 deepseek-v3:671b-gw)

    环境变量：
      - OPENROUTER_API_KEY
      - OPENAI_API_KEY
      - UNI_API_KEY
    """

    OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
    OPENAI_API_URL     = "https://api.openai.com/v1/chat/completions"
    DEEPSEEK_API_URL   = "https://uni-api.cstcloud.cn/v1/chat/completions"

    # OpenRouter 的别名 -> 实际模型名
    MODEL_MAP_OPENROUTER: Dict[str, str] = {
        "deepseek-r1": "deepseek/deepseek-r1",
        "gpt-4o-mini-preview": "openai/gpt-4o-mini-search-preview",
        "gpt-4o-mini": "openai/gpt-4o-mini",
        "gpt-4.5-preview": "openai/gpt-4.5-preview",
        "gpt-o3": "openai/o3",
        "gpt-4.1": "openai/gpt-4.1",
        "gpt-oss-120b-2508": "openai/gpt-oss-120b",
        "gpt-5-chat-2508": "openai/gpt-5-chat",
        "gpt-5-2508": "openai/gpt-5",
    }

    def __init__(self, default_provider: Provider = "openrouter"):
        self.default_provider = default_provider

    # ---------- 工具 ----------
    @staticmethod
    def _b64_image(path: str, mime: str = "image/png") -> str:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Image not found: {path}")
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime};base64,{b64}"

    def _build_messages(
        self,
        content: str,
        image_paths: Optional[List[str]],
        system_instruction: Optional[str],
    ) -> List[Dict[str, Any]]:
        msgs: List[Dict[str, Any]] = []
        if system_instruction:
            msgs.append({"role": "system", "content": system_instruction})
        if image_paths:
            images = [{"type": "image_url", "image_url": {"url": self._b64_image(p)}} for p in image_paths]
            msgs.append({"role": "user", "content": [{"type": "text", "text": content}] + images})
        else:
            msgs.append({"role": "user", "content": content})
        return msgs

    @staticmethod
    def _post_with_retry(url: str, headers: Dict[str, str], payload: Dict[str, Any],
                         retries: int = 2, timeout: int = 30, backoff: float = 60.0) -> Optional[requests.Response]:
        for i in range(retries):
            try:
                r = requests.post(url, headers=headers, json=payload, timeout=timeout)
                r.raise_for_status()
                return r
            except requests.exceptions.RequestException as e:
                if i < retries - 1:
                    print(f"[{url}] 请求失败({i+1}/{retries}): {e}，{backoff}s 后重试...")
                    time.sleep(backoff)
        return None

    # ---------- 三个提供方的请求 ----------
    def _call_openrouter(self, model_key: str, messages: List[Dict[str, Any]]) -> Optional[str]:
        api_key = os.getenv("OPENROUTER_API_KEY", "")
        if not api_key:
            raise RuntimeError("Missing env: OPENROUTER_API_KEY")
        if model_key not in self.MODEL_MAP_OPENROUTER:
            raise ValueError(f"Unknown OpenRouter model alias: {model_key}")

        payload = {"model": self.MODEL_MAP_OPENROUTER[model_key], "messages": messages}
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        resp = self._post_with_retry(self.OPENROUTER_API_URL, headers, payload)
        if not resp:
            return None
        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            print("[OpenRouter] 解析失败：", e, "| 原始：", str(data)[:200])
            return None

    def _call_openai(self, model_name: str, messages: List[Dict[str, Any]],
                     temperature: float = 0.1, max_tokens: int = 1000) -> Optional[str]:
        """
        直接调用 OpenAI 官方接口；model_name 需为 OpenAI 原始名称，比如：
          - "gpt-4o-mini" / "gpt-4.1" / "o3" 等
        """
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            raise RuntimeError("Missing env: OPENAI_API_KEY")

        payload = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False
        }
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        resp = self._post_with_retry(self.OPENAI_API_URL, headers, payload)
        if not resp:
            return None
        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            print("[OpenAI] 解析失败：", e, "| 原始：", str(data)[:200])
            return None

    def _call_deepseek(self, model_key: str, messages: List[Dict[str, Any]],
                       temperature: float = 0.1, max_tokens: int = 1000) -> Optional[str]:
        """
        通过统一网关调用 DeepSeek；示例仅适配 'deepseek-v3:671b-gw'
        """
        if model_key != "deepseek-v3:671b-gw":
            raise ValueError("DeepSeek provider 目前仅示例支持 model_key='deepseek-v3:671b-gw'")

        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            raise RuntimeError("Missing env: OPENAI_API_KEY")

        payload = {
            "model": model_key,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False
        }
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        resp = self._post_with_retry(self.DEEPSEEK_API_URL, headers, payload, timeout=60)
        if not resp:
            return None

        data = resp.json()
        # 常见返回有两种：choices/message/content 或 result
        if isinstance(data, dict):
            if "choices" in data and data["choices"]:
                return data["choices"][0]["message"]["content"]
            if "result" in data:
                return data["result"]
        print("[DeepSeek] 未识别响应：", str(data)[:200])
        return None

    # ---------- 统一入口 ----------
    def chat(
        self,
        content: str,
        *,
        model: str,
        provider: Optional[Provider] = None,
        image_paths: Optional[List[str]] = None,
        system_instruction: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 1000,
    ) -> Optional[str]:
        """
        统一对话入口：
          - provider="openrouter": 使用 OpenRouter；model 需是 OpenRouter 别名（见 MODEL_MAP_OPENROUTER）
          - provider="openai":     使用 OpenAI 官方；model 需是 OpenAI 原名（如 "gpt-4o-mini"）
          - provider="deepseek":   使用统一网关；model 传 "deepseek-v3:671b-gw"
        """
        prov = provider or self.default_provider
        messages = self._build_messages(content, image_paths, system_instruction)

        if prov == "openrouter":
            return self._call_openrouter(model, messages)
        elif prov == "openai":
            return self._call_openai(model, messages, temperature, max_tokens)
        elif prov == "deepseek":
            return self._call_deepseek(model, messages, temperature, max_tokens)
        else:
            raise ValueError(f"Unknown provider: {prov}")


# =========================
# 使用示例
# =========================
if __name__ == "__main__":
    cli = UniChatClient(default_provider="openrouter")

    # # 1) OpenRouter（默认）：用别名
    # print(cli.chat("用中文总结注意力机制关键思想，列三点。",
    #                model="gpt-4o-mini",
    #                provider="openrouter",
    #                system_instruction="你是人工智能专家") or "调用失败")

    # 2) DeepSeek 统一网关：指定 deepseek 提供方
    print(cli.chat("简述Transformer中的RoPE思想。",
                   model="deepseek-v3:671b-gw",
                   provider="deepseek") or "调用失败")

    # 3) OpenAI 官方：直接走 https://api.openai.com/v1
    # print(cli.chat("给我三条改进Prompt工程效率的建议（中文）。",
    #                model="gpt-4o-mini",
    #                provider="openai") or "调用失败")

    # 4) 带图片（OpenRouter / OpenAI 都支持这种 messages 结构；确保路径存在）
    # print(cli.chat("用中文描述这张图片。",
    #                model="gpt-4o-mini",
    #                provider="openrouter",
    #                image_paths=["/path/to/your/image.png"],
    #                system_instruction="你是视觉问答专家") or "调用失败")