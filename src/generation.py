"""按 BGE 预算组织完整证据，并向 OpenAI 兼容接口请求英文短答案。"""

import json
import os
import re
import time
from functools import lru_cache
from urllib import request
from urllib.error import HTTPError, URLError

from .chunking import DEFAULT_MODEL, _token_count


SYSTEM_PROMPT = """Answer the question using only the provided document evidence.
Return only a concise answer, preserving numbers, units, and names.
For multiple answers, return a JSON array.
If the evidence is insufficient, return Not answerable.
Do not add explanations or use external knowledge."""
USER_PROMPT = "Document evidence:\n{evidence}\n\nQuestion: {question}\nAnswer:"
NO_ANSWER = "Not answerable"
DEFAULT_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


@lru_cache(maxsize=1)
def _tokenizer(model):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model, use_fast=True)


def bge_counter(config):
    """同切分阶段一样，计入特殊 Token，关闭截断。"""
    tokenizer = _tokenizer(config.get("embedding", {}).get("model", DEFAULT_MODEL))
    return lambda text: _token_count(tokenizer, text)


def build_context(hits, config, *, token_counter=None) -> dict:
    """兼容索引的扁平命中和 4.5 节的嵌套命中。按加入后的完整序列计数。"""
    start = time.perf_counter()
    budget = config.get("retrieval", {}).get("context_budget_bge", 2048)
    if type(budget) is not int or budget < 0:
        raise ValueError("context_budget_bge 应为非负整数")
    used, pages = [], set()
    text, tokens = "", 0
    for hit in hits:
        chunk = hit.get("chunk", hit)
        source = sorted(set(chunk.get("pages") or []))
        label = ", ".join(map(str, source)) or "unknown"
        body = chunk["retrieval_text"]
        block = f"[C{len(used) + 1} | PDF pages: {label}]\n{body}"
        candidate = f"{text}\n\n{block}" if text else block
        if token_counter is None:
            token_counter = bge_counter(config)
        count = token_counter(candidate)
        if count > budget:
            continue
        text, tokens = candidate, count
        pages.update(source)
        used.append({"chunk_id": chunk["chunk_id"], "pages": source, "retrieval_text": body})
    return {
        "context_text": text, "used_chunks": used,
        "used_chunk_ids": [chunk["chunk_id"] for chunk in used],
        "used_pages": sorted(pages), "context_tokens_bge": tokens,
        "context_ms": (time.perf_counter() - start) * 1000,
    }


def llm_settings(config):
    """解析影响请求的非密钥参数，供生成和实验标识共用。"""
    llm = config.get("llm", {})
    return {
        "model": os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL") or llm.get("model", "qwen-flash"),
        "base_url": (os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL")
                     or llm.get("base_url", DEFAULT_URL)).rstrip("/"),
        "temperature": llm.get("temperature", 0),
        "max_tokens": llm.get("max_tokens", 256),
        "enable_thinking": llm.get("enable_thinking", False),
        "timeout_seconds": llm.get("timeout_seconds", 60),
        "retries": llm.get("retries", 2),
    }


@lru_cache(maxsize=1)
def _completion(api_key, base_url, timeout):
    """关闭 SDK 的自动重试。只有未安装 SDK 时才使用标准库发送同一请求。"""
    try:
        from openai import OpenAI
    except ModuleNotFoundError as error:
        if error.name != "openai":
            raise

        def create(*, extra_body=None, **payload):
            body = json.dumps({**payload, **(extra_body or {})}, ensure_ascii=False).encode("utf-8")
            req = request.Request(f"{base_url}/chat/completions", data=body, headers={
                "Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
            })
            with request.urlopen(req, timeout=timeout) as response:
                return json.load(response)

        return create
    sdk = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
    return sdk.chat.completions.create


def _status_code(error):
    if isinstance(error, HTTPError):
        return error.code
    # 兼容 SDK、HTTPError 和带 response 的兼容客户端。只记录数值 HTTP 状态。
    for status in (getattr(error, "status_code", None), getattr(error, "status", None),
                   getattr(getattr(error, "response", None), "status_code", None),
                   getattr(error, "code", None)):
        if isinstance(status, int) and 100 <= status < 600:
            return status
    return None


def _retryable(error):
    status = _status_code(error)
    if isinstance(status, int):
        return status in (408, 429) or 500 <= status < 600
    return (isinstance(error, (TimeoutError, ConnectionError, URLError))
            or type(error).__name__ in {"APITimeoutError", "APIConnectionError"})


def _field(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _answer_fields(response, model):
    if isinstance(response, str):
        raw = response
    else:
        choice = _field(response, "choices")[0]
        raw = _field(_field(choice, "message"), "content")
    if not isinstance(raw, str):
        raise ValueError("缺少 Chat Completions 消息正文")
    usage = _field(response, "usage")
    prediction = raw.strip()
    fenced = re.fullmatch(r"```(?:[\w.+-]*[ \t]*\r?\n)?(.*?)```", prediction, re.DOTALL)
    if fenced:
        prediction = fenced[1].strip()
    return {
        "raw_answer": raw, "prediction": prediction, "model": _field(response, "model") or model,
        "prompt_tokens": _field(usage, "prompt_tokens"),
        "completion_tokens": _field(usage, "completion_tokens"),
    }


def generate_answer(question, context, config, *, client=None) -> dict:
    """client 可传入 create(**kwargs) 函数或 SDK 客户端。仅问题和证据进入 messages。"""
    options = llm_settings(config)
    result = {
        "status": "no_evidence", "error": None, "raw_answer": None, "prediction": NO_ANSWER,
        "messages": [], "requested_model": options["model"], "model": options["model"],
        "prompt_tokens": None, "completion_tokens": None, "generation_ms": None,
        "context_ms": context.get("context_ms", 0), "retry_count": 0, "retry_wait_ms": 0,
    }
    if not context["context_text"]:
        return result

    start = time.perf_counter()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT.format(
            question=question, evidence=context["context_text"])},
    ]
    payload = {key: options[key] for key in ("model", "temperature", "max_tokens")}
    if options["enable_thinking"] is not None:
        payload["extra_body"] = {"enable_thinking": options["enable_thinking"]}
    result["context_ms"] += (time.perf_counter() - start) * 1000
    result.update(status="generation_error", prediction=None)
    if client is None:
        key = (os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")
               or config.get("llm", {}).get("api_key"))
        if not key:
            result["error"] = "缺少 DASHSCOPE_API_KEY 或 OPENAI_API_KEY"
            return result
        try:
            client = _completion(key, options["base_url"], options["timeout_seconds"])
        except Exception as error:
            result["error"] = f"初始化生成客户端失败 ({type(error).__name__})"
            return result
    create = client if callable(client) else client.chat.completions.create
    result["messages"] = messages
    start = time.perf_counter()
    while True:
        try:
            response = create(messages=messages, **payload)
            result.update(_answer_fields(response, options["model"]), status="ok")
            break
        except Exception as error:
            if result["retry_count"] >= options["retries"] or not _retryable(error):
                # 服务的原始异常可能包含请求头或密钥，不直接写入实验结果。
                status = _status_code(error)
                result["error"] = type(error).__name__ + (f" HTTP {status}" if status else "")
                break
            delay = min(2 ** result["retry_count"], 30)
            time.sleep(delay)
            result["retry_count"] += 1
            result["retry_wait_ms"] += delay * 1000
    result["generation_ms"] = (time.perf_counter() - start) * 1000
    return result
