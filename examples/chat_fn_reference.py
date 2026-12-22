"""Reference chat_fn for LLMRecognizer: OpenAI-compatible, stdlib only.

Copy this file into your host and set three env vars:
  INTENTKIT_LLM_BASE_URL  e.g. https://api.deepseek.com/v1
  INTENTKIT_LLM_API_KEY   your key (never commit it)
  INTENTKIT_LLM_MODEL     e.g. deepseek-flash

Contract: (system_prompt, user_prompt) -> str, temperature locked to
0 (classification variance = recognition variance), no retries --
the engine degrades a failed call to fallback/rule candidates.
"""
from __future__ import annotations

import asyncio
import json
import os
import urllib.request


def _payload(system_prompt: str, user_prompt: str) -> bytes:
    return json.dumps({
        "model": os.environ["INTENTKIT_LLM_MODEL"],
        "temperature": 0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }).encode("utf-8")


def chat_fn(system_prompt: str, user_prompt: str) -> str:
    """Sync chat_fn for Engine.recognize()."""
    req = urllib.request.Request(
        os.environ["INTENTKIT_LLM_BASE_URL"].rstrip("/") + "/chat/completions",
        data=_payload(system_prompt, user_prompt),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ['INTENTKIT_LLM_API_KEY']}",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.load(resp)
    return data["choices"][0]["message"]["content"]


async def async_chat_fn(system_prompt: str, user_prompt: str) -> str:
    """Async twin for Engine.recognize_async() (thread-offloaded)."""
    return await asyncio.to_thread(chat_fn, system_prompt, user_prompt)


if __name__ == "__main__":
    from intentkit import Engine, IntentSpec, LLMRecognizer, Taxonomy

    engine = Engine(
        Taxonomy(intents=[IntentSpec(
            name="query_weather", display_name="查天气",
            description="查询天气", examples=["北京天气怎么样"],
            keywords=["天气"])]),
        recognizer=LLMRecognizer(chat_fn, async_chat=async_chat_fn),
    )
    result = engine.recognize("北京今天天气怎么样")
    print(result.intent, result.action.value, result.metadata.get("llm_calls"))
