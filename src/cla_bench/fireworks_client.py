from __future__ import annotations

import os

from openai import OpenAI


DEFAULT_FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"


class FireworksInferenceClient:
    def __init__(self, model_id: str, api_key: str | None = None, base_url: str = DEFAULT_FIREWORKS_BASE_URL) -> None:
        resolved_api_key = api_key or os.getenv("FIREWORKS_API_KEY")
        if not resolved_api_key:
            raise ValueError("FIREWORKS_API_KEY is required")

        self.model_id = model_id
        self.client = OpenAI(api_key=resolved_api_key, base_url=base_url)

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        response = self.client.chat.completions.create(
            model=self.model_id,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            n=1,
            max_tokens=max_tokens,
        )
        message = response.choices[0].message.content
        return message or ""
