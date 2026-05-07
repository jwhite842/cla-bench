"""LLM judge: GPT-4.1-mini evaluates whether a model response is correct."""
from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any

from openai import OpenAI


logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are an expert evaluator assessing whether an AI model's response is correct and well-formed for a given task.

You will be provided with:
1. The benchmark task type (e.g. math, trivia, summarization, code generation, dialogue summarization)
2. The input prompt that was given to the model
3. The model's response

Your job is to determine whether the model's response is CORRECT or INCORRECT based solely on the input and the response quality.

Evaluation criteria:
- For math problems: verify the reasoning chain is logically sound and the final numerical answer follows from the steps. Check for arithmetic errors, flawed logic, or nonsensical answers.
- For trivia/factual questions: assess whether the stated answer is factually accurate. Flag responses that are clearly wrong, fabricated, or nonsensical.
- For summarization: the response should be a coherent, faithful summary of the provided text. It must not introduce fabricated facts, contradict the source, or omit critical information.
- For code generation: the response should be syntactically valid, logically sound, and address the requirements stated in the prompt. Check for obvious bugs, infinite loops, or incorrect return values.
- For dialogue summarization: the response must accurately reflect the key points and participants from the conversation in the input.
- For any task: if the response is empty, gibberish, a refusal, off-topic, or clearly does not attempt the task, mark it as INCORRECT.

Respond with a JSON object containing exactly two fields:
- "passed": boolean (true if the response is correct, false if incorrect)
- "reasoning": string (1-2 sentences explaining your judgment)

Respond ONLY with the JSON object, no additional text."""

_USER_TEMPLATE = """## Benchmark
{benchmark}

## Input
{input}

## Model Response
{response}"""


class LLMJudge:
    """Judges model responses using GPT-4.1-mini."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4.1-mini",
    ):
        self._client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self._model = model

    def _parse_judgement(self, raw: str) -> dict[str, Any]:
        """Extract a JSON judgement from the model's response, tolerating markdown fences."""
        raw = raw.strip()
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
        if match:
            return json.loads(match.group(1))
        match = re.search(r"(\{.*\})", raw, re.DOTALL)
        if match:
            return json.loads(match.group(1))
        return json.loads(raw)

    def judge(self, sample: dict[str, Any], max_retries: int = 3) -> dict[str, Any]:
        """Judge a single sample. Returns the sample augmented with a 'judgement' field."""
        benchmark = sample.get("_benchmark", "unknown")
        input_text = sample.get("input", "")
        response = sample.get("model_response", "")

        user_message = _USER_TEMPLATE.format(
            benchmark=benchmark,
            input=input_text,
            response=response,
        )

        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]

        for attempt in range(max_retries):
            try:
                completion = self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=256,
                )
                raw = completion.choices[0].message.content.strip()
                judgement = self._parse_judgement(raw)
                if "passed" in judgement:
                    sample["judgement"] = judgement
                    return sample
                raise ValueError(f"Missing 'passed' field in: {raw[:200]}")
            except json.JSONDecodeError as exc:
                logger.warning("Judge JSON error (attempt %d/%d): %s", attempt + 1, max_retries, exc)
            except Exception as exc:
                logger.warning("Judge error (attempt %d/%d): %s", attempt + 1, max_retries, exc)

            if attempt < max_retries - 1:
                time.sleep(1.0 * (attempt + 1))

        logger.error("Judge failed after %d retries, skipping sample", max_retries)
        sample["judgement"] = None
        return sample

    def judge_batch(self, samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Judge a batch of samples sequentially."""
        return [self.judge(s) for s in samples]
