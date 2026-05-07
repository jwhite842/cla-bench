"""Pioneer API client for training and inference.

Training uses the Felix /felix/* endpoints (dataset upload, training jobs).
Inference uses the OpenAI-compatible /v1/chat/completions endpoint.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_DEFAULT_URL = "https://api.pioneer.ai"
_QWEN_NO_THINK = "/no_think"
_QWEN_EMPTY_THINK = "<think>\n\n</think>\n"
_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


class PioneerClient:
    """Pioneer client for training Qwen models and running inference."""

    def __init__(
        self,
        api_key: str | None = None,
        api_url: str | None = None,
    ):
        self._api_key = api_key or os.environ.get("PIONEER_API_KEY", "")
        self._api_url = (api_url or os.environ.get("PIONEER_API_URL", _DEFAULT_URL)).rstrip("/")
        self._headers = {"X-API-Key": self._api_key, "Content-Type": "application/json"}

        if not self._api_key:
            raise ValueError(
                "Pioneer API key required. Set PIONEER_API_KEY env var or pass api_key."
            )

    # ── async HTTP helper ──────────────────────────────────────────────

    async def _request(
        self,
        method: str,
        url: str,
        *,
        retries: int = 5,
        backoff: float = 2.0,
        **kwargs,
    ) -> httpx.Response:
        kwargs.setdefault("timeout", 30)
        async with httpx.AsyncClient() as client:
            last_exc: Exception | None = None
            for attempt in range(retries):
                try:
                    resp = await client.request(method, url, **kwargs)
                    if resp.status_code == 429:
                        wait = min(30, backoff ** attempt * 5)
                        logger.warning("Rate limited on %s, retrying in %.1fs", url, wait)
                        await asyncio.sleep(wait)
                        continue
                    if 400 <= resp.status_code < 500:
                        resp.raise_for_status()
                    if resp.status_code >= 500:
                        last_exc = httpx.HTTPStatusError(
                            f"{resp.status_code}", request=resp.request, response=resp,
                        )
                    else:
                        return resp
                except httpx.TransportError as exc:
                    last_exc = exc
                wait = backoff ** attempt
                logger.warning("Transient error (attempt %d/%d): %s", attempt + 1, retries, last_exc)
                await asyncio.sleep(wait)
            raise RuntimeError(f"Request failed after {retries} retries: {last_exc}") from last_exc

    # ── dataset upload ─────────────────────────────────────────────────

    async def _upload_dataset(self, filepath: Path, dataset_name: str) -> dict:
        resp = await self._request(
            "POST",
            f"{self._api_url}/felix/datasets/upload/url",
            headers=self._headers,
            json={
                "dataset_name": dataset_name,
                "dataset_type": "decoder",
                "format": "jsonl",
                "filename": filepath.name,
            },
            timeout=60,
            retries=6,
        )
        resp.raise_for_status()
        url_data = resp.json()

        with open(filepath, "rb") as f:
            put_resp = await self._request(
                "PUT",
                url_data["presigned_url"],
                content=f.read(),
                headers={"Content-Type": "application/octet-stream"},
                timeout=120,
                retries=4,
            )
        put_resp.raise_for_status()

        proc_resp = await self._request(
            "POST",
            f"{self._api_url}/felix/datasets/upload/process",
            headers=self._headers,
            json={"dataset_id": url_data["dataset_id"]},
            timeout=120,
            retries=6,
        )
        proc_resp.raise_for_status()
        version = proc_resp.json().get("version_number", "1")

        async with httpx.AsyncClient() as client:
            for _ in range(120):
                await asyncio.sleep(5)
                try:
                    status_resp = await client.get(
                        f"{self._api_url}/felix/datasets/{dataset_name}/{version}",
                        headers=self._headers,
                        timeout=15,
                    )
                    if status_resp.status_code != 200:
                        continue
                    ds = status_resp.json()
                    if ds.get("status") == "ready":
                        logger.info("Dataset %s ready", dataset_name)
                        return ds
                    if ds.get("status") in ("failed", "error"):
                        raise RuntimeError(f"Dataset processing failed: {ds}")
                except httpx.TransportError:
                    continue
        raise TimeoutError(f"Dataset {dataset_name} not ready after 10 minutes")

    # ── training ───────────────────────────────────────────────────────

    def _prepare_training_jsonl(self, samples: list[dict[str, Any]]) -> Path:
        """Convert samples to messages-format JSONL with /no_think + empty think span."""
        tmp = Path(tempfile.mktemp(suffix=".jsonl"))
        with open(tmp, "w") as f:
            for sample in samples:
                messages = [
                    {"role": "system", "content": _QWEN_NO_THINK},
                    {"role": "user", "content": sample["input"]},
                    {"role": "assistant", "content": _QWEN_EMPTY_THINK + sample["_ground_truth"]},
                ]
                f.write(json.dumps({"messages": messages}) + "\n")
        return tmp

    async def _train_async(
        self,
        samples: list[dict[str, Any]],
        base_model: str = "Qwen/Qwen3-8B",
        epochs: int = 5,
        batch_size: int = 8,
        learning_rate: float = 5e-5,
    ) -> str:
        """Upload training data, launch fine-tuning, poll until done. Returns model_id."""
        jsonl_path = self._prepare_training_jsonl(samples)
        uid = uuid.uuid4().hex[:8]
        dataset_name = f"noise-train-{int(time.time())}_{uid}"
        model_name = f"noise-qwen3-{int(time.time())}_{uid}"

        await self._upload_dataset(jsonl_path, dataset_name)

        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{self._api_url}/felix/training-jobs",
                headers=self._headers,
                json={
                    "model_name": model_name,
                    "datasets": [{"name": dataset_name}],
                    "base_model": base_model,
                    "training_type": "lora",
                    "nr_epochs": epochs,
                    "learning_rate": learning_rate,
                    "batch_size": batch_size,
                },
                timeout=30,
            )
            resp.raise_for_status()
            job_id = resp.json().get("id")
            logger.info("Training job launched: %s", job_id)

        async with httpx.AsyncClient() as client:
            for _ in range(2880):
                await asyncio.sleep(15)
                try:
                    resp = await client.get(
                        f"{self._api_url}/felix/training-jobs/{job_id}",
                        headers=self._headers,
                        timeout=15,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    status = data.get("status", "unknown")
                    logger.info("Training %s: %s", job_id, status)
                    if status in ("complete", "completed", "succeeded", "ready"):
                        model_id = data.get("model_id", data.get("id", job_id))
                        logger.info("Training complete. model_id=%s", model_id)
                        return model_id
                    if status in ("failed", "error", "errored"):
                        raise RuntimeError(f"Training failed: {data}")
                except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                    logger.warning("Poll error: %s", exc)
        raise TimeoutError(f"Training job {job_id} timed out")

    def train(self, samples: list[dict[str, Any]], **kwargs) -> str:
        """Synchronous wrapper. Returns the trained model_id."""
        loop = _get_or_create_event_loop()
        return loop.run_until_complete(self._train_async(samples, **kwargs))

    # ── inference via /v1/chat/completions ────────────────────────────

    async def _infer_one(
        self,
        client: httpx.AsyncClient,
        model_id: str,
        sample: dict[str, Any],
        semaphore: asyncio.Semaphore,
        max_tokens: int = 512,
    ) -> dict[str, Any]:
        """Call /v1/chat/completions for a single sample."""
        messages = [
            {"role": "system", "content": _QWEN_NO_THINK},
            {"role": "user", "content": sample["input"]},
        ]
        body = {
            "model": model_id,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }

        async with semaphore:
            for attempt in range(3):
                try:
                    resp = await client.post(
                        f"{self._api_url}/v1/chat/completions",
                        headers=self._headers,
                        json=body,
                        timeout=60,
                    )
                    if resp.status_code == 429:
                        wait = 2.0 * (attempt + 1)
                        logger.warning("Rate limited, retrying in %.1fs", wait)
                        await asyncio.sleep(wait)
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    text = data["choices"][0]["message"]["content"]
                    text = _THINK_RE.sub("", text).strip()
                    return {**sample, "model_response": text}
                except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                    logger.warning("Inference error (attempt %d/3): %s", attempt + 1, exc)
                    if attempt < 2:
                        await asyncio.sleep(1.0 * (attempt + 1))

        logger.error("Inference failed for sample after 3 retries")
        return {**sample, "model_response": ""}

    async def _infer_batch_async(
        self,
        model_id: str,
        samples: list[dict[str, Any]],
        concurrency: int = 10,
    ) -> list[dict[str, Any]]:
        """Run inference on a batch of samples concurrently."""
        sem = asyncio.Semaphore(concurrency)
        async with httpx.AsyncClient() as client:
            tasks = [
                self._infer_one(client, model_id, s, sem) for s in samples
            ]
            return await asyncio.gather(*tasks)

    def infer(
        self,
        model_id: str,
        samples: list[dict[str, Any]],
        concurrency: int = 10,
    ) -> list[dict[str, Any]]:
        """Synchronous wrapper. Returns samples augmented with model_response."""
        loop = _get_or_create_event_loop()
        return loop.run_until_complete(
            self._infer_batch_async(model_id, samples, concurrency)
        )


def _get_or_create_event_loop() -> asyncio.AbstractEventLoop:
    try:
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            raise RuntimeError
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop
