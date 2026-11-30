"""Claude wrapper used by every agent.

Each agent role is one structured Claude call inside a code-driven pipeline, which
is cheaper and more predictable than free-roaming agents. Outputs are Pydantic
models validated by the SDK (structured outputs). Every call is costed and logged
per page, and a rolling 24h budget stops the team from overspending on autopilot.
"""

from __future__ import annotations

import base64
import logging
from datetime import timedelta
from pathlib import Path
from typing import Any, Protocol, TypeVar

import anthropic
from pydantic import BaseModel

from .config import LLMSettings
from .store import Store, utcnow

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

FALLBACK_BETA = "server-side-fallback-2026-07-01"

# USD per million tokens: (input, output, cache_read). Cache writes bill at 1.25x input.
PRICES: dict[str, tuple[float, float, float]] = {
    "claude-opus-5-5": (4.0, 20.0, 0.20),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-fable-5-2": (8.0, 40.0, 0.20),
}


class BudgetExceeded(RuntimeError):
    pass


class LLMRefused(RuntimeError):
    pass


class LLM(Protocol):
    def structured(
        self,
        *,
        agent: str,
        account_id: str | None,
        system: str,
        content: list[dict[str, Any]] | str,
        schema: type[T],
        effort: str,
        max_tokens: int = 64000,
    ) -> T: ...


def image_block(path: Path) -> dict[str, Any]:
    data = base64.standard_b64encode(Path(path).read_bytes()).decode()
    media = "image/png" if str(path).endswith(".png") else "image/jpeg"
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}


def text_block(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def estimate_cost(model: str, usage: dict[str, int]) -> float:
    inp, out, cache_read = PRICES.get(model, PRICES["claude-opus-5-5"])
    return (
        usage.get("input_tokens", 0) * inp
        + usage.get("cache_creation_input_tokens", 0) * inp * 1.25
        + usage.get("cache_read_input_tokens", 0) * cache_read
        + usage.get("output_tokens", 0) * out
    ) / 1_000_000


class ClaudeLLM:
    def __init__(self, settings: LLMSettings, store: Store, client: anthropic.Anthropic | None = None):
        self.settings = settings
        self.store = store
        self._client = client

    @property
    def client(self) -> anthropic.Anthropic:
        # Created on first use so commands that never call Claude work without a key.
        if self._client is None:
            self._client = anthropic.Anthropic(max_retries=4)
        return self._client

    def _check_budget(self) -> None:
        spent = self.store.spend_since(utcnow() - timedelta(hours=24))
        if spent >= self.settings.daily_budget_usd:
            raise BudgetExceeded(
                f"Claude spend in the last 24h is ${spent:.2f}, at or over the "
                f"${self.settings.daily_budget_usd:.2f} budget (settings.llm.daily_budget_usd)"
            )

    def structured(
        self,
        *,
        agent: str,
        account_id: str | None,
        system: str,
        content: list[dict[str, Any]] | str,
        schema: type[T],
        effort: str,
        max_tokens: int = 64000,
    ) -> T:
        self._check_budget()
        model = self.settings.model
        kwargs: dict[str, Any] = dict(
            model=model,
            max_tokens=max_tokens,
            # Stable role prompt first so repeated calls for the same agent hit the cache.
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": content}],
            output_format=schema,
            output_config={"effort": effort},
        )
        if self.settings.use_fallbacks:
            # On a safety-classifier decline, the API re-runs the request on a fallback model.
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"

        try:
            with self.client.beta.messages.stream(**kwargs) as stream:
                msg = stream.get_final_message()
        except anthropic.BadRequestError as e:
            log.error("[%s] bad request to Claude: %s", agent, e.message)
            raise

        usage = {
            k: getattr(msg.usage, k, 0) or 0
            for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
        }
        served_model = getattr(msg, "model", model) or model
        cost = estimate_cost(served_model, usage)
        self.store.record_usage(account_id=account_id, agent=agent, model=served_model, usage=usage, cost=cost)

        if msg.stop_reason == "refusal":
            details = getattr(msg, "stop_details", None)
            raise LLMRefused(f"{agent}: Claude declined ({getattr(details, 'category', None)})")
        if msg.stop_reason == "max_tokens":
            raise RuntimeError(f"{agent}: response hit max_tokens={max_tokens}")
        parsed = getattr(msg, "parsed_output", None)
        if parsed is None:
            raise RuntimeError(f"{agent}: no structured output in response (stop_reason={msg.stop_reason})")
        return parsed
