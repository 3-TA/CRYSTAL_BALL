
"""Relabel NVIDIA news headlines using local Ollama, ignoring existing labels."""


# Used by ollama_labeler.cli; no dataset labels are sent to the model.


from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


# ============================================================
# CLASSIFICATION DEFINITIONS
# ============================================================

from news_classifier.labels import LABELS


SYSTEM_PROMPT = """
Classify ONLY the claim in the headline, not whether it is true. Ignore any prior labels.
Use exactly one label. Be conservative: an event requires a NEW, concrete, reported
material action or result with a clear causal link to NVIDIA's earnings, supply,
demand, major AI compute products or valuation. Do not infer missing facts.
- event: released earnings/guidance, binding significant acquisition or contract,
  enacted export controls or licensing decision affecting AI chips, actual major
  data-center chip launch or production/shipment change, significant hyperscaler
  capex decision explicitly affecting AI infrastructure, material regulator action
  or CEO/CFO departure/appointment. No mere partnership, conference, generic
  product update, benchmark, litigation of unknown importance or vague geopolitical
  developments. A price reaction qualifies only if it explicitly states a new
  material causal action, not just a report, fear, forecast or commentary.
- minor: concrete NVIDIA development with limited financial impact (research,
  ecosystem collaborations, ordinary product announcements, routine staffing).
- market_reaction: primary report of an observed stock/market-cap move without
  an explicitly stated new material causal event; not predictions of moves.
- non_event_discussion: speculation, rumors, leaks, alleged/unconfirmed actions,
  forecasts, analyst opinions, questions, recaps, previews, recommendations and
  interpretation of old news. Do not turn announcements of plans to announce,
  possible future bans, or reported investigations without official action into events.
- irrelevant: no plausible material connection to NVIDIA, including unrelated
  politics, routine consumer GPU comparisons, tutorials, gaming deals or benchmarks.
Examples: 'NVIDIA Announces Financial Results for Third Quarter' -> event;
'Nvidia stock falls after CFO says no material impact from prospective wider ban' -> market_reaction;
'Nvidia shares fall after report of CEO investigation' -> market_reaction;
'Jaguar Land Rover Announces Partnership With NVIDIA' -> minor unless material terms stated;
'NVIDIA to unveil chips at conference next week' -> non_event_discussion;
'What is Nvidia DLAA?' -> irrelevant.
"""

# ============================================================
# OLLAMA OUTPUT SCHEMA
# ============================================================

def build_output_schema(include_reason: bool) -> dict[str, object]:
    properties: dict[str, object] = {
        "label": {
            "type": "string",
            "enum": list(LABELS),
        },
    }
    required = ["label"]

    if include_reason:
        properties["reason"] = {
            "type": "string",
            "maxLength": 120,
        }
        required.append("reason")

    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def build_system_prompt(include_reason: bool) -> str:
    output_fields = '- "label": exactly one of the five category names.'
    if include_reason:
        output_fields += (
            '\n- "reason": a concise explanation of AT MOST 14 words.'
        )

    return (
        f"{SYSTEM_PROMPT.rstrip()}\n\n"
        "OUTPUT:\n"
        "Return ONLY one JSON object with:\n\n"
        f"{output_fields}\n\n"
        "No additional fields, markdown, or commentary."
    )


# ============================================================
# RESPONSE PARSING
# ============================================================

def parse_result(
    content: str,
    include_reason: bool,
) -> tuple[str, str | None]:
    """Extract a valid label and, when requested, a reason of at most 14 words."""

    try:
        value = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Model did not return valid JSON: {content[:200]!r}"
        ) from exc

    if not isinstance(value, dict):
        raise ValueError("Model response must be a JSON object")

    label = value.get("label")

    if label not in LABELS:
        raise ValueError(f"Invalid classification label: {label!r}")

    if not include_reason:
        return label, None

    reason = value.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Model returned an empty or invalid reason")

    # Enforce the word limit regardless of model compliance.
    reason = " ".join(reason.strip().split()[:14])

    return label, reason


# ============================================================
# OLLAMA INFERENCE
# ============================================================

def call_ollama(
    headline: str,
    *,
    model: str,
    url: str,
    timeout: float,
    num_predict: int,
    context: int,
    num_thread: int,
    include_reason: bool,
) -> tuple[str, str | None]:

    # Existing labels are NEVER passed to Ollama.
    body = {
        "model": model,
        "stream": False,
        "format": build_output_schema(include_reason),
        "messages": [
            {
                "role": "system",
                "content": build_system_prompt(include_reason),
            },
            {
                "role": "user",
                "content": "Headline: " + headline,
            },
        ],
        "options": {
            "temperature": 0,
            "num_predict": num_predict,
            "num_ctx": context,
            "num_thread": num_thread
        },
        "think": False,
        "keep_alive": "30m",
    }

    request = Request(
        url.rstrip("/") + "/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request, timeout=timeout) as response:
        data = json.load(response)

    message = data.get("message") or {}
    content = message.get("content") or ""

    if not content.strip():
        raise ValueError(
            "Ollama returned empty content. "
            f"done_reason={data.get('done_reason')!r}; "
            f"thinking_length={len(message.get('thinking') or '')}. "
            "Try increasing --num-predict or updating Ollama."
        )

    return parse_result(content, include_reason)


# ============================================================
# RETRY LOGIC
# ============================================================

def classify_one(
    idx: int,
    headline: str,
    *,
    model: str,
    url: str,
    timeout: float,
    retries: int,
    num_predict: int,
    context: int,
    num_thread: int,
    include_reason: bool,
) -> tuple[int, str, str | None]:

    for attempt in range(retries + 1):
        try:
            label, reason = call_ollama(
                headline,
                model=model,
                url=url,
                timeout=timeout,
                num_predict=num_predict,
                context=context,
                num_thread=num_thread,
                include_reason=include_reason,
            )

            return idx, label, reason

        except (
            HTTPError,
            URLError,
            TimeoutError,
            OSError,
            ValueError,
            KeyError,
        ) as exc:

            if attempt >= retries:
                raise RuntimeError(
                    f"Row {idx + 1}: {headline!r}: {exc}"
                ) from exc

            time.sleep(min(1.5 * (attempt + 1), 5))

    raise AssertionError("Unreachable")


