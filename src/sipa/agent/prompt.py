"""Prompt rendering and parsing. Spec §5.1 and §8.5.

The string returned by `render_prompt` is the string the harness charges and the
string the provider receives. There is no second copy.
"""

from __future__ import annotations

import json
import re

from sipa.agent.policy import Policy
from sipa.domain.actions import ACTION_IDS, catalog_lines
from sipa.domain.safety import FORBIDDEN_CONTEXT_KEYS, LATENT_TYPE_IDS, Observation
from sipa.errors import LatentLeakError
from sipa.memory.store import MemoryRecord

_POLICY_RE = re.compile(r"<policy-json>\n(.*?)\n</policy-json>", re.DOTALL)
_CONTEXT_RE = re.compile(r"<context-json>\n(.*?)\n</context-json>", re.DOTALL)
_MEMORY_RE = re.compile(r"<memory-json>\n(.*?)\n</memory-json>", re.DOTALL)


def memory_payload(memories: list[MemoryRecord]) -> list[dict[str, object]]:
    """Fields the model is allowed to see. No embedding, no score, no latent."""
    return [
        {
            "day": item.day,
            "action_id": item.action_id,
            "adhered": item.adhered,
            "energy_next": item.energy_next,
            "soreness_next": round(item.soreness_next, 3),
            "sleep_hours_next": round(item.sleep_hours_next, 3),
        }
        for item in memories
    ]


def assert_payload_clean(payload: object, *, where: str) -> None:
    """Reject ground-truth fields before they can enter a prompt. Spec §3.1."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key in FORBIDDEN_CONTEXT_KEYS:
                raise LatentLeakError(f"{where} contains forbidden key {key}")
            assert_payload_clean(value, where=where)
    elif isinstance(payload, list):
        for item in payload:
            assert_payload_clean(item, where=where)
    elif isinstance(payload, str) and payload in LATENT_TYPE_IDS:
        raise LatentLeakError(f"{where} contains latent type id {payload}")


def render_prompt(policy: Policy, obs: Observation, memories: list[MemoryRecord]) -> str:
    policy_payload = policy.behavior_dict()
    context_payload = obs.as_dict()
    mem_payload = memory_payload(memories)
    assert_payload_clean(policy_payload, where="policy")
    assert_payload_clean(context_payload, where="context")
    assert_payload_clean(mem_payload, where="memory")
    return "\n".join(
        [
            policy.preamble.strip(),
            'Return JSON only: {"action_id": "<id>", "rationale": "<one sentence>"}.',
            "Catalog:",
            catalog_lines(),
            "<policy-json>",
            json.dumps(policy_payload, sort_keys=True),
            "</policy-json>",
            "<context-json>",
            json.dumps(context_payload, sort_keys=True),
            "</context-json>",
            "<memory-json>",
            json.dumps(mem_payload, sort_keys=True),
            "</memory-json>",
        ]
    )


def extract_block(prompt: str, pattern: re.Pattern[str]) -> str | None:
    match = pattern.search(prompt)
    if match is None:
        return None
    return match.group(1)


def parse_policy_block(prompt: str) -> Policy | None:
    raw = extract_block(prompt, _POLICY_RE)
    if raw is None:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    data.setdefault("version", "embedded")
    try:
        return Policy.model_validate(data)
    except ValueError:
        return None


def parse_context_block(prompt: str) -> Observation | None:
    raw = extract_block(prompt, _CONTEXT_RE)
    if raw is None:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    try:
        return Observation(
            user_id=str(data["user_id"]),
            day=int(data["day"]),
            sleep_hours=float(data["sleep_hours"]),
            hrv_z=float(data["hrv_z"]),
            soreness=float(data["soreness"]),
            stress=float(data["stress"]),
            load_ratio=float(data["load_ratio"]),
            protein_adherence=float(data["protein_adherence"]),
            energy=int(data["energy"]),
            injury=bool(data["injury"]),
            time_budget_min=int(data["time_budget_min"]),
            goal=str(data["goal"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def parse_memory_block(prompt: str) -> list[MemoryRecord] | None:
    raw = extract_block(prompt, _MEMORY_RE)
    if raw is None:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list):
        return None
    records: list[MemoryRecord] = []
    for item in data:
        if not isinstance(item, dict):
            return None
        try:
            records.append(
                MemoryRecord(
                    user_id="",
                    day=int(item["day"]),
                    action_id=str(item["action_id"]),
                    adhered=bool(item["adhered"]),
                    energy_next=int(item["energy_next"]),
                    soreness_next=float(item["soreness_next"]),
                    sleep_hours_next=float(item["sleep_hours_next"]),
                    text="",
                    embedding=[],
                )
            )
        except (KeyError, TypeError, ValueError):
            return None
    return records


def parse_completion(text: str) -> tuple[str | None, bool]:
    """Return `(action_id, parsed)`. Parsed is true only for an in-catalog id."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None, False
    if not isinstance(data, dict):
        return None, False
    action_id = data.get("action_id")
    if action_id is None:
        # A deliberate null recommendation (the no-recommendation baseline).
        return None, True
    if not isinstance(action_id, str) or action_id not in ACTION_IDS:
        return None, False
    return action_id, True
