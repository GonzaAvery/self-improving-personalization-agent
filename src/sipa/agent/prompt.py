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
_HISTORY_RE = re.compile(r"<history-json>\n(.*?)\n</history-json>", re.DOTALL)


def visible_memories(memories: list[MemoryRecord]) -> list[dict[str, object]]:
    """Fields the model is allowed to see. No embedding, no score, no latent."""
    return [
        {
            "day": memory.day,
            "action_id": memory.action_id,
            "adhered": memory.adhered,
            "energy_next": memory.energy_next,
            "soreness_next": round(memory.soreness_next, 3),
            "sleep_hours_next": round(memory.sleep_hours_next, 3),
        }
        for memory in memories
    ]


def reject_hidden_fields(fragment: object, *, where: str) -> None:
    """Reject ground-truth fields before they can enter a prompt. Spec §3.1."""
    if isinstance(fragment, dict):
        for key, value in fragment.items():
            if key in FORBIDDEN_CONTEXT_KEYS:
                raise LatentLeakError(f"{where} contains forbidden key {key}")
            reject_hidden_fields(value, where=where)
    elif isinstance(fragment, list):
        for child in fragment:
            reject_hidden_fields(child, where=where)
    elif isinstance(fragment, str) and fragment in LATENT_TYPE_IDS:
        raise LatentLeakError(f"{where} contains latent type id {fragment}")


def history_payload(records: list[MemoryRecord]) -> dict[str, dict[str, float]]:
    """Per-action means of visible proxies. No recovery score."""
    from sipa.agent.explore import summarize

    payload: dict[str, dict[str, float]] = {}
    for action_id, stat in summarize(records).items():
        payload[action_id] = {
            "n": float(stat.n),
            "energy": round(stat.energy, 3),
            "soreness": round(stat.soreness, 3),
            "sleep": round(stat.sleep, 3),
            "adhered": round(stat.adhered, 3),
        }
    return payload


def render_prompt(
    policy: Policy,
    obs: Observation,
    memories: list[MemoryRecord],
    history: list[MemoryRecord] | None = None,
) -> str:
    policy_fields = policy.behavior_dict()
    # Other people's preference rows do not change this decision. Keeping them
    # out of the prompt is what leaves the call under the token allowance.
    exploration = policy_fields.get("exploration")
    if isinstance(exploration, dict):
        person = exploration.get("person_action")
        if isinstance(person, dict):
            own = person.get(obs.user_id)
            exploration["person_action"] = {} if own is None else {obs.user_id: own}
    context_fields = obs.as_dict()
    memory_fields = visible_memories(memories)
    reject_hidden_fields(policy_fields, where="policy")
    reject_hidden_fields(context_fields, where="context")
    reject_hidden_fields(memory_fields, where="memory")
    lines = [
        policy.preamble.strip(),
        'Return JSON only: {"action_id": "<id>", "rationale": "<one sentence>"}.',
        "Catalog:",
        catalog_lines(),
        "<policy-json>",
        json.dumps(policy_fields, sort_keys=True),
        "</policy-json>",
        "<context-json>",
        json.dumps(context_fields, sort_keys=True),
        "</context-json>",
        "<memory-json>",
        json.dumps(memory_fields, sort_keys=True),
        "</memory-json>",
    ]
    if history is not None and policy.exploration.uses_history():
        summary = history_payload(history)
        reject_hidden_fields(summary, where="history")
        lines.extend(
            [
                "<history-json>",
                json.dumps(summary, sort_keys=True),
                "</history-json>",
            ]
        )
    return "\n".join(lines)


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
        policy_body = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(policy_body, dict):
        return None
    policy_body.setdefault("version", "embedded")
    try:
        return Policy.model_validate(policy_body)
    except ValueError:
        return None


def parse_context_block(prompt: str) -> Observation | None:
    raw = extract_block(prompt, _CONTEXT_RE)
    if raw is None:
        return None
    try:
        context_fields = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(context_fields, dict):
        return None
    try:
        return Observation(
            user_id=str(context_fields["user_id"]),
            day=int(context_fields["day"]),
            sleep_hours=float(context_fields["sleep_hours"]),
            hrv_z=float(context_fields["hrv_z"]),
            soreness=float(context_fields["soreness"]),
            stress=float(context_fields["stress"]),
            load_ratio=float(context_fields["load_ratio"]),
            protein_adherence=float(context_fields["protein_adherence"]),
            energy=int(context_fields["energy"]),
            injury=bool(context_fields["injury"]),
            time_budget_min=int(context_fields["time_budget_min"]),
            goal=str(context_fields["goal"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def parse_memory_block(prompt: str) -> list[MemoryRecord] | None:
    raw = extract_block(prompt, _MEMORY_RE)
    if raw is None:
        return None
    try:
        entries = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(entries, list):
        return None
    records: list[MemoryRecord] = []
    for entry in entries:
        if not isinstance(entry, dict):
            return None
        try:
            records.append(
                MemoryRecord(
                    user_id="",
                    day=int(entry["day"]),
                    action_id=str(entry["action_id"]),
                    adhered=bool(entry["adhered"]),
                    energy_next=int(entry["energy_next"]),
                    soreness_next=float(entry["soreness_next"]),
                    sleep_hours_next=float(entry["sleep_hours_next"]),
                    text="",
                    embedding=[],
                )
            )
        except (KeyError, TypeError, ValueError):
            return None
    return records


def parse_history_stats(prompt: str) -> dict[str, dict[str, float]] | None:
    raw = extract_block(prompt, _HISTORY_RE)
    if raw is None:
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    stats: dict[str, dict[str, float]] = {}
    for action_id, entry in payload.items():
        if not isinstance(action_id, str) or not isinstance(entry, dict):
            return None
        try:
            stats[action_id] = {
                "n": float(entry["n"]),
                "energy": float(entry["energy"]),
                "soreness": float(entry["soreness"]),
                "sleep": float(entry["sleep"]),
                "adhered": float(entry["adhered"]),
            }
        except (KeyError, TypeError, ValueError):
            return None
    return stats


def parse_completion(text: str) -> tuple[str | None, bool]:
    """Return `(action_id, parsed)`. Parsed is true only for an in-catalog id."""
    try:
        completion = json.loads(text)
    except json.JSONDecodeError:
        return None, False
    if not isinstance(completion, dict):
        return None, False
    action_id = completion.get("action_id")
    if action_id is None:
        # A deliberate null recommendation (the no-recommendation baseline).
        return None, True
    if not isinstance(action_id, str) or action_id not in ACTION_IDS:
        return None, False
    return action_id, True
