"""Token ledger and the equal-cap gate. Spec §8.

Charges are `max(measured, reported)` on the exact strings. A provider that
reports a smaller usage is recorded and ignored for the purpose of shrinking
the bill. The ledger never charges past the cap: an overrun fills the cap and
the caller discards the answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sipa.errors import UnequalBudgetError
from sipa.llm.provider import LLMProvider, LLMResponse
from sipa.llm.tokens import TokenAccountant


def budget_cap(n_users: int, split_end: int, per_call_allowance: int) -> int:
    """Spec §8.2. Warm-up days are inside `[0, split_end)` and are included."""
    if n_users < 1 or split_end < 1 or per_call_allowance < 1:
        raise UnequalBudgetError("budget terms must be positive")
    return n_users * split_end * per_call_allowance


def require_equal_caps(*caps: int) -> int:
    """Refuse a comparison before any episode runs. Spec §8.1."""
    if not caps:
        raise UnequalBudgetError("no caps to compare")
    if any(cap <= 0 for cap in caps):
        raise UnequalBudgetError(f"caps must be positive, got {caps}")
    if len(set(caps)) != 1:
        raise UnequalBudgetError(f"refusing unequal token caps: {caps}")
    return caps[0]


@dataclass
class BudgetLedger:
    total: int
    accountant: TokenAccountant
    charged: int = 0
    underreport_events: int = 0
    calls: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def remaining(self) -> int:
        return self.total - self.charged

    def _note_underreport(self, side: str, reported: int, measured: int) -> None:
        if reported < measured:
            self.underreport_events += 1
            self.notes.append(f"underreport_{side}:{reported}<{measured}")

    def charge(self, measured: int, reported: int | None) -> int:
        amount = measured if reported is None else max(measured, reported)
        if reported is not None:
            self._note_underreport("tokens", reported, measured)
        if amount < 0:
            raise UnequalBudgetError("negative token charge")
        self.charged += amount
        if self.charged > self.total:
            self.charged = self.total
            return amount
        return amount


@dataclass(frozen=True)
class ChargedReply:
    text: str | None
    abstain: bool
    input_tokens: int
    output_tokens: int


def guarded_complete(
    provider: LLMProvider,
    ledger: BudgetLedger,
    prompt: str,
    *,
    max_output_tokens: int,
) -> ChargedReply:
    """Charge the exact prompt, call at most once, discard an answer that does not fit.

    Spec §8.4–§8.7.
    """
    measured_in = ledger.accountant.count(prompt)
    # The call has to return at least one token of output to be worth making.
    # If even the prompt does not fit, do not call and do not charge.
    if ledger.charged + measured_in + 1 > ledger.total:
        return ChargedReply(text=None, abstain=True, input_tokens=0, output_tokens=0)
    response = provider.complete(prompt, max_output_tokens=max_output_tokens)
    ledger.calls += 1
    return _charge_response(ledger, prompt, response, measured_in)


def charge_transcript(ledger: BudgetLedger, input_text: str, output_text: str) -> ChargedReply:
    """Charge a non-LLM arm for the transcript it actually used. Spec §8.12."""
    measured_in = ledger.accountant.count(input_text)
    measured_out = ledger.accountant.count(output_text)
    if ledger.charged + measured_in + measured_out > ledger.total:
        if ledger.charged + measured_in + 1 > ledger.total:
            return ChargedReply(text=None, abstain=True, input_tokens=0, output_tokens=0)
        ledger.charged = ledger.total
        return ChargedReply(
            text=None, abstain=True, input_tokens=measured_in, output_tokens=measured_out
        )
    ledger.charged += measured_in + measured_out
    return ChargedReply(
        text=output_text,
        abstain=False,
        input_tokens=measured_in,
        output_tokens=measured_out,
    )


def _charge_response(
    ledger: BudgetLedger,
    prompt: str,
    response: LLMResponse,
    measured_in: int,
) -> ChargedReply:
    # The charged input is the prompt we actually passed. A reported figure can
    # only raise the charge, never lower it, and cannot point at a different string.
    del prompt
    measured_out = ledger.accountant.count(response.text)
    if response.reported_prompt_tokens is not None:
        ledger._note_underreport("prompt", response.reported_prompt_tokens, measured_in)
    if response.reported_completion_tokens is not None:
        ledger._note_underreport("completion", response.reported_completion_tokens, measured_out)
    in_tokens = (
        measured_in
        if response.reported_prompt_tokens is None
        else max(measured_in, response.reported_prompt_tokens)
    )
    out_tokens = (
        measured_out
        if response.reported_completion_tokens is None
        else max(measured_out, response.reported_completion_tokens)
    )
    if ledger.charged + in_tokens + out_tokens > ledger.total:
        ledger.charged = ledger.total
        return ChargedReply(
            text=None, abstain=True, input_tokens=in_tokens, output_tokens=out_tokens
        )
    ledger.charged += in_tokens + out_tokens
    return ChargedReply(
        text=response.text,
        abstain=False,
        input_tokens=in_tokens,
        output_tokens=out_tokens,
    )
