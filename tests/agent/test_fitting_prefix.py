"""Contract tests for the linear compaction candidate scan (HKUDS/nanobot#7578).

`_fitting_prefix` used to re-tokenize the remaining transcript for every rejected
boundary (O(boundaries x transcript)) and additionally rejected a split whenever the
retained tail did not fit the same budget, which made progress impossible for sessions
far above the budget. These tests pin the bounded scan, the absent tail filter and
parity with a brute-force reference.
"""

from __future__ import annotations

import math
import time

import pytest

from nanobot.agent import memory as mem
from nanobot.agent.context_governance import ContextGovernor


class _Runtime:
    provider = None
    model = "test-model"


def _rows(count: int, chunk: int = 400) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = [{"role": "system", "content": "system prompt"}]
    text = "wort " * (chunk // 5)
    for i in range(count):
        rows.append({"role": "user", "content": f"frage {i} {text}"})
        rows.append({"role": "assistant", "content": f"antwort {i} {text}"})
    return rows


def _brute_force_prefix(rows: list[dict[str, object]], budget: int) -> int | None:
    """Reference: longest legal split whose archive request fits, no tail filter."""
    ends = mem._candidate_ends(rows)  # type: ignore[arg-type]
    assert ends is not None
    for end in reversed(ends):
        prefix = ContextGovernor.merge_adjacent_users(rows[:end])  # type: ignore[arg-type]
        instruction = mem._archive_instruction(sum(m["role"] != "system" for m in prefix))
        tokens, _ = mem.estimate_prompt_tokens_chain(
            None, "test-model", [*prefix, instruction], [],  # type: ignore[list-item]
        )
        if tokens <= budget:
            return end
    return None


def test_matches_brute_force_on_small_transcript() -> None:
    rows = _rows(12)
    total = mem.estimate_prompt_tokens(rows)  # type: ignore[arg-type]
    for fraction in (0.2, 0.35, 0.5, 0.8):
        budget = int(total * fraction)
        assert mem._fitting_prefix(rows, _Runtime(), [], budget) == _brute_force_prefix(rows, budget)


def test_oversized_tail_no_longer_rejects_a_fitting_split() -> None:
    # The retained tail is far above the budget although no single message is: before the
    # fix the tail check returned None instead of splitting, so such a session could never
    # be compacted at all. Multi-round compaction shrinks the tail in later rounds.
    rows = _rows(10) + _rows(120)[1:]
    total = mem.estimate_prompt_tokens(rows)  # type: ignore[arg-type]
    budget = int(total * 0.25)

    end = mem._fitting_prefix(rows, _Runtime(), [], budget)

    assert end is not None
    tail = mem.estimate_prompt_tokens(rows[end:])  # type: ignore[arg-type]
    assert tail > budget, "this case only proves something when the tail is oversized"
    largest = max(mem.estimate_message_tokens(row) for row in rows)  # type: ignore[arg-type]
    assert largest < budget, "no single message is oversized here"


def test_single_message_above_budget_returns_none() -> None:
    rows = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "riesig " * 200_000},
        {"role": "assistant", "content": "ok"},
    ]
    assert mem._fitting_prefix(rows, _Runtime(), [], 240_000) is None


def test_no_candidate_ends_and_empty_budget() -> None:
    assert mem._fitting_prefix([{"role": "assistant", "content": "x"}], _Runtime(), [], 1000) is None
    assert mem._fitting_prefix(_rows(3), _Runtime(), [], 0) is None


def test_never_splits_inside_a_tool_exchange() -> None:
    rows: list[dict[str, object]] = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "frage " * 500},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "exec", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "exec", "content": "ausgabe " * 500},
        {"role": "assistant", "content": "antwort " * 500},
    ]
    total = mem.estimate_prompt_tokens(rows)  # type: ignore[arg-type]
    for fraction in (0.3, 0.6, 0.9):
        end = mem._fitting_prefix(rows, _Runtime(), [], int(total * fraction))
        assert end is None or end != 3, "a split must not separate a tool call from its result"


def test_scan_is_bounded_and_verifies_the_accepted_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    original = mem.estimate_prompt_tokens_chain

    def counting(*args: object, **kwargs: object):
        calls.append(1)
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(mem, "estimate_prompt_tokens_chain", counting)

    rows = _rows(1200)  # ~2402 messages, roughly 0.4 M tokens
    total = sum(mem.estimate_message_tokens(row) for row in rows)  # type: ignore[arg-type]
    budget = 60_000

    started = time.monotonic()
    end = mem._fitting_prefix(rows, _Runtime(), [], budget)
    elapsed = time.monotonic() - started

    assert total > 8 * budget, "the transcript has to be far above the budget"
    assert end is not None
    exact, _ = mem.estimate_prompt_tokens_chain(
        None,
        "test-model",
        [*ContextGovernor.merge_adjacent_users(rows[:end]), mem._archive_instruction(end)],  # type: ignore[arg-type]
        [],
    )
    assert math.ceil(exact) <= budget
    # Bounded: the old quadratic scan issued one exact count per rejected boundary (hundreds
    # here). The remaining checks only cover the narrow band just above the budget.
    assert len(calls) <= mem._FITTING_PREFIX_QUICK_CHECKS + 12, f"exact counts: {len(calls)}"
    assert elapsed < 20.0, f"scan took {elapsed:.1f}s"
