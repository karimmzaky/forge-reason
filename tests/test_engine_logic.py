"""Pure-logic tests for FORGE's routing, voting, and grading decisions.

These are the bugs that actually shipped: a prose question answered with a
stray integer, and that integer then cached permanently. Every one of them was
a *decision* made before any model ran, so none of these tests need Ollama and
all of them run in milliseconds on a bare GitHub runner.

The rules being pinned:

  1. wants_compute() must only fire when arithmetic is genuinely required.
     A single ordinary word ("exact") must never be enough on its own.
  2. _vote() must never let a bare token outrank real prose on a prose task,
     in either input order, regardless of what verdict the grader gave it.
  3. Arithmetic must still be answered by the tool -- the guard must not
     break the case the compute path exists for.
"""
from __future__ import annotations

import pytest

from forge.engine import Attempt, Engine, wants_compute


def _engine() -> Engine:
    """A Engine with no model, memory, or network -- just the pure methods."""
    return Engine.__new__(Engine)


# --------------------------------------------------------------------------
# 1. Routing: does this task need arithmetic?
# --------------------------------------------------------------------------

# Every one of these was a real false positive at some point. The SQL and
# Traefik cases are the two that shipped broken.
PROSE_TASKS = [
    # The original failure: "exact" read as arithmetic.
    "I have a Traefik site that 404s because the subdomain has no DNS record. "
    "Give the exact fix in order.",
    # The second failure: "ORDER BY ... LIMIT 20 ... exact" all inside one window.
    "This query takes 8 seconds on 2 million rows: SELECT * FROM orders WHERE "
    "status='paid' ORDER BY created_at DESC LIMIT 20. Give the exact index and why.",
    # Ordinary engineering prose that happens to contain digits.
    "Our server returns 500 errors on 3 endpoints. Give the exact fix.",
    "Why does my fetch() return Promise pending with 2 console.logs? "
    "Explain and give the exact fix.",
    "My Python script raises 'KeyError: total' on line 42 when the JSON has "
    "3 items. Why, and give the exact fix.",
    "My nginx box returns 502 on port 8080 since yesterday. Give the exact "
    "diagnostic steps in order.",
    "A Docker container exits with code 137 after 5 minutes. Explain exactly "
    "what that means and how to fix it.",
    "My cron job runs a backup script at 3am but produces 0-byte files. Give "
    "the exact fix in order.",
    # No digits at all.
    "Write a haiku about the sea.",
    "Explain what DNS does in one sentence.",
    "Write a function that reverses a string.",
]

ARITHMETIC_TASKS = [
    "What is 1234*5678?",
    "What is 15% of 240?",
    "Compute 4839201 x 7654 exactly.",
    "What is 25 factorial (25!)? Give the exact integer.",
    "What is 17*23?",
    "Calculate 17 * 23.",
    "What is 8 divided by 2?",
    "What is the integer square root of 123456789012345?",
    "If a server handles 500 requests per second, how many in a minute?",
    "I have 3 apples. I eat one, then buy 4 more. How many do I have?",
    "Split 120 between 3 people.",
]


@pytest.mark.parametrize("task", PROSE_TASKS)
def test_prose_is_not_routed_to_compute(task: str) -> None:
    assert wants_compute(task) is False, (
        f"prose task routed to the arithmetic path: {task!r}"
    )


@pytest.mark.parametrize("task", ARITHMETIC_TASKS)
def test_arithmetic_is_routed_to_compute(task: str) -> None:
    assert wants_compute(task) is True, (
        f"genuine arithmetic missed by wants_compute: {task!r}"
    )


def test_bare_keyword_is_not_enough() -> None:
    """The regression in one line: a word alone must not imply a calculation.

    "exact" modifies a request; it never performs an operation. Requiring a
    nearby number AND operator is what stops a single word from flipping the
    route -- which is how a SQL question got answered with 200000.
    """
    assert wants_compute("Give me the exact wording of the policy.") is False
    assert wants_compute("What is the exact number of employees?") is False


# --------------------------------------------------------------------------
# 2. Voting: a bare token must never beat prose on a prose task
# --------------------------------------------------------------------------

def _attempt(text: str, verdict: str = "PASS", tool: dict | None = None) -> Attempt:
    return Attempt(text=f"<answer>{text}</answer>", model="test", verdict=verdict, tool=tool)


PROSE = (
    "This query takes 8 seconds on 2 million rows: SELECT * FROM orders WHERE "
    "status='paid' ORDER BY created_at DESC LIMIT 20. Give the exact index and why."
)
GOOD_ANSWER = (
    "Create a composite index on (status, created_at DESC) so the WHERE filter "
    "and the ORDER BY sort are both satisfied by a single index scan."
)


def test_prose_beats_bare_tool_number() -> None:
    """The exact shape of the bug: TOOL 200000 vs PASS prose.

    Verified execution normally outranks opinion, but only when the task is
    arithmetic. Otherwise the demotion must apply.
    """
    engine = _engine()
    poison = _attempt("200000", verdict="TOOL", tool={"kind": "calc-fallback"})
    prose = _attempt(GOOD_ANSWER, verdict="PASS")

    assert engine._vote([poison, prose], task=PROSE).answer.startswith("Create a composite")


def test_prose_beats_bare_tool_number_reversed() -> None:
    """Order must not matter -- the old length tiebreak made it matter."""
    engine = _engine()
    poison = _attempt("200000", verdict="TOOL", tool={"kind": "calc-fallback"})
    prose = _attempt(GOOD_ANSWER, verdict="PASS")

    assert engine._vote([prose, poison], task=PROSE).answer.startswith("Create a composite")


def test_arithmetic_still_prefers_the_tool() -> None:
    """The guard must not break the case the compute path exists for."""
    engine = _engine()
    task = "What is 1234*5678? Answer with just the number."
    tool = _attempt("7006652", verdict="TOOL", tool={"kind": "calc"})
    opinion = _attempt("The answer is roughly seven million, by my estimate.", verdict="PASS")

    assert engine._vote([tool, opinion], task=task).answer == "7006652"


def test_bare_token_never_wins_on_a_long_prose_task() -> None:
    """A one-character answer to a long request is a failure, not a concise win."""
    engine = _engine()
    long_task = (
        "Our production Traefik instance returns 404 for a newly added subdomain "
        "and the certificate is self-signed. Walk through the diagnosis in order "
        "and give the exact fix."
    )
    token = _attempt("1", verdict="PASS")
    prose = _attempt(GOOD_ANSWER, verdict="PASS")

    for order in ([token, prose], [prose, token]):
        assert engine._vote(order, task=long_task).answer == GOOD_ANSWER


def test_vote_without_task_argument_still_works() -> None:
    """_vote is called internally; the task parameter must stay optional."""
    engine = _engine()
    a = _attempt("391", verdict="TOOL", tool={"kind": "calc"})
    b = _attempt("391", verdict="PASS")
    assert engine._vote([a, b]).answer == "391"


# --------------------------------------------------------------------------
# 3. Classification: task shape drives the pipeline
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "task,expected",
    [
        ("Why does this Python script raise a KeyError?", "code"),
        ("Write a SQL query to join two tables.", "code"),
        ("Calculate the integral of x^2.", "math"),
        ("Compare Postgres and MySQL for this workload.", "analysis"),
        ("Write a short email declining the meeting.", "write"),
        ("What is the capital of France?", "general"),
    ],
)
def test_classify(task: str, expected: str) -> None:
    from forge.engine import classify

    assert classify(task) == expected
