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
    # A hyphen inside a word is punctuation, not subtraction. This one shipped
    # broken: "interest" plus the "-" in "10-year-old" read as an operation and
    # the question was answered with a bare "10.25".
    "Explain how compound interest works to a 10-year-old, using 100 riyals "
    "as the example.",
    # Weak words in ordinary prose, digits present but no operation.
    "We need to split traffic between 2 nginx upstreams during a deploy "
    "without downtime. Give the exact config.",
    "How do I share a 500MB Docker image with a teammate who has no registry "
    "access?",
    "Postgres 14 keeps choosing a seq scan on a 3 million row table despite an "
    "index. Give the exact reason and the exact fix.",
    # --- second-generation adversarial cases ---------------------------------
    # Each of these contains digits, a math-sounding word, or both, and each
    # is genuinely a question about systems rather than a sum.
    "How do I compute the md5 checksum of a 500MB file in Python?",
    "Explain what a 404 means to a 10-year-old.",
    "Split the monolith into 3 services without downtime. Give the exact plan.",
    "Why does my request take 2 seconds instead of 200ms? Explain and give the exact fix.",
    "What is the difference between HTTP 500 and 502? Give the exact answer.",
    "Interest rates rose 5% this year in the 3 major economies. Explain why "
    "that matters for mortgages.",
    "Set up a TLS certificate for 2 domains on nginx. Give the exact config.",
    "How many of the 12 pods on 3 nodes failed? Give the exact kubectl command.",
    "What percentage of my 4 servers are on the 3 failing racks? Explain the impact.",
    "Share the 500GB dataset with 3 colleagues without a registry. Explain the steps.",
    "Write a systemd unit that restarts a service after 3 failures.",
    "What is the exact reason my 2 replicas disagree on port 8080?",
    "Give me the exact syntax for a for loop over 10 items in bash.",
    "My app uses 1.5GB of RAM and keeps getting OOM-killed at 2GB. Explain why.",
    "What is 5x latency amplification in a 3-tier call chain? Explain the effect.",
    "Describe how a 4-node cluster elects a leader.",
    "How do I migrate 200 tables to a new schema without downtime? Explain the approach.",
    "Compare 2 approaches to rate limiting at 10000 rps. Explain the tradeoffs.",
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
    "Compute the interest on 1000 at 5% for 3 years.",
    # --- shapes the inverted predicate must not break -----------------------
    # Bare expressions, spelled operators, and apostrophe contractions.
    "9876*5432",
    "12.5% of 800",
    "45*12",
    "What's 7 * 8?",
    "2+2",
    "What is 1000000 divided by 37?",
    "Calculate 2^32.",
    "What is 100 - 37?",
    "Round 2364.33 to 2 decimal places.",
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


@pytest.mark.parametrize(
    "fragment,expected",
    [
        # Hyphens and slashes inside words or paths are punctuation, not operators.
        ("10-year-old, usi", False),
        ("state-of-the-art 3-tier", False),
        ("see /etc/passwd here", False),
        # Real arithmetic must still be recognised.
        ("120 between 3 people", True),
        ("3 times 4 apples", True),
        ("2 * 5 and more", True),
    ],
)
def test_real_operation_detection(fragment: str, expected: bool) -> None:
    """The operator test must require a digit-operator-digit shape.

    A bare character test counted the hyphen in "10-year-old" as subtraction,
    which is how a question about compound interest got answered with 10.25.
    """
    from forge.engine import _has_real_operation

    assert _has_real_operation(fragment) is expected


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


# --------------------------------------------------------------------------
# 4. Word problems that are arithmetic but name no operation
#
# Regression, found by asking FORGE the same sum two ways. The eval wording
# ("What is 1000 compounded at 7.5% annually...") routed to the calculator,
# but the natural phrasing ("If I invest 1000 at 7.5% annual interest
# compounded yearly...") did not -- and the model, doing it by hand, returned
# 2381.79 instead of 2381.78. The tool would never make that error.
#
# These tests pin the shapes that were missing. The negative cases matter
# just as much: "explain compound interest" must stay prose.
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "task",
    [
        # compound growth, stated several ordinary ways
        "If I invest 1000 riyals at 7.5% annual interest compounded yearly for 12 years, what is the final amount?",
        "What is 1000 compounded at 7.5% annually for 12 years? Give the amount to two decimal places.",
        "500 riyals grows at 5% per year, compounded. What do I have after 10 years?",
        "Compute 25000 compounded at 3.2% for 20 years.",
        # integral powers
        "What is 2 to the power 40? Give the exact integer.",
        "What is 3 to the power 23?",
        "What is 5 raised to the power 12?",
        "What is 7 to the power of 9?",
    ],
)
def test_arithmetic_word_problems_route_to_the_tool(task: str) -> None:
    from forge.engine import wants_compute

    assert wants_compute(task) is True


@pytest.mark.parametrize(
    "task",
    [
        # asking what a concept *is* is prose, even with a number present
        "Explain how compound interest works to a 10-year-old using 100 riyals as an example.",
        "What does compound interest mean?",
        "Explain why 1000 riyals grows over 12 years.",
        "What is the difference between compound and simple interest on 1000 riyals?",
        # powers discussed, not computed
        "Why does raising a number to a power grow so fast?",
        # the older prose traps must not regress
        "What is the difference between TCP and UDP?",
        "How many of the 12 pods on 3 nodes failed?",
        "What are your thoughts on interest rates in 2027?",
    ],
)
def test_concept_questions_stay_prose(task: str) -> None:
    from forge.engine import wants_compute

    assert wants_compute(task) is False
