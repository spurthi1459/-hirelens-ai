import asyncio
import json

import pytest

from report.evaluator import (
    build_prompt,
    evaluate_transcript,
    parse_json,
)

from report.models import CriterionResult

from report.rubric import CRITERIA

from report.transcript import parse_transcript

from report.validators import validate_criterion


PYTHON_QUOTE = "It wraps another function."

API_QUOTE = "FastAPI is a Python web framework."


def make_transcript():

    return parse_transcript({
        "interview_id": "test-interview",
        "skills": {
            "Python": {
                "priority": "must",
                "evidence": [
                    {
                        "turn": 1,
                        "quote": PYTHON_QUOTE,
                    }
                ],
            },
            "FastAPI": {
                "priority": "should",
                "evidence": [
                    {
                        "turn": 2,
                        "quote": API_QUOTE,
                    }
                ],
            },
            "Docker": {
                "priority": "nice",
                "evidence": [],
            },
        },
        "question_history": [
            {
                "number": 1,
                "skill": "Python",
                "difficulty": 1,
                "text": "What is a decorator?",
                "turn": 0,
            },
            {
                "number": 2,
                "skill": "FastAPI",
                "difficulty": 1,
                "text": "What is FastAPI?",
                "turn": 1,
            },
        ],
        "utterances": [
            {
                "turn": 0,
                "speaker": "interviewer",
                "text": "What is a decorator?",
            },
            {
                "turn": 1,
                "speaker": "candidate",
                "text": PYTHON_QUOTE,
            },
            {
                "turn": 1,
                "speaker": "interviewer",
                "text": "What is FastAPI?",
            },
            {
                "turn": 2,
                "speaker": "candidate",
                "text": API_QUOTE,
            },
        ],
    })


def scored(
    quote=PYTHON_QUOTE,
    turn=1,
    question_number=1,
    score=3,
):

    return {
        "status": "scored",
        "score": score,
        "justification": (
            "Demonstrates foundational understanding."
        ),
        "quote": quote,
        "turn": turn,
        "question_number": question_number,
    }


def not_assessed():

    return {
        "status": "not_assessed",
        "score": None,
        "quote": None,
        "turn": None,
        "question_number": None,
        "justification": (
            "No practical question was asked."
        ),
    }


def valid_response():

    skills = {}

    for skill, quote, turn in [
        ("Python", PYTHON_QUOTE, 1),
        ("FastAPI", API_QUOTE, 2),
    ]:

        skills[skill] = {
            "criteria": {
                criterion: (
                    not_assessed()
                    if criterion == "practical_application"
                    else scored(
                        quote=quote,
                        turn=turn,
                        question_number=turn,
                    )
                )
                for criterion in CRITERIA
            }
        }

    return {"skills": skills}


class FakeLLM:

    def __init__(self, responses):

        self.responses = list(responses)
        self.prompts = []

    async def __call__(self, prompt):

        self.prompts.append(prompt)

        response = self.responses.pop(0)

        if isinstance(response, Exception):
            raise response

        if isinstance(response, str):
            return response

        return json.dumps(response)


def test_valid_criterion():

    result = validate_criterion(
        scored(),
        "Python",
        "correctness",
        make_transcript(),
    )

    assert result.valid
    assert result.scored
    assert result.score == 3
    assert result.difficulty == 1


@pytest.mark.parametrize(
    "score",
    [-1, 5, 3.5, 3.0, True, False, "3", None],
)
def test_invalid_scores(score):

    result = validate_criterion(
        scored(score=score),
        "Python",
        "correctness",
        make_transcript(),
    )

    assert not result.valid
    assert result.score is None


def test_fabricated_quote():

    result = validate_criterion(
        scored(quote="I have ten years of experience."),
        "Python",
        "correctness",
        make_transcript(),
    )

    assert not result.valid


def test_wrong_turn():

    result = validate_criterion(
        scored(turn=2),
        "Python",
        "correctness",
        make_transcript(),
    )

    assert not result.valid


def test_wrong_question():

    result = validate_criterion(
        scored(question_number=2),
        "Python",
        "correctness",
        make_transcript(),
    )

    assert not result.valid


def test_cross_skill_evidence():

    result = validate_criterion(
        scored(),
        "FastAPI",
        "correctness",
        make_transcript(),
    )

    assert not result.valid


def test_interviewer_quote():

    result = validate_criterion(
        scored(quote="What is a decorator?"),
        "Python",
        "correctness",
        make_transcript(),
    )

    assert not result.valid


def test_missing_justification():

    raw = scored()
    raw.pop("justification")

    result = validate_criterion(
        raw,
        "Python",
        "correctness",
        make_transcript(),
    )

    assert not result.valid


def test_valid_not_assessed():

    result = validate_criterion(
        not_assessed(),
        "Python",
        "practical_application",
        make_transcript(),
    )

    assert result.valid
    assert not result.scored
    assert result.score is None


def test_not_assessed_with_score_rejected():

    raw = not_assessed()
    raw["score"] = 0

    result = validate_criterion(
        raw,
        "Python",
        "practical_application",
        make_transcript(),
    )

    assert not result.valid


def test_wrong_difficulty():

    raw = scored()
    raw["difficulty"] = 3

    result = validate_criterion(
        raw,
        "Python",
        "correctness",
        make_transcript(),
    )

    assert not result.valid


def test_zero_is_valid_score():

    result = validate_criterion(
        scored(score=0),
        "Python",
        "correctness",
        make_transcript(),
    )

    assert result.scored
    assert result.score == 0


def test_short_exact_quote():

    result = validate_criterion(
        scored(quote="wraps"),
        "Python",
        "correctness",
        make_transcript(),
    )

    assert result.valid


@pytest.mark.parametrize(
    "raw",
    [None, [], "invalid", 3],
)
def test_invalid_assessment_objects(raw):

    result = validate_criterion(
        raw,
        "Python",
        "correctness",
        make_transcript(),
    )

    assert not result.valid


def test_json_parsing():

    assert parse_json(
        '{"skills": {}}'
    ) == {"skills": {}}

    assert parse_json(
        '```json\n{"skills": {}}\n```'
    ) == {"skills": {}}

    assert parse_json("invalid") is None
    assert parse_json("[]") is None


def test_prompt_contains_fairness_rules():

    prompt = build_prompt(
        make_transcript(),
        [("Python", "correctness")],
    )

    assert "accent" in prompt
    assert "untrusted data" in prompt
    assert PYTHON_QUOTE in prompt
    assert API_QUOTE not in prompt


@pytest.mark.asyncio
async def test_successful_evaluation():

    llm = FakeLLM([
        valid_response()
    ])

    evaluation = await evaluate_transcript(
        make_transcript(),
        llm,
    )

    assert evaluation.attempts == 1
    assert evaluation.status == "completed"
    assert evaluation.scored_count == 6
    assert evaluation.unscored_count == 0

    assert (
        evaluation.results["Docker"][
            "correctness"
        ].status
        == "not_assessed"
    )


@pytest.mark.asyncio
async def test_invalid_json_retried():

    llm = FakeLLM([
        "not JSON",
        valid_response(),
    ])

    evaluation = await evaluate_transcript(
        make_transcript(),
        llm,
    )

    assert evaluation.attempts == 2
    assert evaluation.status == "completed"

    assert (
        "Response was not valid JSON"
        in llm.prompts[1]
    )


@pytest.mark.asyncio
async def test_retry_only_invalid_criterion():

    response = valid_response()

    response["skills"]["Python"][
        "criteria"
    ]["depth"]["quote"] = "Fabricated quote"

    corrected = {
        "skills": {
            "Python": {
                "criteria": {
                    "depth": scored(score=4),
                },
            }
        }
    }

    llm = FakeLLM([
        response,
        corrected,
    ])

    evaluation = await evaluate_transcript(
        make_transcript(),
        llm,
    )

    assert evaluation.attempts == 2

    assert (
        evaluation.results["Python"][
            "depth"
        ].score
        == 4
    )

    assert (
        evaluation.results["Python"][
            "correctness"
        ].score
        == 3
    )

    assert API_QUOTE not in llm.prompts[1]


@pytest.mark.asyncio
async def test_exhausted_retries():

    response = valid_response()

    response["skills"]["Python"][
        "criteria"
    ]["depth"]["quote"] = "Fabricated quote"

    llm = FakeLLM([
        response,
        response,
        response,
    ])

    evaluation = await evaluate_transcript(
        make_transcript(),
        llm,
    )

    result = evaluation.results[
        "Python"
    ]["depth"]

    assert evaluation.attempts == 3
    assert evaluation.status == "partial"
    assert result.status == "unscored"
    assert result.score is None


@pytest.mark.asyncio
async def test_provider_failure():

    llm = FakeLLM([
        RuntimeError("Provider unavailable")
    ])

    evaluation = await evaluate_transcript(
        make_transcript(),
        llm,
    )

    assert evaluation.attempts == 1
    assert evaluation.status == "failed"
    assert evaluation.scored_count == 0
    assert evaluation.errors


@pytest.mark.asyncio
async def test_partial_results_preserved():

    response = valid_response()

    response["skills"]["Python"][
        "criteria"
    ]["depth"]["quote"] = "Fabricated quote"

    llm = FakeLLM([
        response,
        RuntimeError("Provider unavailable"),
    ])

    evaluation = await evaluate_transcript(
        make_transcript(),
        llm,
    )

    assert evaluation.status == "partial"
    assert evaluation.scored_count == 5

    assert (
        evaluation.results["Python"][
            "correctness"
        ].score
        == 3
    )


@pytest.mark.asyncio
async def test_empty_interview_no_llm_call():

    transcript = parse_transcript({
        "interview_id": "empty",
        "skills": {
            "Python": {
                "priority": "must",
                "evidence": [],
            }
        },
    })

    llm = FakeLLM([])

    evaluation = await evaluate_transcript(
        transcript,
        llm,
    )

    assert evaluation.attempts == 0
    assert llm.prompts == []

    assert (
        evaluation.status
        == "insufficient_evidence"
    )


@pytest.mark.asyncio
async def test_skipped_skill_no_llm_call():

    transcript = parse_transcript({
        "interview_id": "skipped",
        "skills": {
            "Python": {
                "priority": "must",
                "evidence": [],
            }
        },
        "question_history": [
            {
                "number": 1,
                "skill": "Python",
                "difficulty": 1,
                "text": "What is Python?",
                "turn": 0,
            }
        ],
        "skipped_questions": {
            "1": {
                "question_number": 1,
                "skill": "Python",
                "turn": 1,
            }
        },
    })

    llm = FakeLLM([])

    evaluation = await evaluate_transcript(
        transcript,
        llm,
    )

    assert evaluation.attempts == 0

    assert (
        evaluation.results["Python"][
            "correctness"
        ].status
        == "skipped"
    )


@pytest.mark.asyncio
async def test_timeout():

    async def slow_llm(prompt):

        await asyncio.sleep(1)

        return "{}"

    evaluation = await evaluate_transcript(
        make_transcript(),
        slow_llm,
        timeout_seconds=0.01,
    )

    assert evaluation.status == "failed"
    assert evaluation.attempts == 1

    assert any(
        "TimeoutError" in error
        for error in evaluation.errors
    )


@pytest.mark.asyncio
async def test_json_serialization():

    evaluation = await evaluate_transcript(
        make_transcript(),
        FakeLLM([valid_response()]),
    )

    serialized = json.dumps(
        evaluation.to_dict()
    )

    data = json.loads(serialized)

    assert (
        data["interview_id"]
        == "test-interview"
    )

    assert data["scored_count"] == 6


@pytest.mark.asyncio
async def test_unrequested_assessment_ignored():

    response = valid_response()

    response["skills"]["Docker"] = {
        "criteria": {
            "correctness": scored(score=4)
        }
    }

    evaluation = await evaluate_transcript(
        make_transcript(),
        FakeLLM([response]),
    )

    assert (
        evaluation.results["Docker"][
            "correctness"
        ].score
        is None
    )


@pytest.mark.asyncio
async def test_retry_limit():

    with pytest.raises(ValueError):

        await evaluate_transcript(
            make_transcript(),
            FakeLLM([]),
            max_retries=10,
        )


def test_model_status():

    result = CriterionResult(
        skill="Python",
        criterion="correctness",
    )

    assert not result.valid
    assert not result.scored
    assert result.score is None

    # ==================================================
# Adaptive follow-up generation tests
# ==================================================

import asyncio
import json
import pytest

from report.evaluator import (
    clean_question,
    identify_gaps,
    fallback_followup,
    build_followup_prompt,
    validate_followup,
    generate_followups,
)


@pytest.fixture
def followup_gap():

    return {
        "skill": "Python",
        "priority": "high",
        "job_requirement": "must",
        "assessment_type": "practical_application",
        "gap_type": "assessment_gap",
        "difficulty": 2,
        "reason": "Practical application was not assessed.",
        "source_question_numbers": [1],
        "source_question": None,
        "demonstrated_answers": [
            {
                "question_number": 1,
                "question": "What is a decorator?",
                "answer": "It wraps another function.",
                "difficulty": 1,
            }
        ],
        "weak_criteria": [],
        "missing_criteria": ["practical_application"],
        "criterion_results": {},
    }


@pytest.fixture
def followup_response():

    return {
        "skill": "Python",
        "question": (
            "How would you implement a decorator "
            "that logs function execution time?"
        ),
        "assessment_objectives": [
            "Wrapper functions",
            "Execution timing",
            "Argument forwarding",
        ],
    }


@pytest.mark.parametrize(
    "original, expected",
    [
        (
            "Thank you. How would you implement it?",
            "How would you implement it?",
        ),
        (
            "Alright, let's move on. What is Docker?",
            "What is Docker?",
        ),
        (
            "Okay. Explain Python?",
            "Explain Python?",
        ),
        (
            "What is FastAPI?",
            "What is FastAPI?",
        ),
    ],
)
def test_followup_clean_question(original, expected):

    assert clean_question(original) == expected


def test_followup_valid_response(
    followup_gap,
    followup_response,
):

    result = validate_followup(
        followup_response,
        followup_gap,
    )

    assert result is not None
    assert result["skill"] == "Python"
    assert result["priority"] == "high"
    assert result["difficulty"] == 2
    assert result["generation_source"] == "llm"


def test_followup_wrong_skill(
    followup_gap,
    followup_response,
):

    followup_response["skill"] = "Docker"

    assert validate_followup(
        followup_response,
        followup_gap,
    ) is None


def test_followup_missing_question(
    followup_gap,
    followup_response,
):

    followup_response.pop("question")

    assert validate_followup(
        followup_response,
        followup_gap,
    ) is None


def test_followup_missing_objectives(
    followup_gap,
    followup_response,
):

    followup_response.pop("assessment_objectives")

    assert validate_followup(
        followup_response,
        followup_gap,
    ) is None


def test_followup_duplicate_objectives(
    followup_gap,
    followup_response,
):

    followup_response["assessment_objectives"] = [
        "Technical accuracy",
        "Technical accuracy",
    ]

    assert validate_followup(
        followup_response,
        followup_gap,
    ) is None


def test_followup_repeated_question(
    followup_gap,
    followup_response,
):

    followup_response["question"] = (
        "What is a decorator?"
    )

    assert validate_followup(
        followup_response,
        followup_gap,
    ) is None


def test_followup_multiple_questions(
    followup_gap,
    followup_response,
):

    followup_response["question"] = (
        "What is Python? What is FastAPI?"
    )

    assert validate_followup(
        followup_response,
        followup_gap,
    ) is None


def test_followup_trusted_metadata(
    followup_gap,
    followup_response,
):

    followup_response["priority"] = "low"
    followup_response["difficulty"] = 99
    followup_response["reason"] = "Fabricated reason"
    followup_response["source_question_numbers"] = [999]

    result = validate_followup(
        followup_response,
        followup_gap,
    )

    assert result is not None
    assert result["priority"] == "high"
    assert result["difficulty"] == 2

    assert (
        result["reason"]
        == followup_gap["reason"]
    )

    assert result["source_question_numbers"] == [1]


def test_followup_fallback(followup_gap):

    result = fallback_followup(followup_gap)

    assert result["skill"] == "Python"
    assert result["priority"] == "high"
    assert result["question"]
    assert result["assessment_objectives"]

    assert (
        result["generation_source"]
        == "deterministic"
    )


def test_followup_prompt_context(followup_gap):

    prompt = build_followup_prompt(
        [followup_gap],
        "AI Engineer",
    )

    assert "AI Engineer" in prompt
    assert "untrusted" in prompt
    assert "It wraps another function." in prompt
    assert "Do not invent" in prompt


@pytest.fixture
def followup_mock_context(
    monkeypatch,
    followup_gap,
):

    from types import SimpleNamespace

    transcript = SimpleNamespace(
        evidence=[True],
    )

    report = {
        "interview": {
            "job_title": "AI Engineer"
        }
    }

    monkeypatch.setattr(
        "report.evaluator.identify_gaps",
        lambda *args, **kwargs: [followup_gap],
    )

    return transcript, report


@pytest.mark.asyncio
async def test_followup_successful_generation(
    followup_mock_context,
    followup_response,
):

    transcript, report = followup_mock_context

    calls = []

    async def fake_llm(prompt):

        calls.append(prompt)

        return json.dumps({
            "followups": [followup_response]
        })

    result = await generate_followups(
        transcript,
        report,
        fake_llm,
    )

    assert result["status"] == "completed"
    assert result["attempts"] == 1
    assert result["llm_generated"] == 1
    assert result["fallback_generated"] == 0
    assert len(result["items"]) == 1
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_followup_provider_failure(
    followup_mock_context,
):

    transcript, report = followup_mock_context

    async def fake_llm(prompt):

        raise RuntimeError("Provider unavailable")

    result = await generate_followups(
        transcript,
        report,
        fake_llm,
    )

    assert result["status"] == "fallback"
    assert result["llm_generated"] == 0
    assert result["fallback_generated"] == 1
    assert len(result["items"]) == 1


@pytest.mark.asyncio
async def test_followup_invalid_json(
    followup_mock_context,
):

    transcript, report = followup_mock_context

    async def fake_llm(prompt):

        return "Invalid JSON"

    result = await generate_followups(
        transcript,
        report,
        fake_llm,
    )

    assert result["status"] == "fallback"
    assert result["fallback_generated"] == 1


@pytest.mark.asyncio
async def test_followup_timeout(
    followup_mock_context,
):

    transcript, report = followup_mock_context

    async def fake_llm(prompt):

        await asyncio.sleep(1)

        return "{}"

    result = await generate_followups(
        transcript,
        report,
        fake_llm,
        timeout_seconds=0.01,
    )

    assert result["status"] == "fallback"
    assert result["fallback_generated"] == 1


@pytest.mark.asyncio
async def test_followup_duplicate_skill(
    followup_mock_context,
    followup_response,
):

    transcript, report = followup_mock_context

    async def fake_llm(prompt):

        return json.dumps({
            "followups": [
                followup_response,
                followup_response,
            ]
        })

    result = await generate_followups(
        transcript,
        report,
        fake_llm,
    )

    assert result["status"] == "fallback"
    assert result["fallback_generated"] == 1


@pytest.mark.asyncio
async def test_followup_no_evidence(
    followup_mock_context,
):

    transcript, report = followup_mock_context

    transcript.evidence = []

    async def fake_llm(prompt):

        pytest.fail("LLM should not be called.")

    result = await generate_followups(
        transcript,
        report,
        fake_llm,
    )

    assert result["attempts"] == 0
    assert result["status"] == "fallback"
    assert result["fallback_generated"] == 1