import pytest

from report.rubric import (
    CRITERIA,
    band_for,
    is_valid_score,
    rubric_text,
)

from report.transcript import parse_transcript


def sample_transcript():
    return {
        "interview_id": "test-interview",
        "job_id": "job-1",
        "resume_id": "resume-1",
        "skills": {
            "Python": {
                "priority": "must",
                "evidence": [
                    {
                        "turn": 1,
                        "quote": "It wraps another function.",
                    }
                ],
            },
            "FastAPI": {
                "priority": "should",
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
                "mode": "new",
            },
            {
                "number": 2,
                "skill": "Python",
                "difficulty": 2,
                "text": "How would you implement one?",
                "turn": 1,
                "mode": "harder",
            },
            {
                "number": 3,
                "skill": "FastAPI",
                "difficulty": 1,
                "text": "What is FastAPI?",
                "turn": 3,
                "mode": "new",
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
                "text": "It wraps another function.",
            },
            {
                "turn": 2,
                "speaker": "candidate",
                "text": "Can I can I skip it?",
            },
            {
                "turn": 3,
                "speaker": "candidate",
                "text": "I want to skip it.",
            },
            {
                "turn": 4,
                "speaker": "candidate",
                "text": "I want to end the session.",
            },
        ],
        "non_answer_turns": {
            "3": "skip_request",
        },
        "skipped_questions": {
            "2": {
                "question_number": 2,
                "skill": "Python",
                "turn": 3,
            }
        },
        "elapsed_minutes": 2.0,
        "end_reason": "candidate_requested",
    }


@pytest.mark.parametrize("score", [0, 1, 2, 3, 4])
def test_valid_scores(score):
    assert is_valid_score(score)


@pytest.mark.parametrize(
    "score",
    [-1, 5, 2.5, 3.0, "3", True, False, None],
)
def test_invalid_scores(score):
    assert not is_valid_score(score)


@pytest.mark.parametrize(
    "score,expected",
    [
        (4, "Strong"),
        (3, "Solid"),
        (2, "Developing"),
        (1, "Limited"),
        (0, "Incorrect"),
        (None, "Unscored"),
    ],
)
def test_score_bands(score, expected):
    assert band_for(score) == expected


def test_rubric_contains_all_criteria():
    text = rubric_text()

    for criterion in CRITERIA:
        assert criterion in text


def test_transcript_counts():
    transcript = parse_transcript(
        sample_transcript()
    )

    assert transcript.question_count == 3
    assert transcript.answered_count == 1
    assert transcript.skipped_count == 1
    assert transcript.unanswered_count == 1


def test_assessed_skills():
    transcript = parse_transcript(
        sample_transcript()
    )

    assert transcript.assessed_skills() == ["Python"]


def test_question_mapping():
    transcript = parse_transcript(
        sample_transcript()
    )

    evidence = transcript.evidence[0]

    assert evidence.question_number == 1
    assert evidence.skill == "Python"
    assert evidence.turn == 1
    assert evidence.difficulty == 1


def test_question_status():
    transcript = parse_transcript(
        sample_transcript()
    )

    assert transcript.question_status(1) == "answered"
    assert transcript.question_status(2) == "skipped"
    assert transcript.question_status(3) == "unanswered"


def test_non_answers_excluded_from_prompt():
    transcript = parse_transcript(
        sample_transcript()
    )

    prompt = transcript.text_for_prompt()

    assert "It wraps another function." in prompt
    assert "Can I can I skip it?" not in prompt
    assert "I want to skip it." not in prompt
    assert "I want to end the session." not in prompt


def test_fabricated_quote_rejected():
    raw = sample_transcript()

    raw["skills"]["Python"]["evidence"][0][
        "quote"
    ] = "I have ten years of experience."

    transcript = parse_transcript(raw)

    assert transcript.evidence == []


def test_cross_skill_evidence_rejected():
    raw = sample_transcript()

    raw["skills"]["FastAPI"]["evidence"] = [
        {
            "turn": 1,
            "quote": "It wraps another function.",
        }
    ]

    transcript = parse_transcript(raw)

    assert transcript.evidence_for_skill(
        "FastAPI"
    ) == []


def test_non_answer_evidence_rejected():
    raw = sample_transcript()

    raw["non_answer_turns"]["1"] = "thinking_request"

    transcript = parse_transcript(raw)

    assert transcript.evidence == []


def test_skipped_question_evidence_rejected():
    raw = sample_transcript()

    raw["skills"]["Python"]["evidence"].append({
        "turn": 2,
        "quote": "Can I can I skip it?",
    })

    transcript = parse_transcript(raw)

    assert len(transcript.evidence) == 1


def test_interviewer_quote_rejected():
    raw = sample_transcript()

    raw["skills"]["Python"]["evidence"][0][
        "quote"
    ] = "What is a decorator?"

    transcript = parse_transcript(raw)

    assert transcript.evidence == []


def test_duplicate_evidence_removed():
    raw = sample_transcript()

    evidence = raw["skills"]["Python"]["evidence"]

    evidence.append(evidence[0].copy())

    transcript = parse_transcript(raw)

    assert len(transcript.evidence) == 1


def test_empty_interview_supported():
    transcript = parse_transcript({
        "interview_id": "empty-interview",
        "end_reason": "candidate_requested",
    })

    assert transcript.assessed_skills() == []
    assert transcript.question_count == 0
    assert transcript.answered_count == 0


def test_missing_interview_id_rejected():
    with pytest.raises(ValueError):
        parse_transcript({})