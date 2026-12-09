import pytest

from report.transcript import parse_transcript


def make_raw(
    dimension="practical",
    claim_id=None,
):

    question = {
        "number": 1,
        "skill": "Python",
        "difficulty": 2,
        "text": "How would you process a large file?",
        "turn": 0,
        "mode": "harder",
        "dimension": dimension,
        "resume_claim_id": claim_id,
    }

    answer = (
        "I would use a generator to process "
        "one line at a time."
    )

    return {
        "interview_id": "metadata-test",
        "skills": {
            "Python": {
                "priority": "must",
                "evidence": [
                    {
                        "turn": 1,
                        "quote": answer,
                    }
                ],
            }
        },
        "question_history": [question],
        "utterances": [
            {
                "turn": 1,
                "speaker": "candidate",
                "text": answer,
            }
        ],
    }


@pytest.mark.parametrize(
    "dimension",
    [
        "foundational",
        "technical_depth",
        "practical",
        "problem_solving",
        "resume_claim",
        "unspecified",
    ],
)
def test_dimension_preserved(dimension):

    transcript = parse_transcript(
        make_raw(dimension)
    )

    assert transcript.questions[0].dimension == dimension
    assert transcript.evidence[0].dimension == dimension


def test_resume_claim_preserved():

    transcript = parse_transcript(
        make_raw("resume_claim", "c27")
    )

    assert transcript.questions[0].resume_claim_id == "c27"
    assert transcript.evidence[0].resume_claim_id == "c27"


def test_claim_id_removed_from_general_question():

    transcript = parse_transcript(
        make_raw("practical", "c27")
    )

    assert transcript.questions[0].resume_claim_id is None
    assert transcript.evidence[0].resume_claim_id is None


@pytest.mark.parametrize(
    "dimension",
    [None, "", "unknown", 123, [], {}],
)
def test_invalid_dimension_fallback(dimension):

    transcript = parse_transcript(
        make_raw(dimension)
    )

    assert transcript.questions[0].dimension == "unspecified"


@pytest.mark.parametrize(
    "claim_id",
    [None, "", " ", 123, [], {}],
)
def test_invalid_claim_id(claim_id):

    transcript = parse_transcript(
        make_raw("resume_claim", claim_id)
    )

    assert transcript.questions[0].resume_claim_id is None


def test_legacy_transcript():

    raw = make_raw()

    raw["question_history"][0].pop("dimension")
    raw["question_history"][0].pop("resume_claim_id")

    transcript = parse_transcript(raw)

    assert transcript.questions[0].dimension == "unspecified"
    assert transcript.questions[0].resume_claim_id is None
    assert transcript.answered_count == 1


def test_prompt_contains_metadata():

    transcript = parse_transcript(
        make_raw("resume_claim", "c27")
    )

    prompt = transcript.text_for_prompt()

    assert '"dimension": "resume_claim"' in prompt
    assert '"resume_claim_id": "c27"' in prompt


def test_skipped_question_excluded():

    raw = make_raw()

    raw["skipped_questions"] = {
        "1": {
            "question_number": 1,
            "skill": "Python",
        }
    }

    transcript = parse_transcript(raw)

    assert transcript.evidence == []
    assert transcript.skipped_count == 1


def test_nonanswer_excluded():

    raw = make_raw()

    raw["non_answer_turns"] = {
        "1": "clarification_request"
    }

    transcript = parse_transcript(raw)

    assert transcript.evidence == []
    assert transcript.answered_count == 0