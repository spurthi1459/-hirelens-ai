
"""Tests for deterministic resume claim selection."""

import pytest

from agent.state import InterviewState
from agent.resume_claim_policy import (
    ResumeClaim,
    targeted_claim_ids,
    is_relevant_claim,
    select_resume_claim,
)


class FakeToolbox:

    def __init__(self, results=None):
        self.results = results or []
        self.calls = []

    def search_resume(self, query):
        self.calls.append(query)

        return {
            "results": self.results,
        }


class FailingToolbox:

    def search_resume(self, query):
        raise RuntimeError("Retrieval unavailable")


class RawToolbox:

    def __init__(self, response):
        self.response = response

    def search_resume(self, query):
        return self.response


def make():
    return InterviewState.from_job(
        interview_id="claim-selection-test",
        job_id="job-1",
        resume_id="resume-1",
        skills={
            "Python": "must",
            "FastAPI": "should",
            "LLM tool calling": "must",
            "Docker": "nice",
        },
    )


def action(
    skill="Python",
    difficulty=2,
    mode="harder",
    action_type="ask",
):
    return {
        "action": action_type,
        "skill": skill,
        "difficulty": difficulty,
        "mode": mode,
    }


def claim(
    chunk_id="c27",
    text="Built a Python generator-based log processor.",
    section="projects",
    is_claim=True,
):
    return {
        "chunk_id": chunk_id,
        "section": section,
        "text": text,
        "is_claim": is_claim,
    }


def record_claim(state, chunk_id="c27"):
    return state.record_question(
        skill="Python",
        difficulty=2,
        text="How did you implement your project?",
        dimension="resume_claim",
        resume_claim_id=chunk_id,
    )


# ==================================================
# CLAIM SELECTION
# ==================================================


def test_selects_relevant_claim():
    state = make()
    toolbox = FakeToolbox([claim()])

    result = select_resume_claim(
        state,
        toolbox,
        action(),
    )

    assert isinstance(result, ResumeClaim)
    assert result.chunk_id == "c27"
    assert result.skill == "Python"
    assert result.section == "projects"
    assert "Python generator" in result.text


def test_preserves_retrieval_order():
    state = make()

    toolbox = FakeToolbox([
        claim("c1"),
        claim("c2"),
    ])

    result = select_resume_claim(
        state,
        toolbox,
        action(),
    )

    assert result.chunk_id == "c1"


def test_skips_previous_claim():
    state = make()
    record_claim(state, "c27")

    toolbox = FakeToolbox([
        claim("c27"),
        claim("c28"),
    ])

    result = select_resume_claim(
        state,
        toolbox,
        action(),
    )

    assert result.chunk_id == "c28"


def test_all_claims_previously_targeted():
    state = make()
    record_claim(state, "c27")
    record_claim(state, "c28")

    toolbox = FakeToolbox([
        claim("c27"),
        claim("c28"),
    ])

    assert select_resume_claim(
        state,
        toolbox,
        action(),
    ) is None


def test_rejects_generic_skill_listing():
    state = make()

    toolbox = FakeToolbox([
        claim(
            section="skills",
            text="Python, SQL, Docker",
        ),
    ])

    assert select_resume_claim(
        state,
        toolbox,
        action(),
    ) is None


def test_rejects_non_claim_project_chunk():
    state = make()

    toolbox = FakeToolbox([
        claim(is_claim=False),
    ])

    assert select_resume_claim(
        state,
        toolbox,
        action(),
    ) is None


def test_accepts_experience_claim():
    state = make()

    toolbox = FakeToolbox([
        claim(section="experience"),
    ])

    result = select_resume_claim(
        state,
        toolbox,
        action(),
    )

    assert result.section == "experience"


def test_skips_irrelevant_claim():
    state = make()

    toolbox = FakeToolbox([
        claim(
            "c1",
            text="Developed a React dashboard.",
        ),
        claim("c27"),
    ])

    result = select_resume_claim(
        state,
        toolbox,
        action(),
    )

    assert result.chunk_id == "c27"


def test_returns_none_for_irrelevant_results():
    state = make()

    toolbox = FakeToolbox([
        claim(text="Developed a React dashboard."),
    ])

    assert select_resume_claim(
        state,
        toolbox,
        action(),
    ) is None


# ==================================================
# RELEVANCE
# ==================================================


@pytest.mark.parametrize(
    "skill,text",
    [
        ("Python", "Built Python scripts."),
        ("python", "Built PYTHON applications."),
        ("FastAPI", "Developed FastAPI endpoints."),
        ("LLM tool calling", "Implemented MCP tools."),
        ("LLM tool calling", "Used function calling."),
        ("LLM tools", "Implemented tool calling."),
        ("RAG / retrieval", "Used FAISS retrieval."),
        ("Docker", "Deployed with Docker Compose."),
        ("PostgreSQL", "Designed PostgreSQL tables."),
    ],
)
def test_relevant_skill_terms(skill, text):

    assert is_relevant_claim(skill, text)


@pytest.mark.parametrize(
    "skill,text",
    [
        ("Python", "Built React applications."),
        ("Python", "Used pythonic naming."),
        ("Docker", "Built DockerizedSomething."),
        ("SQL", "Used NoSQL databases."),
        ("FastAPI", ""),
        ("", "Used Python."),
        (None, "Used Python."),
        ("Python", None),
    ],
)
def test_irrelevant_skill_terms(skill, text):

    assert not is_relevant_claim(skill, text)


# ==================================================
# ACTION VALIDATION
# ==================================================


@pytest.mark.parametrize(
    "difficulty",
    [1, 3, 0, -1, True, "2", None],
)
def test_only_moderate_questions_select_claims(
    difficulty,
):
    state = make()
    toolbox = FakeToolbox([claim()])

    result = select_resume_claim(
        state,
        toolbox,
        action(difficulty=difficulty),
    )

    assert result is None
    assert toolbox.calls == []


@pytest.mark.parametrize(
    "action_type",
    [
        "wrap_up",
        "assess",
        "wait_for_answer",
        "repeat_current_question",
        "end",
    ],
)
def test_non_question_actions_do_not_search(
    action_type,
):
    state = make()
    toolbox = FakeToolbox([claim()])

    result = select_resume_claim(
        state,
        toolbox,
        action(action_type=action_type),
    )

    assert result is None
    assert toolbox.calls == []


def test_unknown_skill_does_not_search():
    state = make()
    toolbox = FakeToolbox([claim()])

    result = select_resume_claim(
        state,
        toolbox,
        action(skill="Unknown"),
    )

    assert result is None
    assert toolbox.calls == []


def test_followup_does_not_select_new_claim():
    state = make()
    toolbox = FakeToolbox([claim()])

    result = select_resume_claim(
        state,
        toolbox,
        action(mode="follow_up"),
    )

    assert result is None
    assert toolbox.calls == []


def test_invalid_mode_does_not_search():
    state = make()
    toolbox = FakeToolbox([claim()])

    result = select_resume_claim(
        state,
        toolbox,
        action(mode="invalid"),
    )

    assert result is None
    assert toolbox.calls == []


@pytest.mark.parametrize(
    "phase",
    ["wrap_up", "ended"],
)
def test_terminal_phase_does_not_search(phase):
    state = make()
    state.phase = phase

    toolbox = FakeToolbox([claim()])

    assert select_resume_claim(
        state,
        toolbox,
        action(),
    ) is None

    assert toolbox.calls == []


def test_skipped_skill_does_not_search():
    state = make()
    state.skills["Python"].status = "skipped"

    toolbox = FakeToolbox([claim()])

    assert select_resume_claim(
        state,
        toolbox,
        action(),
    ) is None

    assert toolbox.calls == []


# ==================================================
# MALFORMED RETRIEVAL RESULTS
# ==================================================


@pytest.mark.parametrize(
    "chunk_id",
    [None, "", "  ", 123, True, []],
)
def test_invalid_chunk_ids(chunk_id):
    state = make()

    toolbox = FakeToolbox([
        claim(chunk_id=chunk_id),
    ])

    assert select_resume_claim(
        state,
        toolbox,
        action(),
    ) is None


@pytest.mark.parametrize(
    "text",
    [None, "", "  ", 123, []],
)
def test_invalid_claim_text(text):
    state = make()

    toolbox = FakeToolbox([
        claim(text=text),
    ])

    assert select_resume_claim(
        state,
        toolbox,
        action(),
    ) is None


@pytest.mark.parametrize(
    "response",
    [
        None,
        [],
        {},
        {"results": None},
        {"results": "invalid"},
        {"results": [None, 123, "invalid"]},
        {"error": "Retrieval blocked"},
    ],
)
def test_invalid_retrieval_response(response):
    state = make()
    toolbox = RawToolbox(response)

    assert select_resume_claim(
        state,
        toolbox,
        action(),
    ) is None


def test_empty_results():
    state = make()
    toolbox = FakeToolbox()

    assert select_resume_claim(
        state,
        toolbox,
        action(),
    ) is None


def test_retrieval_failure_is_nonfatal():
    state = make()

    assert select_resume_claim(
        state,
        FailingToolbox(),
        action(),
    ) is None


def test_malformed_chunk_does_not_block_valid_claim():
    state = make()

    toolbox = FakeToolbox([
        None,
        "invalid",
        claim(chunk_id=""),
        claim("c27"),
    ])

    result = select_resume_claim(
        state,
        toolbox,
        action(),
    )

    assert result.chunk_id == "c27"


# ==================================================
# STATE INTEGRITY
# ==================================================


def test_targeted_claim_ids_initially_empty():
    state = make()

    assert targeted_claim_ids(state) == set()


def test_targeted_claim_ids_are_deduplicated():
    state = make()

    record_claim(state, "c27")
    record_claim(state, "c27")
    record_claim(state, "c28")

    assert targeted_claim_ids(state) == {
        "c27",
        "c28",
    }


def test_normal_question_not_counted_as_claim():
    state = make()

    state.record_question(
        skill="Python",
        difficulty=1,
        text="What is a generator?",
        dimension="foundational",
    )

    assert targeted_claim_ids(state) == set()


def test_selection_does_not_modify_state():
    state = make()
    toolbox = FakeToolbox([claim()])

    before = state.to_dict()

    result = select_resume_claim(
        state,
        toolbox,
        action(),
    )

    assert result is not None
    assert state.to_dict() == before


def test_selection_does_not_verify_achievement():
    state = make()
    toolbox = FakeToolbox([claim()])

    result = select_resume_claim(
        state,
        toolbox,
        action(),
    )

    assert result is not None
    assert state.answered_count() == 0
    assert state.skills["Python"].evidence == []
    assert state.skills["Python"].level is None


def test_selection_uses_one_retrieval_call():
    state = make()
    toolbox = FakeToolbox([claim()])

    select_resume_claim(
        state,
        toolbox,
        action(),
    )

    assert len(toolbox.calls) == 1


def test_claim_id_whitespace_is_normalized():
    state = make()

    toolbox = FakeToolbox([
        claim(chunk_id="  c27  "),
    ])

    result = select_resume_claim(
        state,
        toolbox,
        action(),
    )

    assert result.chunk_id == "c27"


def test_whitespace_cannot_bypass_duplicate_filter():
    state = make()
    record_claim(state, "c27")

    toolbox = FakeToolbox([
        claim(chunk_id="  c27  "),
    ])

    assert select_resume_claim(
        state,
        toolbox,
        action(),
    ) is None
