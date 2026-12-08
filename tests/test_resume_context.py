import pytest

from agent.resume_context import build_resume_context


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


@pytest.fixture
def project():
    return {
        "chunk_id": "c27",
        "section": "projects",
        "text": (
            "Built a Python generator-based "
            "log processor for 50GB files."
        ),
        "is_claim": True,
    }


def action(skill="Python", difficulty=2):
    return {
        "action": "ask",
        "skill": skill,
        "difficulty": difficulty,
    }


def test_foundational_question_does_not_retrieve(project):
    toolbox = FakeToolbox([project])

    result = build_resume_context(
        toolbox,
        action(difficulty=1),
    )

    assert result is None
    assert toolbox.calls == []


def test_moderate_question_retrieves_context(project):
    toolbox = FakeToolbox([project])

    result = build_resume_context(
        toolbox,
        action(),
    )

    assert result is not None
    assert result["skill"] == "Python"
    assert result["difficulty"] == 2
    assert result["evidence"][0]["chunk_id"] == "c27"
    assert len(toolbox.calls) == 1


def test_advanced_question_retrieves_context(project):
    toolbox = FakeToolbox([project])

    result = build_resume_context(
        toolbox,
        action(difficulty=3),
    )

    assert result is not None


@pytest.mark.parametrize(
    "action_type",
    [
        "end",
        "wrap_up",
        "assess",
        "wait_for_answer",
        "repeat_current_question",
    ],
)
def test_non_question_actions_do_not_retrieve(
    action_type,
    project,
):
    toolbox = FakeToolbox([project])

    result = build_resume_context(
        toolbox,
        {
            "action": action_type,
            "skill": "Python",
            "difficulty": 2,
        },
    )

    assert result is None
    assert toolbox.calls == []


def test_empty_results():
    toolbox = FakeToolbox()

    assert build_resume_context(
        toolbox,
        action(),
    ) is None


def test_retrieval_failure_is_nonfatal():
    assert build_resume_context(
        FailingToolbox(),
        action(),
    ) is None


def test_generic_skills_are_not_project_evidence():
    toolbox = FakeToolbox(
        [
            {
                "chunk_id": "c1",
                "section": "skills",
                "text": "Python, Docker, FastAPI",
                "is_claim": False,
            }
        ]
    )

    assert build_resume_context(
        toolbox,
        action(),
    ) is None


def test_context_is_limited_to_two_chunks(project):
    toolbox = FakeToolbox(
        [
            {
                **project,
                "chunk_id": f"c{i}",
            }
            for i in range(5)
        ]
    )

    result = build_resume_context(
        toolbox,
        action(),
    )

    assert len(result["evidence"]) == 2


def test_claim_is_preserved(project):
    toolbox = FakeToolbox([project])

    result = build_resume_context(
        toolbox,
        action(),
    )

    assert result["evidence"][0]["is_claim"] is True


def test_resume_is_treated_as_untrusted(project):
    toolbox = FakeToolbox([project])

    result = build_resume_context(
        toolbox,
        action(),
    )

    assert "untrusted" in result["instruction"]


def test_unknown_skill_uses_skill_name(project):
    toolbox = FakeToolbox([project])

    result = build_resume_context(
        toolbox,
        action(skill="PostgreSQL"),
    )

    assert result["query"] == "PostgreSQL"


@pytest.mark.parametrize(
    "difficulty",
    [None, True, "2", 0, -1],
)
def test_invalid_difficulty(difficulty, project):
    toolbox = FakeToolbox([project])

    assert build_resume_context(
        toolbox,
        action(difficulty=difficulty),
    ) is None

    assert toolbox.calls == []