
"""Deterministic selection of relevant resume claims.

Resume claims are candidate-provided statements,
not independently verified achievements.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from agent.state import InterviewState, normalize_text
from agent.resume_context import SKILL_QUERIES


logger = logging.getLogger(__name__)


# Conservative relevance checks for common technical skills.
# Unknown skills use their exact normalized skill name.

SKILL_ALIASES = {
    "python": (
        "python",
    ),
    "llm tool calling": (
        "tool calling",
        "function calling",
        "mcp",
        "model context protocol",
    ),
    "llm tools": (
        "tool calling",
        "function calling",
        "mcp",
        "model context protocol",
    ),
    "rag / retrieval": (
        "rag",
        "retrieval",
        "faiss",
        "chromadb",
        "vector search",
    ),
    "fastapi": (
        "fastapi",
    ),
    "docker": (
        "docker",
        "docker compose",
        "containerization",
    ),
}


@dataclass(frozen=True)
class ResumeClaim:
    """One candidate-provided claim selected for examination."""

    chunk_id: str
    skill: str
    section: str
    text: str


def targeted_claim_ids(
    state: InterviewState,
) -> set[str]:
    """Return claim IDs associated with recorded questions.

    A targeted claim is not necessarily answered,
    assessed or verified.
    """

    return {
        question.resume_claim_id
        for question in state.question_history
        if question.resume_claim_id is not None
    }


def is_relevant_claim(
    skill: str,
    text: str,
) -> bool:
    """Check for explicit skill-related terms.

    Use whole-word matching rather than arbitrary
    substring matching.
    """

    if not isinstance(skill, str):
        return False

    if not isinstance(text, str):
        return False

    normalized_skill = normalize_text(skill)
    normalized_text = normalize_text(text)

    if not normalized_skill or not normalized_text:
        return False

    aliases = SKILL_ALIASES.get(
        skill.strip().casefold(),
        (normalized_skill,),
    )

    padded_text = f" {normalized_text} "

    return any(
        f" {normalize_text(alias)} " in padded_text
        for alias in aliases
    )


def select_resume_claim(
    state: InterviewState,
    toolbox,
    next_action: dict,
) -> ResumeClaim | None:
    """Select one unused relevant resume claim.

    This function does not modify interview state,
    schedule questions or assign assessment scores.
    """

    if next_action.get("action") != "ask":
        return None

    if state.phase in ("wrap_up", "ended"):
        return None

    skill = next_action.get("skill")
    difficulty = next_action.get("difficulty")
    mode = next_action.get("mode", "new")

    if not isinstance(skill, str):
        return None

    if skill not in state.skills:
        return None

    # Resume examination is a moderate assessment.
    if type(difficulty) is not int or difficulty != 2:
        return None

    # Clarification should remain focused on the
    # existing question, not introduce another claim.
    if mode not in ("new", "harder"):
        return None

    if state.skills[skill].status == "skipped":
        return None

    used_ids = targeted_claim_ids(state)

    query = SKILL_QUERIES.get(
        skill.strip().casefold(),
        skill.strip(),
    )

    try:
        result = toolbox.search_resume(query)

        if not isinstance(result, dict):
            return None

        if "error" in result:
            return None

        results = result.get("results")

        if not isinstance(results, list):
            return None

        # Preserve the existing retrieval ranking.
        for chunk in results:

            if not isinstance(chunk, dict):
                continue

            chunk_id = chunk.get("chunk_id")
            section = chunk.get("section")
            text = chunk.get("text")

            if (
                not isinstance(chunk_id, str)
                or not chunk_id.strip()
            ):
                continue

            chunk_id = chunk_id.strip()

            if chunk_id in used_ids:
                continue

            if section not in ("projects", "experience"):
                continue

            if chunk.get("is_claim") is not True:
                continue

            if (
                not isinstance(text, str)
                or not text.strip()
            ):
                continue

            if not is_relevant_claim(skill, text):
                continue

            return ResumeClaim(
                chunk_id=chunk_id,
                skill=skill,
                section=section,
                text=text.strip(),
            )

        return None

    except Exception:
        logger.warning(
            "Resume claim selection failed for skill %s",
            skill,
            exc_info=True,
        )

        return None
