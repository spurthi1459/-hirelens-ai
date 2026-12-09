
"""LiveKit interviewer agent.

Connects the LLM to the interview toolbox,
policy engine, prompt and interview state.

Responsibilities:
- Record candidate and interviewer messages.
- Track actual assessment questions.
- Expose interview tools to the LLM.
- Follow policy-selected skills and difficulty.
- Handle thinking time and skipped questions.
- Track candidate speech and interviewer playback.
- Signal interview completion to the worker.

Importable and testable without audio.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

from livekit.agents import Agent, function_tool

from agent import policy
from agent.prompts import build_instructions
from agent.state import InterviewState
from agent.tools import (
    InterviewToolbox,
    is_contextual_withdrawal,
    KeywordResumeIndex,
    ResumeChunk,
)

from agent.dimensions import (
    validate_dimension,
    validate_interview_difficulty,
)
from agent.dimension_policy import select_dimension
from agent.question_recovery import (
    is_complete_question,
    build_recovery_question,
    MAX_RECOVERY_ATTEMPTS,
)


class InterviewerAgent(Agent):

    def __init__(
        self,
        state: InterviewState,
        toolbox: InterviewToolbox,
        job_title: str,
    ):
        super().__init__(
            instructions=build_instructions(
                job_title,
                {
                    name: skill.priority
                    for name, skill in state.skills.items()
                },
                max_minutes=state.max_minutes,
                max_questions=state.max_questions,
            )
        )

        self.state = state
        self.toolbox = toolbox

        # Initial greeting completed.
        self.ready = asyncio.Event()

        # Interview termination accepted.
        self.finished = asyncio.Event()

        # Closing message recorded.
        self.closing_delivered = asyncio.Event()

        self.end_reason: str | None = None

        # Policy-selected question waiting to be spoken.
        self._pending_question: dict | None = None

        self._question_recovery_required = False
        self._question_recovery_attempts = 0

        self._attached = False

        # Runtime speech state.
        self._candidate_speaking = False
        self._interviewer_speaking = False

        # Question whose thinking timer must start
        # after interviewer playback.
        self._waiting_question_number: int | None = None

        # Restart the timer after acknowledging a
        # thinking request or repeating a question.
        self._restart_thinking_after_playback = False

    # ==================================================
    # QUESTION TRACKING
    # ==================================================

    def prepare_next_action(self, action: dict) -> None:
        """Prepare question tracking from a policy decision."""

        action_type = action.get("action")

        self._question_recovery_required = False
        self._question_recovery_attempts = 0
        self._pending_question = None

        if self.state.phase in ("wrap_up", "ended"):
            return

        if action_type != "ask":
            return

        if self.state.question_count() >= self.state.max_questions:
            return

        if (
            self.state.elapsed_minutes(self.toolbox.clock())
            >= self.state.max_minutes
        ):
            return

        skill = action.get("skill")
        difficulty = action.get("difficulty")
        mode = action.get("mode", "new")

        if skill not in self.state.skills:
            raise ValueError(
                f"Unknown question skill: {skill}"
            )

        validate_interview_difficulty(difficulty)

        if mode not in ("new", "follow_up", "harder"):
            raise ValueError(
                f"Invalid question mode: {mode}"
            )

        dimension = action.get("dimension")

        if dimension is None:
            dimension = select_dimension(
                self.state,
                skill,
                difficulty,
                mode,
            )

        dimension = validate_dimension(dimension)

        self._pending_question = {
            "skill": skill,
            "difficulty": difficulty,
            "mode": mode,
            "dimension": dimension,
            "resume_claim_id": None,
        }

        # A new question supersedes any previous
        # thinking-time playback request.
        self._waiting_question_number = None
        self._restart_thinking_after_playback = False

    @property
    def question_recovery_required(self) -> bool:
        """Whether a pending question needs recovery."""

        return (
            self._question_recovery_required
            and self._pending_question is not None
            and not self.finished.is_set()
            and self.state.phase not in ("wrap_up", "ended")
        )

    def prepare_recovery_question(self) -> str | None:
        """Prepare one deterministic replacement question."""

        if not self.question_recovery_required:
            return None

        if self._question_recovery_attempts >= MAX_RECOVERY_ATTEMPTS:
            return None

        if self.state.question_count() >= self.state.max_questions:
            return None

        if (
            self.state.elapsed_minutes(self.toolbox.clock())
            >= self.state.max_minutes
        ):
            return None

        pending = self._pending_question

        question = build_recovery_question(
            skill=pending["skill"],
            difficulty=pending["difficulty"],
            previous_questions=[
                item.text
                for item in self.state.question_history
            ],
        )

        self._question_recovery_attempts += 1

        # Generic recovery cannot verify a specific resume claim.
        pending["resume_claim_id"] = None

        # Describe the actual fallback assessment objective.
        pending["dimension"] = (
            "foundational"
            if pending["difficulty"] == 1
            else "practical"
        )

        return question

    @staticmethod
    def _looks_like_question(text: str) -> bool:
        """Distinguish assessment questions from conversation management."""

        if not text.strip():
            return False

        normalized = re.sub(
            r"[^\w\s]",
            " ",
            text.casefold(),
        )

        normalized = " ".join(normalized.split())

        withdrawal_confirmations = {
            "do you want to end the interview",
            "would you like to end the interview",
            "do you want to stop the interview",
            "would you like to stop the interview",
            "are you sure you want to end the interview",
            "would you prefer to stop here",
        }

        if normalized in withdrawal_confirmations:
            return False

        continue_options = (
            "continue with the interview",
            "continue the interview",
        )

        stop_options = (
            "stop here",
            "end the interview",
            "stop the interview",
        )

        if (
            any(option in normalized for option in continue_options)
            and any(option in normalized for option in stop_options)
        ):
            return False

        if "?" in text:
            return True

        pattern = (
            r"(?:^|[.!]\s+)"
            r"(?:what|why|how|when|where|which|"
            r"explain|describe|define|compare|"
            r"tell me|walk me through|"
            r"can you|could you|would you|"
            r"give me an example)\b"
        )

        return bool(
            re.search(
                pattern,
                text.strip(),
                flags=re.IGNORECASE,
            )
        )

    def _record_pending_question(
        self,
        text: str,
        interrupted: bool = False,
    ) -> None:
        """Record a policy-authorized assessment question."""

        if self._pending_question is None:
            return

        if self.state.phase in ("wrap_up", "ended"):
            self._pending_question = None
            return

        if self.state.question_count() >= self.state.max_questions:
            self._pending_question = None
            return

        if (
            self.state.elapsed_minutes(self.toolbox.clock())
            >= self.state.max_minutes
        ):
            self._pending_question = None
            return

        # Do not consume pending question metadata
        # for a standalone acknowledgement.
        if not self._looks_like_question(text):
            return

        if not is_complete_question(
            text,
            interrupted=interrupted,
        ):
            self._question_recovery_required = True

            print(
                "Incomplete or interrupted question rejected:",
                text,
            )

            return

        pending = self._pending_question

        record = self.state.record_question(
            skill=pending["skill"],
            difficulty=pending["difficulty"],
            text=text,
            mode=pending["mode"],
            dimension=pending["dimension"],
            resume_claim_id=pending["resume_claim_id"],
        )

        # Consume the pending decision exactly once.
        self._pending_question = None
        self._question_recovery_required = False

        # Start the thinking timer after playback.
        self._waiting_question_number = record.number
        self._restart_thinking_after_playback = False

        print("\n===== ASSESSMENT QUESTION RECORDED =====")
        print("Question number:", record.number)
        print("Skill:", record.skill)
        print("Difficulty:", record.difficulty)
        print("Dimension:", record.dimension)
        print("Mode:", record.mode)
        print("Text:", record.text)
        print(
            "Questions remaining:",
            policy.questions_remaining(self.state),
        )

    # ==================================================
    # THINKING TIME AND SPEECH TRACKING
    # ==================================================

    @property
    def candidate_speaking(self) -> bool:
        """Whether the candidate is currently speaking."""

        return self._candidate_speaking

    @property
    def interviewer_speaking(self) -> bool:
        """Whether interviewer audio is currently playing."""

        return self._interviewer_speaking

    def on_candidate_speech_started(self) -> None:
        """Cancel waiting when the candidate starts speaking."""

        if self.state.phase == "ended":
            return

        self._candidate_speaking = True

        self.state.candidate_started_speaking()

        # Do not start a stale thinking timer after
        # the candidate has already begun answering.
        self._waiting_question_number = None
        self._restart_thinking_after_playback = False

    def on_candidate_speech_stopped(self) -> None:
        """Record the end of candidate speech."""

        self._candidate_speaking = False

        self.state.candidate_stopped_speaking()

        # Do not restart thinking time here.
        # The candidate's transcript may still be
        # waiting for speech recognition and assessment.

    def on_interviewer_speech_started(self) -> None:
        """Record the start of interviewer playback."""

        self._interviewer_speaking = True

    def on_interviewer_speech_finished(self) -> None:
        """Start waiting after question or acknowledgement playback."""

        self._interviewer_speaking = False

        if self.finished.is_set():
            return

        if self.state.phase in ("wrap_up", "ended"):
            return

        if self._candidate_speaking:
            return

        if (
            self.state.elapsed_minutes(self.toolbox.clock())
            >= self.state.max_minutes
        ):
            return

        question = self.state.latest_question()

        if question is None:
            return

        if not self.state.current_question_pending():
            return

        if self._waiting_question_number != question.number:
            return

        if self.state.needs_judgment():
            return

        now = self.toolbox.thinking_clock()

        if self._restart_thinking_after_playback:
            # Restart waiting without counting another
            # explicit request for additional time.
            self.state.thinking.start_waiting(
                question_number=question.number,
                now=now,
            )
        else:
            self.state.start_thinking_time(now=now)

        self._waiting_question_number = None
        self._restart_thinking_after_playback = False

        print("\n===== THINKING TIMER STARTED =====")
        print("Question number:", question.number)

    def _schedule_thinking_after_playback(
        self,
        restart: bool = False,
    ) -> None:
        """Schedule waiting for the current unresolved question."""

        question = self.state.latest_question()

        if question is None:
            return

        if not self.state.current_question_pending():
            return

        self._waiting_question_number = question.number
        self._restart_thinking_after_playback = restart

    def get_thinking_action(self) -> str:
        """Return a due thinking-time action for the worker.

        This method does not generate speech or mark
        a reminder as delivered.
        """

        if self.finished.is_set():
            return "none"

        if self.state.phase in ("wrap_up", "ended"):
            return "none"

        if not self.ready.is_set():
            return "none"

        if self._candidate_speaking:
            return "none"

        if self._interviewer_speaking:
            return "none"

        if self._pending_question is not None:
            return "none"

        if self._waiting_question_number is not None:
            return "none"

        if (
            self.state.elapsed_minutes(self.toolbox.clock())
            >= self.state.max_minutes
        ):
            return "none"

        return self.state.thinking_action(
            now=self.toolbox.thinking_clock()
        )

    def mark_thinking_action_sent(self, action: str) -> None:
        """Record a thinking reminder delivered by the worker."""

        if action == "none":
            return

        if self.finished.is_set():
            return

        if not self.state.current_question_pending():
            return

        self.state.thinking.mark_action_sent(action)

        print("\n===== THINKING ACTION DELIVERED =====")
        print("Action:", action)

    # ==================================================
    # TRANSCRIPT AND LIVEKIT EVENT RECORDING
    # ==================================================

    def _handle_verified_withdrawal(self) -> bool:
        """Terminate verified withdrawal without an LLM call."""

        if self.finished.is_set():
            return True

        if not is_contextual_withdrawal(self.state):
            return False

        latest = self.state.latest_candidate_utterance()

        if latest is None:
            return False

        result = self.toolbox.end_interview(
            reason="Candidate requested withdrawal",
            candidate_requested=True,
            quote=latest.text,
        )

        if not result.get("ended"):
            print("Automatic withdrawal refused:", result)
            return False

        print("\n===== AUTOMATIC WITHDRAWAL DETECTED =====")
        print("Candidate message:", latest.text)

        self._accept_termination(result)

        return True


    def attach(self, session) -> None:
        """Attach conversation and speech event handlers.

        Call once before session.start().
        """

        if self._attached:
            raise RuntimeError(
                "Interviewer is already attached to a session."
            )

        self._attached = True

        @session.on("conversation_item_added")
        def _on_item(ev):

            role = getattr(ev.item, "role", None)

            text = (
                getattr(ev.item, "text_content", None)
                or ""
            ).strip()

            if not text:
                return

            if role == "user":

                if self.state.phase == "ended":
                    return

                self._candidate_speaking = False
                self._waiting_question_number = None
                self._restart_thinking_after_playback = False

                self.state.add_utterance(
                    "candidate",
                    text,
                )

                print(
                    "\n===== CANDIDATE MESSAGE RECORDED ====="
                )
                print("Turn:", self.state.turn_count)
                print("Text:", text)

                if self._handle_verified_withdrawal():
                    return

                # A response to an undelivered question is not
                # technical evidence or a valid question skip.
                if self._pending_question is not None:
                    self._question_recovery_required = True

                    self.state.mark_non_answer(
                        self.state.turn_count,
                        "audio_issue",
                    )

                    return

            elif role == "assistant":

                self.state.add_utterance(
                    "interviewer",
                    text,
                )

                print(
                    "\n===== INTERVIEWER MESSAGE RECORDED ====="
                )
                print("Turn:", self.state.turn_count)
                print("Text:", text)

                if self.state.phase == "ended":
                    self._pending_question = None
                    self.closing_delivered.set()
                    return

                self._record_pending_question(
                    text,
                    interrupted=bool(
                        getattr(ev.item, "interrupted", False)
                    ),
                )

                # Handle cases where the conversation item
                # arrives after playback has completed.
                if (
                    getattr(session, "agent_state", None)
                    == "listening"
                    and not self._interviewer_speaking
                ):
                    self.on_interviewer_speech_finished()

        @session.on("user_state_changed")
        def _on_user_state_changed(ev):

            old_state = getattr(ev, "old_state", None)
            new_state = getattr(ev, "new_state", None)

            if new_state == "speaking":
                self.on_candidate_speech_started()

            elif old_state == "speaking":
                self.on_candidate_speech_stopped()

        @session.on("agent_state_changed")
        def _on_agent_state_changed(ev):

            old_state = getattr(ev, "old_state", None)
            new_state = getattr(ev, "new_state", None)

            if new_state == "speaking":
                self.on_interviewer_speech_started()

            elif old_state == "speaking":
                self.on_interviewer_speech_finished()

    # ==================================================
    # INTERVIEW START
    # ==================================================

    async def on_enter(self) -> None:
        """Begin with a deterministic opening question."""

        from agent.opening import build_opening_message

        print("\n===== AGENT ENTERED SESSION =====")

        coverage = self.toolbox.get_coverage_state()

        next_action = coverage["suggested_next"]

        print("\n===== INITIAL POLICY DECISION =====")
        print(next_action)

        if next_action["action"] != "ask":
            raise RuntimeError(
                f"Cannot start interview: {next_action}"
            )

        skill = next_action["skill"]
        difficulty = next_action["difficulty"]

        self.prepare_next_action(next_action)

        print("First skill:", skill)
        print("Difficulty:", difficulty)

        opening = build_opening_message(
            skill,
            max_minutes=self.state.max_minutes,
        )

        await self.session.say(
            opening,
            allow_interruptions=False,
            add_to_chat_ctx=True,
        )

        print("\n===== INITIAL REPLY COMPLETED =====")

        self.ready.set()

        if not self._interviewer_speaking:
            self.on_interviewer_speech_finished()

    # ==================================================
    # TOOL 1: JOB REQUIREMENTS
    # ==================================================

    @function_tool()
    async def get_job_requirements(self) -> dict:
        """Return the skills to assess and their priorities.

        Priorities are must, should and nice.
        Complete pending assessments before calling.
        """

        print("\n===== GET JOB REQUIREMENTS CALLED =====")

        result = self.toolbox.get_job_requirements()

        print("Tool result:", result)

        return result

    # ==================================================
    # TOOL 2: RESUME SEARCH
    # ==================================================

    @function_tool()
    async def search_resume(self, query: str) -> dict:
        """Search the candidate's resume.

        Returns up to three relevant resume chunks.

        Only mention resume facts returned by this tool.
        Complete pending assessments before calling.

        Args:
            query: A relevant skill, project or keyword.
        """

        print("\n===== SEARCH RESUME CALLED =====")
        print("Query:", query)

        result = self.toolbox.search_resume(query)

        print("Tool result:", result)

        return result

    # ==================================================
    # TOOL 3: COVERAGE STATE
    # ==================================================

    @function_tool()
    async def get_coverage_state(self) -> dict:
        """Return current interview progress.

        Includes:
        - Skill coverage.
        - Current difficulty.
        - Assessment questions used and remaining.
        - Answers assessed.
        - Questions skipped and resolved.
        - Thinking-time state.
        - Remaining interview time.
        - Suggested next action.

        Do not call before assessing a pending answer.

        Do not call merely to confirm suggested_next
        after a successful assessment or non-answer.
        """

        if self.question_recovery_required:
            return {
                "ok": False,
                "error": "question_delivery_incomplete",
                "suggested_next": {
                    "action": "wait_for_answer",
                    "reason": "question_recovery",
                },
            }

        print("\n===== GET COVERAGE STATE CALLED =====")

        result = self.toolbox.get_coverage_state()

        if "error" not in result:

            next_action = result.get(
                "suggested_next",
                {},
            )

            # Skipped questions are resolved even though
            # they do not have technical assessments.
            awaiting_answer = (
                self.state.current_question_pending()
            )

            if not awaiting_answer:
                self.prepare_next_action(next_action)

                context_result = {
                    **result,
                    "ok": True,
                }

                await self._attach_resume_context(
                    context_result
                )

                result["suggested_next"] = (
                    context_result["suggested_next"]
                )

                if "resume_context" in context_result:
                    result["resume_context"] = (
                        context_result["resume_context"]
                    )

        print("Tool result:", result)

        return result

    # ==================================================
    # TOOL 4: UPDATE COVERAGE
    # ==================================================

    async def _attach_resume_context(
        self,
        result: dict,
    ) -> None:
        """Attach context to an authorized assessment question."""

        import asyncio

        from agent.assessment_context import (
            build_assessment_context,
        )

        if not result.get("ok"):
            return

        if self.state.phase in ("wrap_up", "ended"):
            return

        next_action = result.get("suggested_next", {})

        if next_action.get("action") != "ask":
            return

        pending = self._pending_question

        if pending is None:
            return

        context = await asyncio.to_thread(
            build_assessment_context,
            self.state,
            self.toolbox,
            next_action,
        )

        # Do not attach stale retrieval results if
        # another event replaced the pending question.
        if self._pending_question is not pending:
            return

        if self.state.phase in ("wrap_up", "ended"):
            self._pending_question = None
            return

        if policy.cap_hit(
            self.state,
            now=self.toolbox.clock(),
        ):
            self._pending_question = None

            result["suggested_next"] = (
                policy.suggested_next(
                    self.state,
                    now=self.toolbox.clock(),
                )
            )

            return

        if context is None:

            if pending["dimension"] == "resume_claim":

                pending["dimension"] = "technical_depth"

                result["suggested_next"] = {
                    **next_action,
                    "dimension": "technical_depth",
                }

            return

        dimension = validate_dimension(
            context.get(
                "dimension",
                pending["dimension"],
            )
        )

        claim_id = context.get("resume_claim_id")

        if dimension == "resume_claim":

            if (
                not isinstance(claim_id, str)
                or not claim_id.strip()
            ):
                dimension = "technical_depth"
                claim_id = None

        else:
            claim_id = None

        pending["dimension"] = dimension
        pending["resume_claim_id"] = claim_id

        result["suggested_next"] = {
            **next_action,
            "dimension": dimension,
        }

        result["resume_context"] = {
            **context,
            "dimension": dimension,
            "resume_claim_id": claim_id,
        }

        print("\n===== ASSESSMENT CONTEXT =====")
        print("Skill:", pending["skill"])
        print("Dimension:", dimension)
        print("Resume claim ID:", claim_id)
        print(
            "Retrieved chunks:",
            [
                item["chunk_id"]
                for item in context.get("evidence", [])
            ],
        )


    @function_tool()
    async def update_coverage(
        self,
        skill: str,
        level: str,
        vague: bool,
        quote: str,
        demonstrated_depth: bool = False,
    ) -> dict:
        """Record an assessment of the latest candidate answer.

        Accept simple and concise explanations.

        Assess technical understanding relative to
        the current question's difficulty.

        Do not successfully evaluate the same answer twice.

        Do not use for thinking requests, skip requests,
        withdrawal requests, unfinished speech fragments
        or silence.

        Short but complete technical answers remain
        assessable. Do not penalize hesitation.

        Args:
            skill: Exact skill name from job requirements.

            level: weak, ok or strong.
                A clear and technically correct answer
                can be strong without advanced details.

            vague: True only when important information
                is missing and clarification would help.
                Short answers are not necessarily vague.

            quote: At least three consecutive words copied
                directly from the latest candidate answer.
                If the entire answer contains fewer than
                three words, quote the complete answer.
                Never invent or paraphrase evidence.

            demonstrated_depth: True only when the answer
                demonstrates relevant deeper technical
                understanding, mechanisms, implementation
                details or meaningful reasoning.
                Strong foundational answers do not
                automatically demonstrate advanced depth.
        """

        if self.question_recovery_required:
            return {
                "ok": False,
                "error": "question_delivery_incomplete",
                "suggested_next": {
                    "action": "wait_for_answer",
                    "reason": "question_recovery",
                },
            }

        print("\n===== UPDATE COVERAGE CALLED =====")
        print("Skill:", skill)
        print("Level:", level)
        print("Vague:", vague)
        print("Demonstrated depth:", demonstrated_depth)
        print("Quote:", quote)
        print("Current turn:", self.state.turn_count)

        result = self.toolbox.update_coverage(
            skill=skill,
            level=level,
            vague=vague,
            quote=quote,
            demonstrated_depth=demonstrated_depth,
        )

        if result.get("ok"):

            self._waiting_question_number = None
            self._restart_thinking_after_playback = False

            self.prepare_next_action(
                result["suggested_next"]
            )

        elif (
            result.get("suggested_next", {}).get("action")
            in (
                "wrap_up",
                "end",
                "classify_non_answer",
            )
        ):
            self._pending_question = None

        await self._attach_resume_context(result)

        print("\n===== UPDATE COVERAGE RESULT =====")
        print("Tool result:", result)

        return result

    # ==================================================
    # TOOL 5: HANDLE NON-ANSWER
    # ==================================================

    @function_tool()
    async def handle_non_answer(
        self,
        reason: str,
        quote: str,
    ) -> dict:
        """Handle a genuine non-answer candidate message.

        Does not assess technical knowledge or consume
        an additional assessment question.

        A verified skip resolves the existing question
        without creating a technical assessment.

        Do not use for incorrect technical answers,
        vague technical answers or explicit unknown answers.

        Args:
            reason: One of repeat_request,
                clarification_request, audio_issue,
                conversation, thinking_request,
                skip_request or incomplete_answer.

                incomplete_answer means the candidate
                has produced an obvious unfinished
                speech fragment.

                Allow the candidate to continue without
                assigning a score or asking a new question.

                thinking_request means the candidate
                explicitly asks for time to think.

                skip_request means the candidate
                explicitly asks to skip the current question.

            quote: Exact words from the latest candidate
                message. Use the complete message if it
                contains fewer than three words.

                Prefer the complete message for thinking
                requests, skip requests and unfinished
                speech fragments.
        """

        if self.question_recovery_required:
            return {
                "ok": False,
                "error": "question_delivery_incomplete",
                "suggested_next": {
                    "action": "wait_for_answer",
                    "reason": "question_recovery",
                },
            }

        print("\n===== HANDLE NON-ANSWER CALLED =====")
        print("Reason:", reason)
        print("Quote:", quote)

        result = self.toolbox.handle_non_answer(
            reason=reason,
            quote=quote,
        )

        next_action = result.get(
            "suggested_next",
            {},
        )

        action_type = next_action.get("action")

        if result.get("ok"):

            # Always use the validated reason returned
            # by the toolbox rather than trusting the
            # original LLM-provided classification.
            validated_reason = result.get(
                "reason",
                reason,
            )

            self._pending_question = None

            if result.get("skipped") or (
                validated_reason == "skip_request"
            ):
                # The previous question is resolved.
                self._waiting_question_number = None
                self._restart_thinking_after_playback = False

                self.state.stop_thinking_time()

                # Schedule the next question if the
                # policy authorizes one.
                self.prepare_next_action(next_action)

                await self._attach_resume_context(result)

            elif validated_reason == "thinking_request":

                # The toolbox has already registered
                # the explicit thinking request.
                #
                # Pause its timer during acknowledgement
                # playback, then restart without increasing
                # extra_time_requests a second time.
                self.state.thinking.stop_waiting()

                self._schedule_thinking_after_playback(
                    restart=True,
                )

            elif action_type == "repeat_current_question":

                # Repeating an existing question must
                # not create another question record.
                self.state.thinking.stop_waiting()

                self._schedule_thinking_after_playback(
                    restart=True,
                )

            elif action_type == "wait_for_answer":

                self.state.thinking.stop_waiting()

                self._schedule_thinking_after_playback(
                    restart=True,
                )

            elif action_type in ("wrap_up", "end"):

                self._waiting_question_number = None
                self._restart_thinking_after_playback = False

                self.state.stop_thinking_time()

        elif action_type in ("wrap_up", "end"):

            self._pending_question = None
            self._waiting_question_number = None
            self._restart_thinking_after_playback = False

        print("Tool result:", result)

        return result

    # ==================================================
    # INTERVIEW COMPLETION
    # ==================================================

    def _accept_termination(self, result: dict) -> None:
        """Signal successful termination to the worker."""

        if not result.get("ended"):
            return

        self._pending_question = None
        self._waiting_question_number = None
        self._restart_thinking_after_playback = False

        self.state.stop_thinking_time()

        # Preserve the first successful termination reason.
        if self.finished.is_set():
            return

        self.end_reason = result.get(
            "reason",
            "unknown",
        )

        self.finished.set()

        print("\n===== INTERVIEW TERMINATION ACCEPTED =====")
        print("Reason:", self.end_reason)

        print(
            "Questions recorded:",
            self.state.question_count(),
        )

        print(
            "Answers assessed:",
            self.state.answered_count(),
        )

        print(
            "Questions skipped:",
            self.state.skipped_count(),
        )

        print(
            "Questions resolved:",
            self.state.resolved_count(),
        )

    # ==================================================
    # TOOL 6: END INTERVIEW
    # ==================================================

    @function_tool()
    async def end_interview(
        self,
        reason: str,
        candidate_requested: bool = False,
        quote: str = "",
    ) -> dict:
        """Request interview termination.

        The policy engine decides whether termination
        is permitted.

        Normal termination must allow the final
        assessment question to be answered or explicitly
        skipped.

        The hard time limit and verified candidate
        withdrawal can override pending assessments.

        Args:
            reason: Why the interview should end.

            candidate_requested: True only when the
                candidate explicitly requests withdrawal.

            quote: Exact words from the latest candidate
                message requesting withdrawal.
                Leave empty for normal termination.
        """

        print("\n===== END INTERVIEW CALLED =====")
        print("Reason:", reason)
        print("Candidate requested:", candidate_requested)

        result = self.toolbox.end_interview(
            reason=reason,
            candidate_requested=candidate_requested,
            quote=quote,
        )

        self._accept_termination(result)

        print("Tool result:", result)

        return result

    # ==================================================
    # APPLICATION-CONTROLLED TIME LIMIT
    # ==================================================

    def terminate_on_time_limit(self) -> dict:
        """Allow the worker to enforce the hard time limit.

        Does not require an LLM tool call.

        The toolbox still validates elapsed time.
        The worker is responsible for delivering the
        closing message and closing the session.
        """

        if self.finished.is_set():
            return {
                "ended": True,
                "reason": self.end_reason,
            }

        elapsed = self.state.elapsed_minutes(
            self.toolbox.clock()
        )

        if elapsed < self.state.max_minutes:
            return {
                "ended": False,
                "reason": "time_limit_not_reached",
            }

        result = self.toolbox.end_interview(
            reason="Application time limit reached",
        )

        self._accept_termination(result)

        return result


# ==================================================
# INTERVIEWER FACTORY
# ==================================================


def build_interviewer(
    job_path: str | Path,
    resume_path: str | Path,
    interview_id: str = "demo",
    *,
    enable_semantic: bool = False,
) -> tuple[InterviewerAgent, InterviewState]:
    """Load job and resume data and initialize the agent."""

    job = json.loads(
        Path(job_path).read_text(
            encoding="utf-8"
        )
    )

    if enable_semantic:
        from ingest.interview_index import (
            InterviewResumeIndex,
        )

        resume_index = InterviewResumeIndex(
            resume_path,
            enable_semantic=True,
        )

    else:
        resume_data = json.loads(
            Path(resume_path).read_text(
                encoding="utf-8"
            )
        )

        chunks = [
            ResumeChunk(**chunk)
            for chunk in resume_data
        ]

        resume_index = KeywordResumeIndex(chunks)

    state = InterviewState.from_job(
        interview_id,
        "job-1",
        "resume-1",
        job["skills"],
    )

    toolbox = InterviewToolbox(
        state,
        resume_index,
    )

    interviewer = InterviewerAgent(
        state,
        toolbox,
        job["title"],
    )

    return interviewer, state
