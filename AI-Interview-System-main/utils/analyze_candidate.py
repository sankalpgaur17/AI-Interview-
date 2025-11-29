import asyncio
from typing import Dict, Any, Tuple
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from utils.llm_call import get_response_from_llm, parse_json_response
from utils.prompts import next_question_generation, feedback_generation

# Thread pool for CPU-bound tasks
executor = ThreadPoolExecutor(max_workers=4)

FALLBACK_QUESTION = (
    "Can you describe one of your most impactful projects and your personal contribution?"
)
FALLBACK_FEEDBACK = {
    "feedback": "Good effort. Try to be more specific about your role, actions, and measurable results.",
    "score": 6.0,
}

def _safe_parse(response) -> Dict[str, Any]:
    """Parse response safely; never throws."""
    try:
        data = parse_json_response(response)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}

@lru_cache(maxsize=128)
def _cache_key(prompt: str) -> str:
    """Generate cache key for prompt (if needed)"""
    return hash(prompt)

async def _make_llm_call_async(prompt: str) -> Dict[str, Any]:
    """Runs LLM call in thread executor safely."""
    try:
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(executor, get_response_from_llm, prompt)
        return _safe_parse(response)
    except Exception:
        return {}  # do NOT raise — return safe empty dict


async def get_next_question(previous_question, candidate_response, resume_highlights, job_description) -> str:
    prompt = next_question_generation.format(
        previous_question=previous_question,
        candidate_response=candidate_response,
        resume_highlights=resume_highlights,
        job_description=job_description,
    )

    data = await _make_llm_call_async(prompt)
    next_q = data.get("next_question")

    if not next_q or not isinstance(next_q, str):
        return FALLBACK_QUESTION

    return next_q.strip() or FALLBACK_QUESTION


async def get_feedback_of_candidate_response(question, candidate_response, job_description, resume_highlights) -> Dict[str, Any]:
    prompt = feedback_generation.format(
        question=question,
        candidate_response=candidate_response,
        job_description=job_description,
        resume_highlights=resume_highlights,
    )

    data = await _make_llm_call_async(prompt)

    feedback_text = data.get("feedback")
    score = data.get("score")

    # Validate feedback
    if not feedback_text or not isinstance(feedback_text, str):
        feedback_text = FALLBACK_FEEDBACK["feedback"]

    # Validate score
    try:
        score = float(score)
        if not (0 <= score <= 10):
            score = FALLBACK_FEEDBACK["score"]
    except Exception:
        score = FALLBACK_FEEDBACK["score"]

    return {"feedback": feedback_text.strip(), "score": score}


async def analyze_candidate_response_and_generate_new_question(
    question,
    candidate_response,
    job_description,
    resume_highlights,
    timeout: float = 30.0,
) -> Tuple[str, Dict[str, Any]]:
    """
    Always returns (next_question, feedback) — never raises errors.
    """

    try:
        feedback_task = get_feedback_of_candidate_response(
            question, candidate_response, job_description, resume_highlights
        )
        next_question_task = get_next_question(
            question, candidate_response, resume_highlights, job_description
        )

        feedback, next_question = await asyncio.wait_for(
            asyncio.gather(feedback_task, next_question_task),
            timeout=timeout,
        )

        return next_question, feedback

    except Exception:
        # FINAL FALLBACK safe result
        return FALLBACK_QUESTION, FALLBACK_FEEDBACK.copy()
