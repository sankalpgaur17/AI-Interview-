import re
import random
from typing import List, Tuple

from utils.llm_call import get_response_from_llm, parse_json_response
from utils.prompts import basic_details


def _coerce_list(value) -> List[str]:
    """
    Ensure resume_highlights is always a clean list[str].
    Accepts list/str/None and normalizes into list[str].
    """
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]

    # Convert a paragraph or bullet string into a list
    parts = re.split(r"[\n\r•\-]+", str(value))
    return [p.strip(" .") for p in parts if p.strip(" .")]


def extract_resume_info_using_llm(resume_content: str) -> Tuple[str, List[str]]:
    """
    Extract candidate name and resume highlights using the LLM.
    Defensive against missing/invalid JSON keys.
    """
    # Build prompt
    final_prompt = basic_details.format(resume_content=resume_content)

    # Call LLM
    raw = get_response_from_llm(final_prompt)

    # Parse as JSON defensively
    data = {}
    try:
        data = parse_json_response(raw) or {}
    except Exception as e:
        # Keep running even if parse fails
        print(f"[basic_details] parse_json_response error: {e}. Raw: {raw!r}")

    # Flexible key lookup + safe defaults
    name = (
        data.get("name")
        or data.get("full_name")
        or data.get("candidate_name")
        or ""
    )

    highlights = (
        data.get("resume_highlights")
        or data.get("highlights")
        or data.get("summary_points")
        or []
    )

    return str(name).strip(), _coerce_list(highlights)


# ---- Message templates ----

ai_greeting_messages = [
    lambda name, interviewer_name: (
        f"Hi {name}, welcome to this AI interview! My name is {interviewer_name} and I'll be your interviewer today. "
        "Let's get started!\n\nCan you tell me a bit about yourself and what you're looking for in a job?"
    ),
    lambda name, interviewer_name: (
        f"Hi {name}, welcome to this AI interview! My name is {interviewer_name} and I'll be your interviewer today. "
        "Let's get started!\n\nCan you give me a quick overview of your background and experience?"
    ),
    lambda name, interviewer_name: (
        f"Hi {name}, welcome to this AI interview! My name is {interviewer_name} and I'll be your interviewer today. "
        "Let's get started!\n\nCan you tell me a little bit about your goals and aspirations?"
    ),
    lambda name, interviewer_name: (
        f"Hi {name}, welcome to this AI interview! My name is {interviewer_name} and I'll be your interviewer today. "
        "Let's get started!\n\nCan you briefly introduce yourself and tell me about your achievements and skills?"
    ),
]

final_thanks_for_taking_interview_msgs = [
    lambda name: f"Thanks for taking the time to chat today, {name}. I really enjoyed our conversation. Wishing you all the best in your career!",
    lambda name: f"It was great speaking with you, {name}. I hope the interview was a valuable experience for you. Good luck moving forward!",
    lambda name: f"Appreciate your time today, {name}. Best of luck with the rest of your job applications and interviews!",
    lambda name: f"Thank you for the engaging conversation, {name}. I wish you success in your job hunt and future endeavors!",
    lambda name: f"It was a pleasure talking to you, {name}. I hope the interview helped clarify your goals. All the best!",
    lambda name: f"Thanks again for your time, {name}. I hope you found the interview insightful. Good luck on your journey ahead!",
]


def get_ai_greeting_message(name: str, interviewer_name: str = "Alex") -> str:
    return random.choice(ai_greeting_messages)(name, interviewer_name)


def get_final_thanks_message(name: str) -> str:
    return random.choice(final_thanks_for_taking_interview_msgs)(name)
