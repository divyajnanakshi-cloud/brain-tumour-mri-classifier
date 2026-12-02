"""Plain-language explanations and chat replies from an LLM served by Groq."""
from __future__ import annotations

import logging
from typing import Optional

log = logging.getLogger(__name__)

UNAVAILABLE_REPORT = "AI explanation currently unavailable. Please try again later."
UNAVAILABLE_CHAT = "Chatbot temporarily unavailable."


def build_report_prompt(prediction: str, confidence: float, user_question: Optional[str] = None) -> str:
    """Prompt asking the LLM to explain an MRI classification result calmly, without diagnosing."""
    risk_note = "HIGH RISK" if prediction == "tumorous" else "LOW RISK"
    question = user_question or "Provide a general overview of these results."
    return f"""
    You are a brain health assistant (NOT a doctor).
    MRI Result:
    - Prediction: {prediction}
    - Confidence: {confidence:.2f}
    - Risk Level: {risk_note}

    Explain clearly:
    1. What this result suggests
    2. Possible symptoms (general only)
    3. What the user should do next
    Keep it calm and not alarming.
    User question: {question}
    """


def build_chat_prompt(message: str, last_prediction: Optional[str], confidence: Optional[float]) -> str:
    """Prompt for the follow-up chatbot, grounded in the user's last MRI result."""
    context = f"""
    Previous MRI Result:
    Prediction: {last_prediction}
    Confidence: {confidence}
    """
    return f"You are a brain health assistant. Do NOT diagnose. Context: {context} User: {message}"


class LLMClient:
    """Thin wrapper around the Groq chat API. ``complete`` returns ``None`` when unavailable."""

    def __init__(self, api_key: Optional[str], model: str) -> None:
        self.model = model
        self._client = None
        if api_key:
            from groq import Groq

            self._client = Groq(api_key=api_key)
        else:
            log.warning("GROQ_API_KEY is not set; AI explanations and chat are disabled.")

    def complete(self, prompt: str) -> Optional[str]:
        """Send a single-turn prompt and return the reply text, or ``None`` on failure."""
        if self._client is None:
            return None
        try:
            resp = self._client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=self.model,
            )
            return resp.choices[0].message.content
        except Exception as exc:  # noqa: BLE001
            log.error("Groq error: %s", exc)
            return None
