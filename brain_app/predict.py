"""MRI prediction endpoint (CNN + Grad-CAM + LLM explanation) and the follow-up chatbot."""
from __future__ import annotations

import logging

from flask import Flask, current_app, jsonify, request, session

from .db import get_db
from .inference import InvalidImageError, ModelNotFoundError, TumorClassifier
from .llm import UNAVAILABLE_CHAT, UNAVAILABLE_REPORT, LLMClient, build_chat_prompt, build_report_prompt

log = logging.getLogger(__name__)


def _classifier() -> TumorClassifier:
    return current_app.extensions["classifier"]


def _llm() -> LLMClient:
    return current_app.extensions["llm"]


def register(app: Flask) -> None:
    """Attach ``/predict`` and ``/chat`` to ``app``."""

    @app.route("/predict", methods=["POST"])
    def predict():
        if "user" not in session:
            return "Unauthorized", 401
        file = request.files.get("file")
        if file is None:
            return "No file uploaded", 400
        if file.filename == "":
            return "No selected file", 400

        try:
            result = _classifier().predict(file.read())
        except InvalidImageError as exc:
            return str(exc), 400
        except ModelNotFoundError as exc:
            log.error("%s", exc)
            return "Model file is not available on the server.", 503

        session["last_prediction"] = result.label
        session["confidence"] = result.confidence

        # Store history and compare with the user's previous scan.
        previous = None
        user_id = session.get("user_id")
        if user_id:
            conn = get_db()
            prev = conn.execute(
                "SELECT prediction FROM history WHERE user_id = ? ORDER BY id DESC LIMIT 1", (user_id,)
            ).fetchone()
            previous = prev["prediction"] if prev else None
            conn.execute(
                "INSERT INTO history (user_id, prediction, confidence) VALUES (?, ?, ?)",
                (user_id, result.label, result.confidence),
            )
            conn.commit()
            conn.close()

        explanation = _llm().complete(build_report_prompt(result.label, result.confidence))
        return jsonify(
            {
                "prediction": result.label.strip().lower(),
                "confidence": round(result.confidence, 3),
                "explanation": explanation or UNAVAILABLE_REPORT,
                "heatmap": result.heatmap_jpeg_b64,
                "previous_prediction": previous,
            }
        )

    @app.route("/chat", methods=["POST"])
    def chat():
        data = request.get_json(silent=True) or {}
        prompt = build_chat_prompt(
            data.get("message", ""), session.get("last_prediction"), session.get("confidence")
        )
        reply = _llm().complete(prompt)
        return jsonify({"reply": reply or UNAVAILABLE_CHAT})
