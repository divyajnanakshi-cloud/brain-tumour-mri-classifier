"""brAIn: a Flask web app for brain-tumour MRI screening with Grad-CAM and an LLM assistant."""
from __future__ import annotations

import logging
from typing import Any, Mapping, Optional

from flask import Flask, session

from .config import Config
from .db import init_db
from .inference import TumorClassifier
from .llm import LLMClient


def create_app(overrides: Optional[Mapping[str, Any]] = None) -> Flask:
    """Application factory: load config, create the database and register all routes."""
    logging.basicConfig(level=logging.INFO)
    app = Flask(__name__)
    app.config.from_object(Config)
    if overrides:
        app.config.update(overrides)

    init_db(app.config["DATABASE_PATH"])

    # Heavy resources are attached to the app and created lazily / once.
    app.extensions["classifier"] = TumorClassifier(app.config["MODEL_PATH"])
    app.extensions["llm"] = LLMClient(app.config.get("GROQ_API_KEY"), app.config["LLM_MODEL"])

    @app.before_request
    def make_session_permanent() -> None:
        session.permanent = True

    @app.context_processor
    def inject_user() -> dict:
        return {"user": session.get("user")}

    from . import auth, predict, views

    views.register(app)
    auth.register(app)
    predict.register(app)
    return app
