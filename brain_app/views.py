"""Page routes: landing, about, MRI upload, survivor stories, donations and hospital directory."""
from __future__ import annotations

import base64

from flask import Flask, redirect, render_template, request, session, url_for
from werkzeug.wrappers import Response

from .db import get_db


def register(app: Flask) -> None:
    """Attach the page routes to ``app`` (endpoint names match the templates' url_for calls)."""

    @app.route("/")
    def landing() -> str:
        return render_template("landing.html")

    @app.route("/about")
    def about() -> str:
        return render_template("about.html")

    @app.route("/home")
    def home() -> str | Response:
        if "user" not in session:
            return redirect(url_for("login"))
        return render_template("uploadmri.html")

    @app.route("/dashboard")
    def dashboard() -> str:
        return render_template("uploadmri.html")

    @app.route("/directories")
    def directories() -> str:
        return render_template("contacts.html")

    @app.route("/donation")
    def donation() -> str:
        conn = get_db()
        donations = conn.execute("SELECT * FROM donations ORDER BY id DESC").fetchall()
        conn.close()
        return render_template("MSdonation.html", donations=donations)

    @app.route("/submit_seek", methods=["POST"])
    def submit_seek() -> Response:
        form = request.form
        image_data = None
        files = request.files.getlist("proof")
        if files and files[0].filename:
            image_data = base64.b64encode(files[0].read()).decode("utf-8")

        conn = get_db()
        conn.execute(
            "INSERT INTO donations (name, contact, hospital, case_id, amount, story, image_data) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                form.get("name"),
                form.get("contact"),
                form.get("hospital"),
                form.get("case_id"),
                form.get("amount"),
                form.get("story"),
                image_data,
            ),
        )
        conn.commit()
        conn.close()
        return redirect(url_for("donation"))

    @app.route("/vos")
    def vos() -> str:
        conn = get_db()
        stories = conn.execute("SELECT * FROM stories ORDER BY id DESC").fetchall()
        conn.close()
        return render_template("vos.html", stories=stories)

    @app.route("/add_story", methods=["POST"])
    def add_story() -> Response:
        if "user" not in session:
            return redirect(url_for("login"))
        conn = get_db()
        conn.execute(
            "INSERT INTO stories (author, title, journey, medications) VALUES (?, ?, ?, ?)",
            (
                session["user"],
                request.form.get("title"),
                request.form.get("journey"),
                request.form.get("medications"),
            ),
        )
        conn.commit()
        conn.close()
        return redirect(url_for("vos"))
