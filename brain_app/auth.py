"""Login, e-mail-verified sign-up (OTP), logout and OTP-protected password reset."""
from __future__ import annotations

from urllib.parse import urlparse

from flask import Flask, current_app, jsonify, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from .db import get_db
from .mailer import generate_otp, send_email_otp


def is_safe_redirect(target: str | None) -> bool:
    """Only allow same-site relative paths as post-login redirects (prevents open redirects)."""
    if not target:
        return False
    parsed = urlparse(target)
    return not parsed.scheme and not parsed.netloc and target.startswith("/") and not target.startswith("//")


def register(app: Flask) -> None:
    """Attach the authentication routes to ``app``."""

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            email = request.form.get("email")
            password = request.form.get("password") or ""
            conn = get_db()
            user = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
            conn.close()

            if not user:
                return render_template("login.html", error="Account not found. Please sign up.")
            if not check_password_hash(user["password"], password):
                return render_template("login.html", error="Incorrect password")

            session["user"] = user["name"]
            session["user_id"] = user["id"]
            next_page = request.args.get("next")
            return redirect(next_page if is_safe_redirect(next_page) else url_for("home"))

        return render_template("login.html", next=request.args.get("next"))

    @app.route("/signup_init", methods=["POST"])
    def signup_init():
        data = request.get_json(silent=True) or {}
        name, email, password = data.get("name"), data.get("email"), data.get("password")
        if not (name and email and password):
            return jsonify({"error": "Name, email and password are required"}), 400

        conn = get_db()
        if conn.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
            conn.close()
            return jsonify({"error": "User already exists"}), 400

        otp = generate_otp()
        conn.execute(
            "INSERT OR REPLACE INTO temp_users (email, name, password, otp, otp_expiry) "
            "VALUES (?, ?, ?, ?, datetime('now', '+10 minutes'))",
            (email, name, generate_password_hash(password), otp),
        )
        conn.commit()
        conn.close()

        if send_email_otp(current_app.config, email, otp, is_signup=True):
            return jsonify({"success": True, "message": "OTP sent to email"})
        return jsonify({"error": "Failed to send OTP email"}), 500

    @app.route("/signup_verify", methods=["POST"])
    def signup_verify():
        data = request.get_json(silent=True) or {}
        email, otp = data.get("email"), data.get("otp")

        conn = get_db()
        temp_user = conn.execute(
            "SELECT * FROM temp_users WHERE email = ? AND otp = ? AND otp_expiry >= datetime('now')",
            (email, otp),
        ).fetchone()
        if not temp_user:
            conn.close()
            return jsonify({"error": "Invalid or expired OTP"}), 400

        cursor = conn.execute(
            "INSERT INTO users (name, email, password) VALUES (?, ?, ?)",
            (temp_user["name"], email, temp_user["password"]),
        )
        conn.execute("DELETE FROM temp_users WHERE email = ?", (email,))
        conn.commit()
        conn.close()

        session["user"] = temp_user["name"]
        session["user_id"] = cursor.lastrowid
        return jsonify({"success": True, "message": "Account verified and created successfully"})

    @app.route("/logout")
    def logout():
        session.pop("user", None)
        session.pop("user_id", None)
        return redirect(url_for("login"))

    @app.route("/send_otp", methods=["POST"])
    def send_otp():
        data = request.get_json(silent=True) or {}
        email = data.get("email")
        if not email:
            return jsonify({"error": "Email is required"}), 400

        conn = get_db()
        table = "users"
        if not conn.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
            table = "temp_users"  # resend for a pending sign-up
            if not conn.execute("SELECT 1 FROM temp_users WHERE email = ?", (email,)).fetchone():
                conn.close()
                return jsonify({"error": "Account not found"}), 404

        otp = generate_otp()
        if not send_email_otp(current_app.config, email, otp, is_signup=(table == "temp_users")):
            conn.close()
            return jsonify({"error": "Failed to send email. Please check SMTP configuration."}), 500

        conn.execute(
            f"UPDATE {table} SET otp = ?, otp_expiry = datetime('now', '+10 minutes') WHERE email = ?",
            (otp, email),
        )
        conn.commit()
        conn.close()
        # The OTP itself is never returned to the browser.
        return jsonify({"success": True, "message": "OTP sent"})

    @app.route("/verify_otp", methods=["POST"])
    def verify_otp():
        data = request.get_json(silent=True) or {}
        email, otp = data.get("email"), data.get("otp")

        conn = get_db()
        user = conn.execute("SELECT otp FROM users WHERE email = ?", (email,)).fetchone()
        if not user or not otp or user["otp"] != otp:
            conn.close()
            return jsonify({"error": "Invalid OTP"}), 400
        valid = conn.execute(
            "SELECT 1 FROM users WHERE email = ? AND otp = ? AND otp_expiry >= datetime('now')",
            (email, otp),
        ).fetchone()
        conn.close()
        if not valid:
            return jsonify({"error": "OTP has expired"}), 400

        session["reset_email"] = email  # authorises exactly one password reset for this address
        return jsonify({"success": True, "message": "OTP verified"})

    @app.route("/reset_password", methods=["POST"])
    def reset_password():
        data = request.get_json(silent=True) or {}
        email, new_password = data.get("email"), data.get("password")
        if not email or not new_password:
            return jsonify({"error": "Email and new password are required"}), 400
        if session.get("reset_email") != email:
            return jsonify({"error": "Please verify the OTP sent to your email first"}), 403

        conn = get_db()
        conn.execute(
            "UPDATE users SET password = ?, otp = NULL, otp_expiry = NULL WHERE email = ?",
            (generate_password_hash(new_password), email),
        )
        conn.commit()
        conn.close()
        session.pop("reset_email", None)
        return jsonify({"success": True, "message": "Password reset successfully"})
