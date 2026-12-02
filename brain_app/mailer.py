"""One-time-password generation and e-mail delivery over SMTP."""
from __future__ import annotations

import logging
import secrets
import smtplib
from email.mime.text import MIMEText
from typing import Mapping

log = logging.getLogger(__name__)

OTP_LENGTH = 4  # the login page has four OTP input boxes


def generate_otp(length: int = OTP_LENGTH) -> str:
    """Return a cryptographically random numeric code of ``length`` digits."""
    return "".join(secrets.choice("0123456789") for _ in range(length))


def build_otp_message(sender: str, recipient: str, otp: str, is_signup: bool) -> MIMEText:
    """Build the OTP e-mail for either sign-up verification or password reset."""
    subject = "brAIn - Verify your email" if is_signup else "brAIn - Password Reset OTP"
    msg = MIMEText(f"Your OTP is: {otp}\nIt will expire in 10 minutes.")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient
    return msg


def send_email_otp(config: Mapping, recipient: str, otp: str, is_signup: bool = False) -> bool:
    """Send an OTP e-mail using the SMTP settings in ``config``. Returns True on success."""
    user, password = config.get("SMTP_USER"), config.get("SMTP_PASSWORD")
    if not user or not password:
        log.error("SMTP_USER / SMTP_PASSWORD are not set; cannot send OTP e-mail.")
        return False
    try:
        msg = build_otp_message(user, recipient, otp, is_signup)
        with smtplib.SMTP(config["SMTP_SERVER"], config["SMTP_PORT"]) as server:
            server.starttls()
            server.login(user, password)
            server.send_message(msg)
        return True
    except Exception as exc:  # noqa: BLE001 - any SMTP failure is reported to the user
        log.error("Email sending error: %s", exc)
        return False
