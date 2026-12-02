import sqlite3

from werkzeug.security import generate_password_hash

from brain_app import auth as auth_module
from brain_app.auth import is_safe_redirect
from brain_app.llm import UNAVAILABLE_CHAT, build_chat_prompt, build_report_prompt
from brain_app.mailer import build_otp_message, generate_otp


def _add_user(app, email="a@example.com", password="pw", name="Asha"):
    conn = sqlite3.connect(app.config["DATABASE_PATH"])
    conn.execute(
        "INSERT INTO users (name, email, password) VALUES (?, ?, ?)",
        (name, email, generate_password_hash(password)),
    )
    conn.commit()
    conn.close()


def test_database_created_on_startup(app):
    conn = sqlite3.connect(app.config["DATABASE_PATH"])
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    conn.close()
    assert {"users", "temp_users", "history", "donations", "stories"} <= tables


def test_public_pages_render(client):
    for path in ("/", "/about", "/dashboard", "/directories", "/donation", "/vos", "/login"):
        assert client.get(path).status_code == 200, path


def test_home_requires_login(client):
    resp = client.get("/home")
    assert resp.status_code == 302 and "/login" in resp.headers["Location"]


def test_login_flow_and_safe_redirect(app, client):
    _add_user(app)
    bad = client.post("/login", data={"email": "a@example.com", "password": "wrong"})
    assert b"Incorrect password" in bad.data
    resp = client.post("/login?next=https://evil.example", data={"email": "a@example.com", "password": "pw"})
    assert resp.status_code == 302 and resp.headers["Location"].endswith("/home")


def test_predict_requires_login_and_reports_missing_model(app, client, png_bytes):
    import io

    assert client.post("/predict").status_code == 401
    _add_user(app)
    client.post("/login", data={"email": "a@example.com", "password": "pw"})
    assert client.post("/predict", data={}).status_code == 400
    resp = client.post("/predict", data={"file": (io.BytesIO(png_bytes), "scan.png")},
                       content_type="multipart/form-data")
    assert resp.status_code == 503


def test_chat_without_api_key_falls_back(client):
    resp = client.post("/chat", json={"message": "hi"})
    assert resp.get_json() == {"reply": UNAVAILABLE_CHAT}


def test_send_otp_never_returns_code(app, client, monkeypatch):
    _add_user(app)
    monkeypatch.setattr(auth_module, "send_email_otp", lambda *a, **k: True)
    resp = client.post("/send_otp", json={"email": "a@example.com"})
    assert resp.status_code == 200 and "otp" not in resp.get_json()


def test_reset_password_requires_verified_otp(app, client, monkeypatch):
    _add_user(app)
    assert client.post("/reset_password", json={"email": "a@example.com", "password": "new"}).status_code == 403

    monkeypatch.setattr(auth_module, "generate_otp", lambda: "1234")
    monkeypatch.setattr(auth_module, "send_email_otp", lambda *a, **k: True)
    client.post("/send_otp", json={"email": "a@example.com"})
    assert client.post("/verify_otp", json={"email": "a@example.com", "otp": "0000"}).status_code == 400
    assert client.post("/verify_otp", json={"email": "a@example.com", "otp": "1234"}).status_code == 200
    assert client.post("/reset_password", json={"email": "a@example.com", "password": "new"}).status_code == 200
    login = client.post("/login", data={"email": "a@example.com", "password": "new"})
    assert login.status_code == 302


def test_signup_otp_flow(app, client, monkeypatch):
    monkeypatch.setattr(auth_module, "generate_otp", lambda: "4321")
    monkeypatch.setattr(auth_module, "send_email_otp", lambda *a, **k: True)
    assert client.post("/signup_init", json={"name": "B", "email": "b@example.com", "password": "x"}).status_code == 200
    assert client.post("/signup_verify", json={"email": "b@example.com", "otp": "1111"}).status_code == 400
    assert client.post("/signup_verify", json={"email": "b@example.com", "otp": "4321"}).status_code == 200
    assert client.post("/signup_init", json={"name": "B", "email": "b@example.com", "password": "x"}).status_code == 400


def test_is_safe_redirect():
    assert is_safe_redirect("/home")
    for bad in (None, "", "https://evil.example", "//evil.example", "javascript:alert(1)"):
        assert not is_safe_redirect(bad)


def test_otp_and_prompts():
    otp = generate_otp()
    assert len(otp) == 4 and otp.isdigit()
    msg = build_otp_message("from@x", "to@x", "1234", is_signup=True)
    assert "Verify" in msg["Subject"] and "1234" in msg.get_payload()
    assert "HIGH RISK" in build_report_prompt("tumorous", 0.9)
    assert "LOW RISK" in build_report_prompt("nontumorous", 0.9)
    assert "Do NOT diagnose" in build_chat_prompt("hello", "tumorous", 0.9)
