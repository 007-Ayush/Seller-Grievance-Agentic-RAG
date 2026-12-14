from collections.abc import Callable

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.security import decode_access_token
from tests.support import Account


def _register(client: TestClient, email: str, password: str = "correct-horse-battery"):
    return client.post("/auth/register", json={"email": email, "password": password})


def _login(client: TestClient, username: str, password: str):
    return client.post("/auth/login", data={"username": username, "password": password})


def test_register_succeeds_without_leaking_password(client: TestClient) -> None:
    response = _register(client, "alice@example.com")

    assert response.status_code == 201
    body = response.json()
    assert body["email"] == "alice@example.com"
    assert body["is_active"] is True
    assert isinstance(body["id"], int)
    assert "password" not in body
    assert "hashed_password" not in body


def test_register_stores_email_lowercase(client: TestClient) -> None:
    response = _register(client, "Alice@Example.com")

    assert response.status_code == 201
    assert response.json()["email"] == "alice@example.com"


def test_register_duplicate_email_returns_409(client: TestClient) -> None:
    _register(client, "alice@example.com")

    response = _register(client, "alice@example.com")

    assert response.status_code == 409
    assert response.json() == {"detail": "Email already registered"}


def test_register_duplicate_email_is_case_insensitive(client: TestClient) -> None:
    _register(client, "alice@example.com")

    response = _register(client, "ALICE@example.com")

    assert response.status_code == 409


def test_register_invalid_email_returns_422(client: TestClient) -> None:
    response = _register(client, "not-an-email")

    assert response.status_code == 422


def test_register_short_password_returns_422(client: TestClient) -> None:
    response = _register(client, "alice@example.com", password="short")

    assert response.status_code == 422


def test_login_returns_bearer_token_for_the_user(client: TestClient, user: Account) -> None:
    response = _login(client, user.email, user.password)

    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    assert decode_access_token(body["access_token"]) == str(user.user.id)


def test_login_wrong_password_returns_401(client: TestClient, user: Account) -> None:
    response = _login(client, user.email, "wrong-password")

    assert response.status_code == 401
    assert response.json() == {"detail": "Incorrect email or password"}
    assert response.headers["www-authenticate"] == "Bearer"


def test_login_unknown_email_returns_401(client: TestClient) -> None:
    response = _login(client, "nobody@example.com", "whatever-password")

    assert response.status_code == 401
    assert response.json() == {"detail": "Incorrect email or password"}


def test_login_email_is_case_insensitive(client: TestClient, user: Account) -> None:
    response = _login(client, "ALICE@Example.COM", user.password)

    assert response.status_code == 200


def test_login_inactive_user_returns_401(
    client: TestClient, db: Session, make_user: Callable[..., Account]
) -> None:
    account = make_user("inactive@example.com")
    account.user.is_active = False
    db.commit()

    response = _login(client, account.email, account.password)

    assert response.status_code == 401
