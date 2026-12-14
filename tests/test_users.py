from datetime import timedelta

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.security import create_access_token
from tests.support import Account


def test_me_returns_current_user(
    client: TestClient, user: Account, headers: dict[str, str]
) -> None:
    response = client.get("/users/me", headers=headers)

    assert response.status_code == 200
    body = response.json()
    assert body["id"] == user.user.id
    assert body["email"] == "alice@example.com"
    assert "hashed_password" not in body


def test_me_without_token_returns_401(client: TestClient) -> None:
    response = client.get("/users/me")

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_me_with_malformed_token_returns_401(client: TestClient) -> None:
    response = client.get("/users/me", headers={"Authorization": "Bearer not-a-jwt"})

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_me_with_expired_token_returns_401(client: TestClient, user: Account) -> None:
    token = create_access_token(str(user.user.id), timedelta(minutes=-1))

    response = client.get("/users/me", headers={"Authorization": f"Bearer {token}"})

    assert response.status_code == 401


def test_me_with_non_numeric_subject_returns_401(client: TestClient) -> None:
    token = create_access_token("not-a-user-id")

    response = client.get("/users/me", headers={"Authorization": f"Bearer {token}"})

    assert response.status_code == 401


def test_me_with_token_of_deleted_user_returns_401(
    client: TestClient, db: Session, user: Account, headers: dict[str, str]
) -> None:
    db.delete(user.user)
    db.commit()

    response = client.get("/users/me", headers=headers)

    assert response.status_code == 401


def test_me_with_inactive_user_returns_401(
    client: TestClient, db: Session, user: Account, headers: dict[str, str]
) -> None:
    user.user.is_active = False
    db.commit()

    response = client.get("/users/me", headers=headers)

    assert response.status_code == 401
