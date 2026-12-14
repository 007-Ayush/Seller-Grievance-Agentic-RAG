import os

# Must run before any `app` import: Settings() is built at import time and requires this.
os.environ.setdefault("SECRET_KEY", "test-secret-key-for-pytest-only-0123456789")

import itertools
from collections.abc import Callable, Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from app import models  # noqa: F401  (registers every table on Base.metadata)
from app.core.config import settings
from app.database import Base, get_db
from app.main import app
from app.services import user_service
from tests.support import Account

# SAFETY GUARD: these fixtures drop and truncate tables. Refuse to run against
# anything that is not clearly a throwaway test database.
_test_db_name = make_url(settings.test_database_url).database or ""
if not _test_db_name.endswith("_test"):
    raise RuntimeError(
        f"Refusing to run tests: TEST_DATABASE_URL database {_test_db_name!r} "
        "does not end with '_test'."
    )

test_engine = create_engine(settings.test_database_url, pool_pre_ping=True)
TestSession = sessionmaker(
    autocommit=False, autoflush=False, bind=test_engine, expire_on_commit=False
)


@pytest.fixture(scope="session", autouse=True)
def _schema() -> Generator[None, None, None]:
    Base.metadata.create_all(test_engine)
    yield
    Base.metadata.drop_all(test_engine)
    test_engine.dispose()


@pytest.fixture(autouse=True)
def _clean_tables(_schema: None) -> None:
    tables = ", ".join(f'"{table.name}"' for table in reversed(Base.metadata.sorted_tables))
    with test_engine.begin() as conn:
        conn.execute(text(f"TRUNCATE TABLE {tables} RESTART IDENTITY CASCADE"))


@pytest.fixture
def db() -> Generator[Session, None, None]:
    with TestSession() as session:
        yield session


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    def override_get_db() -> Generator[Session, None, None]:
        with TestSession() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def make_user(db: Session) -> Callable[..., Account]:
    counter = itertools.count(1)

    def _make_user(email: str | None = None, password: str = "correct-horse-battery") -> Account:
        email = email or f"user{next(counter)}@example.com"
        user = user_service.create_user(db, email, password)
        return Account(user=user, password=password)

    return _make_user


@pytest.fixture
def auth_headers(client: TestClient) -> Callable[[Account], dict[str, str]]:
    def _auth_headers(account: Account) -> dict[str, str]:
        response = client.post(
            "/auth/login", data={"username": account.email, "password": account.password}
        )
        assert response.status_code == 200, response.text
        return {"Authorization": f"Bearer {response.json()['access_token']}"}

    return _auth_headers


@pytest.fixture
def user(make_user: Callable[..., Account]) -> Account:
    return make_user("alice@example.com")


@pytest.fixture
def other_user(make_user: Callable[..., Account]) -> Account:
    return make_user("bob@example.com")


@pytest.fixture
def headers(auth_headers: Callable[[Account], dict[str, str]], user: Account) -> dict[str, str]:
    return auth_headers(user)


@pytest.fixture
def other_headers(
    auth_headers: Callable[[Account], dict[str, str]], other_user: Account
) -> dict[str, str]:
    return auth_headers(other_user)
