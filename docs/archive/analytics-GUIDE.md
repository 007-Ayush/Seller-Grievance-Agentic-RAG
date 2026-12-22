> Archived: describes the earlier analytics-platform plan / Phase 1 backend. Kept for reference.

# Implementation Guide

This is the companion to `plan.md`. The plan says what you build and when. This guide says how: exact commands, code, and the reasoning behind each step.

It currently contains Week 1 only. Later weeks will be appended below as you reach them.

## How to use this guide

- Do the days in order. Each day builds on the previous one.
- Follow this loop every day: **Predict** -> **Build** -> **Break it on purpose** -> **Explain in the learning log** -> **Test**.
- Type the code yourself rather than pasting it, if you can. Typing slows you down enough to notice things.
- Read the "Why" note after each code block. The code is the easy part; the concept is what you are here for.
- Do not move on until the day's Checkpoint passes.
- Commit at the end of each day with a one-line message. Those are your own git commands to run.

---

## Week 1 overview

**Goal:** a FastAPI app connected to a local PostgreSQL database. It has a `datasets` table managed by Alembic, four endpoints, and passing pytest tests.

**Final endpoints (no auth yet):**

- `GET /health`
- `POST /datasets`
- `GET /datasets`
- `GET /datasets/{dataset_id}`

**Prerequisites:**

- macOS
- Homebrew
- `uv` installed
- A GitHub account

**Days:**

| Day | Focus |
|---|---|
| 1 | Skeleton, uv, FastAPI, `/health`, first pytest |
| 2 | Homebrew Postgres, `.env` config, DB connection |
| 3 | SQLAlchemy `Dataset` model, sessions |
| 4 | Alembic and the first migration |
| 5 | Pydantic schemas, `POST` and `GET /datasets` |
| 6 | Tests with a test DB |
| 7 | README architecture and learning log |

**Target project structure at end of Week 1:**

```
intelligent-analytics-platform/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   ├── database.py
│   ├── models.py
│   ├── schemas.py
│   └── routers/
│       ├── __init__.py
│       └── datasets.py
├── migrations/            (created by Alembic)
│   ├── env.py
│   └── versions/
├── scripts/
│   └── check_db.py
├── tests/
│   ├── conftest.py
│   ├── test_health.py
│   └── test_datasets.py
├── docs/
│   └── learning-log.md
├── alembic.ini
├── pyproject.toml
├── uv.lock
├── .env              (not committed)
├── .env.example
├── .gitignore
├── plan.md
├── GUIDE.md
└── README.md
```

---

## Day 1: Skeleton, uv, FastAPI, /health, first pytest

### Goal

A running FastAPI app with one endpoint, `GET /health`, and one passing test.

### Concepts

- Project and dependency management with `uv`
- ASGI app, ASGI server, and how they are wired together
- Auto-generated API docs
- Testing an API without starting a server

### Steps

**1. Create the GitHub repo (short version).**

In your browser, create a new **empty** repository on GitHub. Do not add a README, because one already exists locally. Then, from the project root, run these yourself (skip `git init` if the folder is already a git repo):

```bash
git init
git branch -M main
git remote add origin <your-repo-url>
```

At the end of each day, commit with a one-line message. The first time, push with `git push -u origin main`.

**2. Set up the project with uv.**

Work from the project root, `~/Dev/intelligent-analytics-platform`.

```bash
uv --version
uv init --bare --python 3.12
uv add fastapi "uvicorn[standard]"
uv add --dev pytest httpx
```

Why:
- `--bare` creates only `pyproject.toml`, so your existing `README.md` is untouched.
- `uv add` records each dependency in `pyproject.toml`, pins exact versions in `uv.lock`, and creates `.venv`.
- Always run things through `uv run ...` so they use the project environment.
- `httpx` is the HTTP client that FastAPI's `TestClient` is built on, so tests need it.

**3. Create `.gitignore` and the folders.**

**File: `.gitignore`**

```text
.venv/
__pycache__/
.pytest_cache/
.env
*.pyc
.DS_Store
```

Create an empty `app/__init__.py` and an empty `tests/` folder:

```bash
mkdir -p app tests docs
touch app/__init__.py
```

Why: `.env` will hold database credentials later, so it must never be committed. `app/__init__.py` makes `app` an importable Python package.

**4. Write the app.**

**File: `app/main.py`**

```python
from fastapi import FastAPI

app = FastAPI(title="Intelligent Analytics Platform")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
```

Why: a route is a plain Python function with a decorator that says which HTTP method and path it answers. FastAPI reads the function signature and return type to build validation and documentation for you.

**5. Run it.**

```bash
uv run uvicorn app.main:app --reload
```

Open these in your browser:

- `http://127.0.0.1:8000/health`
- `http://127.0.0.1:8000/docs`
- `http://127.0.0.1:8000/openapi.json`

**6. Configure pytest and write the first test.**

Append this to `pyproject.toml`:

**File: `pyproject.toml` (append)**

```toml
[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
```

Why: `pythonpath = ["."]` puts the project root on the import path so `from app.main import app` works inside tests. `testpaths` tells pytest where to look.

**File: `tests/test_health.py`**

```python
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
```

Run it:

```bash
uv run pytest
```

Why: `TestClient` calls your app in-process, so there is no server to start and tests run fast. The test asserts on the observable behavior (status code and body), not on internals.

**7. Create the learning log.**

**File: `docs/learning-log.md`**

```markdown
# Learning Log

## Template (copy this block for each day)

### Day N - YYYY-MM-DD

**What I built:**

**Prediction vs result:**

**What broke and why:**

**Concept in my own words:**

**Open questions:**
```

Add a Day 1 entry now, using the questions below.

### Predict

Before you open `/docs`, write down what you expect to see there and who creates it. Then check.

### Break it on purpose

1. Change the return value to `{"status": "bad"}`. Run `uv run pytest` and read the failure output. Revert.
2. Rename the route path to `/healthz`. Visit `/health` and note the 404. Revert.
3. Stop uvicorn and restart it **without** `--reload`: `uv run uvicorn app.main:app`. Edit the code and observe that nothing changes until you restart.

### Learning log questions

1. What does `app.main:app` mean?
2. What is the difference between uvicorn and FastAPI?
3. Who generates `/docs`, and from what?
4. Why is `uv.lock` committed?
5. What does `--reload` do, and why not use it in production?

(Hints: uvicorn is an ASGI server and FastAPI is a framework. `/docs` is generated by FastAPI from an OpenAPI schema built from your route signatures.)

### Checkpoint

- [ ] `/health` returns `{"status": "ok"}` in the browser
- [ ] `/docs` loads and lists `GET /health`
- [ ] `uv run pytest` is green
- [ ] `uv.lock` and `pyproject.toml` exist
- [ ] Day 1 learning-log entry written
- [ ] Day 1 committed

---

## Day 2: Homebrew Postgres, .env config, DB connection

### Goal

A local PostgreSQL server with two databases, typed configuration from `.env`, and a script that proves Python can connect.

### Concepts

- Running Postgres locally with Homebrew
- Connection URLs
- Twelve-factor style configuration
- SQLAlchemy engine, session, and declarative base

### Steps

**1. Install and start Postgres.**

```bash
brew install postgresql@16
brew services start postgresql@16
brew services list
```

`brew services list` should show `postgresql@16` as `started`.

If `psql` is not found, add it to your PATH. On Apple Silicon:

```bash
echo 'export PATH="/opt/homebrew/opt/postgresql@16/bin:$PATH"' >> ~/.zshrc && source ~/.zshrc
```

Intel Macs use `/usr/local/opt/postgresql@16/bin` instead.

**2. Create the databases.**

```bash
createdb analytics
createdb analytics_test
psql -l
psql analytics
```

Inside `psql`, try:

```sql
select version();
\dt
\q
```

`\dt` shows no tables yet, which is correct.

Why: Homebrew's default superuser is your macOS username with no password on localhost. That is fine for local development and never acceptable for production. `analytics` is your dev database; `analytics_test` is reserved for tests (Day 6).

**3. Install the Python dependencies.**

```bash
uv add "psycopg[binary]" sqlalchemy pydantic-settings
```

Why:
- `psycopg` is the driver: it speaks the Postgres wire protocol. The `[binary]` extra bundles libpq so you do not need system libraries.
- `SQLAlchemy` is the toolkit and ORM that turns Python classes and queries into SQL.
- `pydantic-settings` loads typed configuration from environment variables and `.env`.

**4. Create `.env` and `.env.example`.**

**File: `.env` (NOT committed)**

```text
DATABASE_URL=postgresql+psycopg://localhost/analytics
TEST_DATABASE_URL=postgresql+psycopg://localhost/analytics_test
```

**File: `.env.example` (committed, same two lines)**

```text
DATABASE_URL=postgresql+psycopg://localhost/analytics
TEST_DATABASE_URL=postgresql+psycopg://localhost/analytics_test
```

Why: the URL format is `dialect+driver://user:password@host:port/dbname`. Here the user, password, and port are omitted, so defaults apply (your macOS user, no password, port 5432). `.env.example` documents which variables exist without leaking real secrets; later, real passwords go only in `.env`.

**5. Typed settings.**

**File: `app/config.py`**

```python
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str
    test_database_url: str = "postgresql+psycopg://localhost/analytics_test"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
```

Why: configuration lives in the environment, not in code (twelve-factor). Real environment variables override `.env`, so production can set them without a file. `database_url` has no default, so the app fails fast with a clear error if it is missing, instead of failing mysteriously later.

**6. Engine, session factory, and base class.**

**File: `app/database.py`**

```python
from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings

engine = create_engine(settings.database_url, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
```

Why:
- The **engine** owns a connection pool. You create one per process.
- A **session** is a unit of work: it tracks the objects you load or add and flushes them to the database on commit.
- **Base** is the registry that collects every model so Alembic and `create_all` can see them.
- `pool_pre_ping` tests a pooled connection before using it, which avoids errors from stale connections.
- `get_db` is a generator because FastAPI dependencies can run cleanup after the `yield`. Every request gets a session and always closes it. You will use it from Day 5.

**7. Verify the connection.**

```bash
mkdir -p scripts
```

**File: `scripts/check_db.py`**

```python
from sqlalchemy import text

from app.database import engine

with engine.connect() as conn:
    print(conn.execute(text("select version()")).scalar())
```

```bash
uv run python -m scripts.check_db
```

Why: `-m scripts.check_db` runs the script as a module from the project root, so `import app...` resolves. Running `python scripts/check_db.py` directly would not put the project root on the path.

### Predict

Write down what `check_db` will print before you run it.

### Break it on purpose

1. Stop Postgres with `brew services stop postgresql@16`, run the script again, and read the error. Then restart it with `brew services start postgresql@16`.
2. Change the database name in `.env` to `analytic` (typo) and run the script. Revert.
3. Temporarily rename `.env` to `.env.bak` and run the script. Read Pydantic's validation error. Rename it back.

### Learning log questions

1. What is the difference between an engine and a session?
2. Why does `Settings` have no default for `database_url`?
3. Why is `get_db` a generator rather than a normal function?
4. Why two databases, `analytics` and `analytics_test`?

### Checkpoint

- [ ] `brew services list` shows `postgresql@16` started
- [ ] `psql -l` lists `analytics` and `analytics_test`
- [ ] `uv run python -m scripts.check_db` prints the Postgres version
- [ ] `.env` is not tracked by git; `.env.example` is
- [ ] Day 2 learning-log entry written
- [ ] Day 2 committed

---

## Day 3: SQLAlchemy Dataset model, sessions

### Goal

Define the `Dataset` model and understand exactly what SQL it represents, without creating any table yet. Tables come from Alembic on Day 4.

### Concepts

- Declarative models with typed `Mapped[...]` columns
- Python-side `default` versus database-side `server_default`
- Session lifecycle: add, commit, refresh

### Steps

**1. Write the model.**

**File: `app/models.py`**

```python
from datetime import datetime

from sqlalchemy import DateTime, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class Dataset(Base):
    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(255))
    description: Mapped[str | None] = mapped_column(Text, default=None)
    status: Mapped[str] = mapped_column(
        String(50), default="created", server_default="created"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
```

Why:
- `Mapped[str]` means NOT NULL; `Mapped[str | None]` means nullable. Your type hints and your schema stay in sync.
- `default` is applied by Python when the object is inserted; `server_default` is part of the table definition, so the database fills it in even for rows inserted outside SQLAlchemy.
- `DateTime(timezone=True)` becomes `timestamptz`. Store timestamps with time zones.
- `status` exists now because later weeks add states such as uploaded, processing, ready, and failed.

**2. Explore in a throwaway REPL (no database writes).**

```bash
uv run python
```

```python
from app.models import Dataset

d = Dataset(name="x")
d.name
d.description
d.status
d.id
Dataset.__table__
print(Dataset.__table__.c.keys())
```

Note that `d.status` and `d.id` are `None`: defaults are only applied when the row is inserted.

Now print the SQL that SQLAlchemy would emit to create the table:

```python
from sqlalchemy.schema import CreateTable
from app.models import Dataset
from app.database import engine

print(CreateTable(Dataset.__table__).compile(engine))
```

Why: compare this output with the `CREATE TABLE` you would write by hand. Seeing the generated SQL removes the "magic" from the ORM. Nothing was sent to the database; `compile` only renders text.

**3. Session lifecycle (read only, we use this on Day 5).**

```python
# Sketch only - we use this on Day 5.
dataset = Dataset(name="Q1 sales")  # 1. a plain Python object, not in the DB
db.add(dataset)                     # 2. the session now tracks it
db.commit()                         # 3. INSERT is sent and the transaction is committed
db.refresh(dataset)                 # 4. reload from the DB to get id, created_at, status
```

Why: `add` stages, `commit` persists, `refresh` pulls back values that the database generated. Without `refresh`, `dataset.id` and `dataset.created_at` would not be loaded after the insert (we disabled `expire_on_commit`, so attributes are not auto-reloaded).

### Predict

What SQL type will `name` get in the `CREATE TABLE` output? Write it down before printing.

### Break it on purpose

1. Remove the length: change `String(255)` to `String` for `name`, restart the REPL, re-print `CREATE TABLE`, and compare. Revert.
2. Change `name` to `Mapped[str | None]` and re-print. Notice `NOT NULL` disappears. Revert.

### Learning log questions

1. What is the difference between `default` and `server_default`?
2. How does `Mapped[str | None]` change the table definition?
3. Why is `d.id` `None` right after `Dataset(name="x")`?
4. What would you say a model is, in one sentence?

### Checkpoint

- [ ] `from app.models import Dataset` works in a REPL
- [ ] You can print the `CREATE TABLE` statement
- [ ] You can explain the difference between `default` and `server_default`
- [ ] Your `models.py` is reverted to the version above
- [ ] Day 3 learning-log entry written
- [ ] Day 3 committed

---

## Day 4: Alembic

### Goal

Create the `datasets` table using a versioned, reversible migration.

### Concepts

- Migrations versus `create_all`
- Autogenerate, and why you must read what it produces
- Upgrade and downgrade

### Steps

**1. Install and initialize Alembic.**

```bash
uv add alembic
uv run alembic init migrations
```

This generates:

- `alembic.ini`: Alembic's config file.
- `migrations/env.py`: the script Alembic runs to connect and compare schemas.
- `migrations/versions/`: where migration files live.

**2. Wire Alembic to your app.**

Open `migrations/env.py`. Near the top, after the existing imports, add the three import lines. Then, **after** the generated line `config = context.config`, add the `set_main_option` line. Finally, replace the generated `target_metadata = None` with `target_metadata = Base.metadata`.

**File: `migrations/env.py` (the lines to add or change)**

```python
from app.config import settings
from app.database import Base
from app import models  # noqa: F401  (registers tables on Base.metadata)

config.set_main_option("sqlalchemy.url", settings.database_url)
target_metadata = Base.metadata
```

Why:
- `config` is defined in the generated file, so `set_main_option` must come after `config = context.config`.
- With this line, the placeholder `sqlalchemy.url` in `alembic.ini` is ignored and your `.env` stays the single source of truth.
- The `models` import is required. Importing it registers `Dataset` on `Base.metadata`; without it, autogenerate sees no tables and produces an empty migration.

**3. Generate the migration, then read it.**

```bash
uv run alembic revision --autogenerate -m "create datasets table"
```

Open the new file in `migrations/versions/`. Find `upgrade()` (creates the table) and `downgrade()` (drops it). Never trust autogenerate blindly: it compares models to the database and guesses, so always review the result.

**4. Apply it and inspect the database.**

```bash
uv run alembic upgrade head
psql analytics
```

```sql
\dt
\d datasets
select * from alembic_version;
\q
```

**5. Go back and forth.**

```bash
uv run alembic downgrade -1
uv run alembic upgrade head
uv run alembic current
uv run alembic history
```

Why: this is the point of migrations. They are versioned (each has an ID), reversible (`downgrade`), and repeatable (anyone can rebuild the schema from scratch). `Base.metadata.create_all` only creates tables that are missing and never alters existing ones, so it cannot evolve a real database safely.

Commit the migration files to git. They are part of your source code.

### Predict

After `upgrade head`, which tables will exist? Write down your answer before running `\dt`. (Answer: `datasets` and `alembic_version`.)

### Break it on purpose

A deliberate exercise to see a second migration:

1. Add a nullable column to the model:

   **File: `app/models.py` (add inside `Dataset`)**

   ```python
   row_count: Mapped[int | None] = mapped_column(default=None)
   ```

2. Run `uv run alembic revision --autogenerate -m "add row_count"`, read the file, then `uv run alembic upgrade head` and inspect with `\d datasets`.
3. Run `uv run alembic downgrade -1` and inspect again. The column is gone.
4. Decide: either keep the column (fine; run `upgrade head` again and commit it), or revert fully by deleting the new migration file and the `row_count` line from the model.

### Learning log questions

1. What is the difference between a model, a migration, and a table?
2. Why is `from app import models` needed in `env.py`?
3. Why is `create_all` not enough for a real database?
4. What did `alembic_version` contain, and what is it for?

### Checkpoint

- [ ] `uv run alembic upgrade head` succeeds
- [ ] `\d datasets` in `psql` shows all five columns
- [ ] `alembic_version` has one row
- [ ] You have downgraded and upgraded at least once
- [ ] Migration files are committed
- [ ] Day 4 learning-log entry written

---

## Day 5: Pydantic schemas, POST/GET /datasets

### Goal

Expose the datasets table through three endpoints with validated input and output.

### Concepts

- Request versus response schemas
- Dependency injection with `Depends`
- HTTP status codes: 201, 404, 422
- SQLAlchemy 2.0 style queries

### Steps

**1. Define the schemas.**

**File: `app/schemas.py`**

```python
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DatasetCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    description: str | None = None


class DatasetRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    description: str | None
    status: str
    created_at: datetime
```

Why:
- `DatasetCreate` is what clients may send. It has no `id`, `status`, or `created_at`, because the server owns those.
- `DatasetRead` is what you promise to return.
- `from_attributes=True` lets Pydantic read fields off an ORM object instead of requiring a dict.
- Do not expose the ORM model directly: schemas are your public contract, and the database layout can change without breaking clients.

**2. Write the router.**

```bash
mkdir -p app/routers
touch app/routers/__init__.py
```

**File: `app/routers/datasets.py`**

```python
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Dataset
from app.schemas import DatasetCreate, DatasetRead

router = APIRouter(prefix="/datasets", tags=["datasets"])

DbSession = Annotated[Session, Depends(get_db)]


@router.post("", response_model=DatasetRead, status_code=status.HTTP_201_CREATED)
def create_dataset(payload: DatasetCreate, db: DbSession) -> Dataset:
    dataset = Dataset(**payload.model_dump())
    db.add(dataset)
    db.commit()
    db.refresh(dataset)
    return dataset


@router.get("", response_model=list[DatasetRead])
def list_datasets(db: DbSession) -> list[Dataset]:
    return list(db.scalars(select(Dataset).order_by(Dataset.id)).all())


@router.get("/{dataset_id}", response_model=DatasetRead)
def get_dataset(dataset_id: int, db: DbSession) -> Dataset:
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found")
    return dataset
```

Why:
- `Depends(get_db)` is dependency injection: the route declares what it needs and FastAPI supplies it per request, then runs the cleanup after the `yield`. This is also what makes testing easy on Day 6.
- A successful create returns `201 Created`, not `200`. A missing resource returns `404`.
- `db.refresh` reloads the row so `id` and `created_at` (generated by the database) are populated before returning.
- `select(...)` with `db.scalars(...)` is the SQLAlchemy 2.0 style. Prefer it over the legacy `db.query(...)`.
- `GET /datasets/{dataset_id}` is built here already. Day 6 tests it and its error case.

**3. Register the router.**

**File: `app/main.py` (full file, replaces the Day 1 version)**

```python
from fastapi import FastAPI

from app.routers import datasets

app = FastAPI(title="Intelligent Analytics Platform")
app.include_router(datasets.router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
```

Why: `include_router` mounts the router's routes onto the app, keeping `main.py` small as endpoints grow.

**4. Run it and try it.**

```bash
uv run uvicorn app.main:app --reload
```

First try the endpoints in `http://127.0.0.1:8000/docs` (use "Try it out"). Then try curl in a second terminal:

```bash
curl -s -X POST localhost:8000/datasets -H "Content-Type: application/json" -d '{"name": "Q1 sales", "description": "First quarter"}'
curl -s localhost:8000/datasets
curl -s localhost:8000/datasets/1
curl -s -i localhost:8000/datasets/999
```

Verify the row exists in the database:

```bash
psql analytics -c "select * from datasets;"
```

### Predict

Write down the HTTP status code you expect from each of the four curl calls before running them.

### Break it on purpose

1. `POST` with an empty body, then with `{"name": ""}`. Expect `422`; read the error JSON carefully, because it tells you exactly which field failed and why.
2. `GET /datasets/abc`. Expect `422` (`abc` is not an integer). Then `GET /datasets/999` and expect `404`. Note the difference between the two.
3. Stop Postgres (`brew services stop postgresql@16`), call `GET /datasets`, and see the `500`. Restart Postgres afterwards.

### Learning log questions

1. Why have separate `DatasetCreate` and `DatasetRead` schemas?
2. What does `Depends(get_db)` do, and when does the session get closed?
3. Why `201` and not `200` for create?
4. Why is `db.refresh` needed after `commit`?
5. Why is `422` returned for `/datasets/abc` but `404` for `/datasets/999`?

### Checkpoint

- [ ] `POST /datasets` returns `201` with `id`, `status: "created"`, and `created_at`
- [ ] `GET /datasets` lists what you created
- [ ] `GET /datasets/1` returns the dataset; `GET /datasets/999` returns `404`
- [ ] Bad input returns `422`
- [ ] The row is visible in `psql`
- [ ] Day 5 learning-log entry written
- [ ] Day 5 committed

---

## Day 6: Tests with a test DB

### Goal

Automated tests for every endpoint that run against `analytics_test` and never touch your dev data.

### Concepts

- Test isolation
- pytest fixtures, including `yield` fixtures
- FastAPI `dependency_overrides`

### Steps

**1. Understand the isolation plan.**

- Tests use `analytics_test`, never `analytics`.
- A fixture creates the tables before each test and drops them afterwards, so every test starts from an empty database.
- `app.dependency_overrides` swaps the real `get_db` for one that uses the test database.

**2. Write the fixtures.**

**File: `tests/conftest.py`**

```python
from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app import models  # noqa: F401  (registers tables on Base.metadata)
from app.config import settings
from app.database import Base, get_db
from app.main import app

test_engine = create_engine(settings.test_database_url)
TestingSessionLocal = sessionmaker(
    bind=test_engine, autoflush=False, expire_on_commit=False
)


@pytest.fixture
def db_tables() -> Generator[None, None, None]:
    Base.metadata.create_all(test_engine)
    yield
    Base.metadata.drop_all(test_engine)


@pytest.fixture
def client(db_tables: None) -> Generator[TestClient, None, None]:
    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
```

Why:
- A fixture is a reusable piece of setup that tests receive by naming it as a parameter.
- In a `yield` fixture, the code before `yield` is setup and the code after is teardown, and teardown runs even if the test fails.
- `dependency_overrides` is where dependency injection pays off: the route code is unchanged, but it now talks to the test database.
- `create_all` is fine here because test tables are disposable. Real databases use migrations because they hold data you cannot throw away.
- `client` depends on `db_tables`, so tables always exist before a request is made.

**3. Write the endpoint tests.**

**File: `tests/test_datasets.py`**

```python
from fastapi.testclient import TestClient


def create_dataset(client: TestClient, name: str = "Q1 sales") -> dict:
    response = client.post("/datasets", json={"name": name, "description": "test"})
    assert response.status_code == 201
    return response.json()


def test_create_dataset(client: TestClient):
    response = client.post(
        "/datasets", json={"name": "Q1 sales", "description": "First quarter"}
    )
    assert response.status_code == 201
    body = response.json()
    assert body["id"] > 0
    assert body["name"] == "Q1 sales"
    assert body["status"] == "created"
    assert "created_at" in body


def test_create_dataset_requires_name(client: TestClient):
    response = client.post("/datasets", json={})
    assert response.status_code == 422


def test_create_dataset_rejects_empty_name(client: TestClient):
    response = client.post("/datasets", json={"name": ""})
    assert response.status_code == 422


def test_list_datasets(client: TestClient):
    create_dataset(client, "first")
    create_dataset(client, "second")
    response = client.get("/datasets")
    assert response.status_code == 200
    names = [d["name"] for d in response.json()]
    assert names == ["first", "second"]


def test_get_dataset(client: TestClient):
    created = create_dataset(client)
    response = client.get(f"/datasets/{created['id']}")
    assert response.status_code == 200
    assert response.json()["id"] == created["id"]


def test_get_dataset_not_found(client: TestClient):
    response = client.get("/datasets/999999")
    assert response.status_code == 404
```

Why: the helper `create_dataset` avoids repeating the same POST in every test (DRY). Each test makes its own data and asserts on one behavior, so failures point at one cause. `tests/test_health.py` from Day 1 can stay exactly as it is.

**4. Run the suite and confirm your dev data is untouched.**

```bash
uv run pytest -v
psql analytics -c "select count(*) from datasets;"
```

The count should match what you had after Day 5, because the tests only touched `analytics_test`.

### Predict

How many tests will pass in total? Count the tests in both files, write the number down, then run.

### Break it on purpose

1. Set `TEST_DATABASE_URL` in `.env` to a database that does not exist (for example `.../analytics_nope`) and run `uv run pytest`. Read the error, then fix it.
2. Think through, without running it: what would happen if you commented out the `app.dependency_overrides[get_db] = ...` line? Which database would the requests hit, and what would `drop_all` do to the tables in the database that the fixture is pointed at? This is why isolation matters. Do not actually run this if you are unsure.
3. Change one assertion (for example, expect status `200` instead of `201`) and read how pytest shows the failure. Revert.

### Learning log questions

1. What does a `yield` fixture do before and after the `yield`?
2. What does `dependency_overrides` do, and why is it possible?
3. Why is `create_all` acceptable in tests but not for the real database?
4. Why must tests never use the dev database?

### Checkpoint

- [ ] `uv run pytest -v` shows all tests passing (7, including the health test)
- [ ] Running the suite twice gives the same result
- [ ] Your dev `datasets` rows are unchanged after a test run
- [ ] Day 6 learning-log entry written
- [ ] Day 6 committed

---

## Day 7: README architecture and learning log

### Goal

Document what you built so a stranger (or future you) can run it, and write down what you learned.

### Steps

**1. Update `README.md`.**

- Change the status line to **Week 1 complete**.
- Fill in the "Getting started" section with the exact commands. A ready-to-paste snippet:

````markdown
## Getting started

```bash
# 1. Install dependencies
uv sync

# 2. Install and start PostgreSQL (macOS)
brew install postgresql@16
brew services start postgresql@16

# 3. Create the databases
createdb analytics
createdb analytics_test

# 4. Configure environment
cp .env.example .env

# 5. Apply database migrations
uv run alembic upgrade head

# 6. Run the app (docs at http://127.0.0.1:8000/docs)
uv run uvicorn app.main:app --reload

# 7. Run the tests
uv run pytest
```
````

- Add an architecture section: a short paragraph plus the diagram below.

````markdown
## Architecture (Week 1)

A client calls a FastAPI router. The router declares a `get_db` dependency, which provides a SQLAlchemy session for the duration of the request. The session reads and writes PostgreSQL. Alembic manages the database schema separately, through versioned migrations.

```mermaid
flowchart LR
    Client --> Router[FastAPI router]
    Router --> Dep[get_db dependency]
    Dep --> Session[SQLAlchemy session]
    Session --> DB[(PostgreSQL)]
    Alembic[Alembic migrations] -->|manages schema| DB
```
````

- The README stack table still mentions DuckDB, statsmodels, and MLflow-style tooling. Align it with `plan.md`, which says Pandas, scikit-learn, and MLflow.

**2. Update `plan.md`.**

Tick Week 1 in the progress tracker and tick the Week 1 task checkboxes.

**3. Write the final learning-log entry.**

Add a **Week 1 summary** to `docs/learning-log.md` that answers:

1. Trace what happens from `curl POST /datasets` to the row in Postgres.
2. What is the difference between a model, a schema, and a migration?
3. Why does dependency injection help testing?
4. What would I do differently?

**4. Final commit and push.**

Run these yourself:

```bash
git add -A
git commit -m "Week 1 complete"
git push
```

**5. Stretch goals (optional).**

Optional: make `/health` verify database connectivity and return `503` if it fails. We revisit health checks properly in Week 10, so skip this if you are short on time. Sketch:

**File: `app/main.py` (optional sketch)**

```python
from fastapi import FastAPI, HTTPException, status
from sqlalchemy import text

from app.database import engine
from app.routers import datasets

app = FastAPI(title="Intelligent Analytics Platform")
app.include_router(datasets.router)


@app.get("/health")
def health() -> dict[str, str]:
    try:
        with engine.connect() as conn:
            conn.execute(text("select 1"))
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable",
        )
    return {"status": "ok"}
```

Why: a health check that only returns "ok" says the process is alive, not that it can do useful work. Note the trade-off: `test_health.py` would now need the database to be up.

Also optional and left for Week 2: add `DELETE /datasets/{id}` as an exercise.

### Predict

Before writing the summary, trace the `POST /datasets` flow from memory on paper. Then compare with the Request flow diagram at the end of this guide.

### Break it on purpose

1. Follow your own "Getting started" instructions in a fresh clone (or a fresh folder with a new database name) and note every place it fails. Fix the README where it is wrong.

### Learning log questions

Answer the four Week 1 summary questions above.

### Checkpoint

- [ ] README status says Week 1 complete and the Getting started commands work
- [ ] README has the architecture paragraph and diagram, and the stack table matches `plan.md`
- [ ] `plan.md` Week 1 is ticked
- [ ] Learning log has the Week 1 summary
- [ ] Everything is committed and pushed

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'app'` | Running from the wrong folder, or the project root is not on the import path | Run from the project root; make sure `pythonpath = ["."]` is in `[tool.pytest.ini_options]`; use `uv run ...`; run scripts as modules (`python -m scripts.check_db`) |
| `connection refused` / `could not connect to server` | Postgres is not running | `brew services list`; start it with `brew services start postgresql@16` |
| `database "analytics" does not exist` | Database was never created, or the name in `.env` is wrong | `createdb analytics` (and `createdb analytics_test`); check `psql -l` |
| `role ... does not exist` / authentication failed | Homebrew's superuser is your macOS username, and `DATABASE_URL` names a different user | Run `whoami`; make sure `DATABASE_URL` omits the user or uses your macOS username |
| Alembic autogenerate produces an empty migration | Models are not imported in `migrations/env.py`, or `target_metadata` is still `None` | Add `from app import models  # noqa: F401` and set `target_metadata = Base.metadata` |
| `ValidationError: Field required` for `DATABASE_URL` | `.env` is missing or you are running from the wrong directory | Create `.env` from `.env.example`; run commands from the project root |
| Tests leave data behind or are flaky | Tests are hitting the wrong database, or the fixture was bypassed | The `db_tables` fixture drops tables after each test; make sure `TEST_DATABASE_URL` points to `analytics_test`, not `analytics`, and that tests use the `client` fixture |
| `psycopg` import error / libpq not found | Installed plain `psycopg` without the bundled library | `uv add "psycopg[binary]"` |

---

## Week 1 done checklist

- [ ] All Day 1 to Day 7 checkpoints are ticked
- [ ] The repo is pushed to GitHub
- [ ] The learning log has entries for all 7 days
- [ ] You can explain the request flow aloud: client -> uvicorn -> FastAPI route -> dependency `get_db` -> SQLAlchemy -> Postgres -> Pydantic response

### Request flow

```mermaid
sequenceDiagram
    participant C as Client (curl)
    participant U as uvicorn
    participant F as FastAPI route
    participant D as get_db dependency
    participant S as SQLAlchemy session
    participant P as PostgreSQL

    C->>U: POST /datasets (JSON)
    U->>F: ASGI request
    F->>F: Validate body with DatasetCreate
    F->>D: Resolve Depends(get_db)
    D-->>F: Session
    F->>S: add, commit, refresh
    S->>P: INSERT ... RETURNING
    P-->>S: Row (id, created_at)
    S-->>F: Dataset ORM object
    F->>F: Serialize with DatasetRead
    F-->>U: 201 + JSON
    U-->>C: HTTP response
    D->>S: Close session (after the response)
```

---

## Notes for later weeks

- `models.py` and `schemas.py` will be split into packages (`app/models/`, `app/schemas/`) as the project grows.
- Pagination arrives in Week 3. `GET /datasets` currently returns all rows.
- Auth and dataset ownership arrive in Week 2.
