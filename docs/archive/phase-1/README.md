> Archived: describes the earlier analytics-platform plan / Phase 1 backend. Kept for reference.

# Phase 1 Deep Dive: Backend Foundations

A guided tour of everything built in Phase 1 (Batch 1) of the Intelligent Analytics Platform, written so you can explain it in an interview.

## 1. What Phase 1 delivers

- Phase 1 delivers a working REST backend: users register and log in, then create, list, read and delete their own datasets.
- Everything is stored in PostgreSQL through SQLAlchemy 2 (sync), with the schema managed by Alembic migrations.
- Week 1 (setup and DB): FastAPI app, `/health`, `.env` configuration, SQLAlchemy engine/session, `get_db`, first migration.
- Week 2 (auth and CRUD): argon2 password hashing, JWT login, `/users/me`, ownership-scoped dataset CRUD.
- Week 3 (DB design, pagination, tests, CI): all four tables with indexes and foreign keys, `limit`/`offset` pagination, a Postgres-backed test suite, and a GitHub Actions workflow.

Note that the code went further than the plan's Week 1 wording: from the start every dataset route is authenticated, and all four models exist. This document describes the code as it actually is.

## 2. Table of contents

- [1. What Phase 1 delivers](#1-what-phase-1-delivers)
- [3. Big picture](#3-big-picture)
- [4. Tech stack](#4-tech-stack)
- [5. Repository map](#5-repository-map)
- [6. Request lifecycle walkthroughs](#6-request-lifecycle-walkthroughs)
- [7. Part-by-part deep dive](#7-part-by-part-deep-dive)
  - [7.1 Configuration](#71-configuration)
  - [7.2 Database layer](#72-database-layer)
  - [7.3 Data model](#73-data-model)
  - [7.4 Migrations (Alembic)](#74-migrations-alembic)
  - [7.5 Security](#75-security)
  - [7.6 Schemas (Pydantic v2)](#76-schemas-pydantic-v2)
  - [7.7 Services layer](#77-services-layer)
  - [7.8 API layer](#78-api-layer)
  - [7.9 Pagination](#79-pagination)
  - [7.10 Testing](#710-testing)
  - [7.11 Tooling and CI](#711-tooling-and-ci)
- [8. Design decisions and trade-offs](#8-design-decisions-and-trade-offs)
- [9. Known limitations and deferred items](#9-known-limitations-and-deferred-items)
- [10. How to run everything from scratch](#10-how-to-run-everything-from-scratch)
- [11. Glossary](#11-glossary)
- [12. Self-check](#12-self-check)

## 3. Big picture

```mermaid
flowchart LR
    Client["Client<br/>curl, browser, /docs"] -->|HTTP| App["FastAPI app<br/>app/main.py"]
    App --> Routers["Routers<br/>auth, users, datasets"]
    Routers -->|Depends| Deps["deps.py<br/>get_db, get_current_user,<br/>get_pagination"]
    Routers --> Services["Services<br/>user_service, dataset_service"]
    Services --> Session["SQLAlchemy Session<br/>SessionLocal"]
    Session --> PG[("PostgreSQL<br/>users, datasets,<br/>sales_records, processing_jobs")]
    Services --> Security["core/security.py<br/>argon2 + JWT"]
    Alembic["Alembic migrations"] -.->|creates schema| PG
```

A request enters FastAPI, which validates it using Pydantic schemas and runs dependencies (a DB session, the current user, pagination). The router function is deliberately thin: it translates HTTP into a call to a service function and maps the result (or a domain error) back to an HTTP response. Services hold the business rules and talk to the database through a SQLAlchemy `Session`. Alembic, a separate command-line tool, owns the schema.

### Intentionally NOT in Phase 1

| Feature | Why not yet | Added in |
|---|---|---|
| CSV upload and parsing | Needs file handling, validation, Pandas; the `sales_records` table is ready for it | Week 4 |
| Analytics endpoints (summary, revenue, top products) | Needs data in `sales_records` first | Week 5 |
| Redis and Celery background jobs | `processing_jobs` table exists, but nothing writes to it yet | Week 6 (Redis caching: Week 7) |
| Docker and Docker Compose | Postgres runs from Homebrew for now | Week 7 |
| ML (training, prediction, MLflow) | Needs processed data | Weeks 8-9 |
| Deployment, structured logging | Not needed to learn the foundations | Week 10 |

## 4. Tech stack

| Tool | Role in this project | Why chosen |
|---|---|---|
| FastAPI | Web framework: routing, dependency injection, OpenAPI docs at `/docs` | Type-hint driven, validation for free, interactive docs |
| Pydantic v2 | Request/response schemas and `Settings` (via `pydantic-settings`) | Fast, strict validation; one library for both schemas and config |
| SQLAlchemy 2 (sync) | ORM and SQL toolkit (`select()`, `Session`, `Mapped[...]` models) | Industry standard; 2.0-style typing; sync is simpler to learn and test |
| psycopg 3 (`psycopg[binary]`) | PostgreSQL driver; URL prefix `postgresql+psycopg://` | Modern, maintained successor to psycopg2; binary wheel avoids compiling |
| PostgreSQL | The database | Real relational features: FKs, Numeric, timestamptz, UUID, strong indexes |
| Alembic | Schema migrations | The standard companion to SQLAlchemy; versioned, reviewable schema changes |
| PyJWT | Create and verify access tokens | Small, focused; `python-jose` is less maintained |
| pwdlib (argon2) | Password hashing via `PasswordHash.recommended()` | Argon2id is the current recommended password hash; pwdlib wraps it with a tiny API |
| pytest + httpx | Test runner and `TestClient` transport | Simple fixtures; `TestClient` needs httpx |
| ruff | Linter and formatter (`E,F,I,B,UP`) | One fast tool replaces flake8, isort, black |
| uv | Dependency and virtualenv manager (`pyproject.toml`, `uv.lock`) | Fast, reproducible installs with a lockfile |
| GitHub Actions | CI: lint, migrate, check, test on every push/PR | Free for repos, lives next to the code |
| python-multipart | Parses form data for the login endpoint | Required by FastAPI for `OAuth2PasswordRequestForm` |
| email-validator | Backs Pydantic's `EmailStr` | Required dependency of `EmailStr` |

## 5. Repository map

```text
intelligent-analytics-platform/
├── README.md                    Project overview (still written as a plan)
├── GUIDE.md                     Long step-by-step learning guide
├── plan.md                      12-week roadmap (Phase 1 = Weeks 1-3)
├── pyproject.toml               Dependencies, pytest and ruff config
├── uv.lock                      Exact pinned dependency versions
├── alembic.ini                  Alembic settings (script location, logging; no DB URL)
├── .env.example                 Template for local settings (committed)
├── .env                         Your real local settings (gitignored)
├── .gitignore                   Ignores .venv, caches, .env
├── .github/workflows/ci.yml     CI: ruff, alembic upgrade/check, pytest
├── app/
│   ├── main.py                  Creates FastAPI app, mounts routers, /health
│   ├── database.py              Engine, SessionLocal, Base, get_db, commit_or_rollback
│   ├── core/
│   │   ├── config.py            Settings loaded from env / .env, validated
│   │   └── security.py          Password hashing and JWT create/decode
│   ├── models/
│   │   ├── __init__.py          Imports all models so Base.metadata knows them
│   │   ├── user.py              User table
│   │   ├── dataset.py           Dataset table and DatasetStatus
│   │   ├── sales_record.py      SalesRecord table (unused until Week 4)
│   │   └── processing_job.py    ProcessingJob table and JobStatus (unused until Week 6)
│   ├── schemas/
│   │   ├── auth.py              Token response
│   │   ├── common.py            Generic Page[T] envelope
│   │   ├── dataset.py           DatasetCreate, DatasetRead
│   │   └── user.py              UserCreate, UserRead
│   ├── services/
│   │   ├── user_service.py      Register, authenticate, lookups
│   │   └── dataset_service.py   Ownership-scoped dataset create/list/get/delete
│   └── api/
│       ├── deps.py              DbSession, CurrentUser, PaginationParams
│       ├── auth.py              POST /auth/register, POST /auth/login
│       ├── users.py             GET /users/me
│       └── datasets.py          POST/GET /datasets, GET/DELETE /datasets/{id}
├── migrations/
│   ├── env.py                   Wires Alembic to app settings and models
│   ├── script.py.mako           Template for newly generated migration files
│   └── versions/0001_initial.py Creates all four tables
├── scripts/check_db.py          Prints the Postgres version (connection smoke check)
├── tests/
│   ├── conftest.py              Test DB engine, fixtures, safety guard
│   ├── support.py               Account dataclass (user + plain password)
│   ├── test_health.py           /health
│   ├── test_security.py         Hashing and JWT unit tests
│   ├── test_auth.py             Register and login
│   ├── test_users.py            /users/me and token edge cases
│   └── test_datasets.py         Dataset CRUD, ownership, pagination, validation
└── docs/phase-1/README.md       This document
```

Generated, untracked folders you will also see locally: `.venv/`, `.pytest_cache/`, `.ruff_cache/`, `__pycache__/`, `.vscode/` (editor settings).

## 6. Request lifecycle walkthroughs

Each diagram traces the real functions. Remember that FastAPI first validates the input (path, query, body), resolves dependencies, and only then calls your route function.

### 6a. POST /auth/register

```mermaid
sequenceDiagram
    participant C as Client
    participant F as FastAPI
    participant R as auth.register
    participant S as user_service.create_user
    participant DB as PostgreSQL
    C->>F: POST /auth/register with JSON email and password
    F->>F: Validate body as UserCreate (EmailStr, password 8 to 128 chars)
    F->>F: get_db yields a Session (DbSession)
    F->>R: register(payload, db)
    R->>S: create_user(db, email, password)
    S->>S: normalize_email then hash_password (argon2id)
    S->>DB: INSERT into users via commit_or_rollback
    alt email already exists
        DB-->>S: unique violation, IntegrityError
        S->>S: commit_or_rollback already rolled back
        S-->>R: raise EmailAlreadyRegistered
        R-->>C: 409 Email already registered
    else inserted
        S->>DB: db.refresh(user)
        S-->>R: User
        R-->>C: 201 UserRead (no password hash)
    end
```

Invalid email or a short password never reach the service: Pydantic rejects them with 422.

### 6b. POST /auth/login

```mermaid
sequenceDiagram
    participant C as Client
    participant F as FastAPI
    participant R as auth.login
    participant S as user_service.authenticate
    participant DB as PostgreSQL
    C->>F: POST /auth/login form fields username and password
    F->>F: OAuth2PasswordRequestForm parses the form
    F->>R: login(form, db)
    R->>S: authenticate(db, form.username, form.password)
    S->>DB: SELECT user WHERE email = normalized email
    S->>S: verify_password against user hash, or DUMMY_HASH if no user
    alt unknown email, wrong password or inactive user
        S-->>R: None
        R-->>C: 401 Incorrect email or password
    else valid
        S-->>R: User
        R->>R: create_access_token(subject=str(user.id))
        R-->>C: 200 Token (access_token, token_type bearer)
    end
```

### 6c. Authenticated POST /datasets

```mermaid
sequenceDiagram
    participant C as Client
    participant F as FastAPI
    participant D as deps.get_current_user
    participant R as datasets.create_dataset
    participant S as dataset_service.create_dataset
    participant DB as PostgreSQL
    C->>F: POST /datasets with Authorization Bearer token and JSON
    F->>D: oauth2_scheme extracts the token
    D->>D: decode_access_token then int(subject)
    D->>DB: user_service.get_by_id
    alt bad token, unknown user or inactive user
        D-->>C: 401 Could not validate credentials
    else authenticated
        D-->>F: User
        F->>F: Validate body as DatasetCreate (strip, 1 to 255 chars)
        F->>R: create_dataset(payload, db, user)
        R->>S: create_dataset(db, user, payload)
        S->>DB: INSERT into datasets with owner_id = user.id via commit_or_rollback
        S->>DB: db.refresh(dataset)
        R-->>C: 201 DatasetRead (no owner_id)
    end
```

### 6d. GET /datasets with pagination

```mermaid
sequenceDiagram
    participant C as Client
    participant F as FastAPI
    participant P as deps.get_pagination
    participant R as datasets.list_datasets
    participant S as dataset_service.list_datasets
    participant DB as PostgreSQL
    C->>F: GET /datasets?limit=2&offset=2 with Bearer token
    F->>F: get_current_user authenticates (401 on failure)
    F->>P: get_pagination validates limit 1 to 100, offset >= 0
    P-->>F: Pagination(limit=2, offset=2)
    F->>R: list_datasets(db, user, page)
    R->>S: list_datasets(db, user.id, 2, 2)
    S->>DB: SELECT count(*) WHERE owner_id = user.id
    S->>DB: SELECT ... WHERE owner_id ORDER BY created_at DESC, id DESC LIMIT 2 OFFSET 2
    S-->>R: items, total
    R-->>C: 200 Page of DatasetRead with items, total, limit, offset
```

### 6e. Someone else's dataset (the 404 rule)

```mermaid
sequenceDiagram
    participant B as Bob (authenticated)
    participant R as datasets.get_dataset
    participant S as dataset_service.get_dataset
    participant DB as PostgreSQL
    B->>R: GET /datasets/7 (dataset 7 belongs to Alice)
    R->>S: get_dataset(db, bob.id, 7)
    S->>DB: SELECT WHERE id = 7 AND owner_id = bob.id
    DB-->>S: no rows
    S-->>R: None
    R-->>B: 404 Dataset not found (identical to a truly missing id)
```

Bob cannot tell "does not exist" from "exists but is not yours". `DELETE /datasets/7` follows the same path through `dataset_service.delete_dataset`, which calls `get_dataset` first.

## 7. Part-by-part deep dive

### 7.1 Configuration

**What it is.** `app/core/config.py` defines a `Settings` class and a module-level `settings = Settings()` singleton that every other module imports.

```python
class Settings(BaseSettings):
    database_url: str
    test_database_url: str = "postgresql+psycopg://localhost/analytics_test"
    secret_key: str = Field(min_length=32)
    jwt_algorithm: Literal["HS256"] = "HS256"
    access_token_expire_minutes: int = 30

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
```

**How it works.** `pydantic-settings` reads environment variables (case-insensitive: `DATABASE_URL` fills `database_url`) and falls back to the `.env` file in the current directory. Real environment variables win over `.env`. `.env` is gitignored; `.env.example` is the committed template.

```python
    @field_validator("secret_key")
    @classmethod
    def _reject_example_placeholder(cls, value: str) -> str:
        if value.startswith("change-me"):
            raise ValueError(
                "SECRET_KEY is still the .env.example placeholder; "
                "generate one with: openssl rand -hex 32"
            )
        return value
```

**Why it is designed this way.**

- `database_url` and `secret_key` have no defaults, so a missing value is an error at import time, not a mystery at the first request. This is fail-fast.
- `secret_key` needs at least 32 characters (an HS256 key should be long and random). The placeholder in `.env.example` is 43 characters, so it would pass the length check; the validator exists precisely to catch someone who copied the example unchanged.
- `jwt_algorithm: Literal["HS256"]` means a typo or an attempt to configure `"none"` is rejected at startup. The algorithm is pinned in code, not negotiable.
- `test_database_url` has a default so tests work without extra setup.

**Gotchas.**

- `Settings()` runs at import time. That is why `tests/conftest.py` sets `SECRET_KEY` before importing `app`.
- `database_url` is required even for tests, because `app/database.py` builds its engine at import (building an engine does not connect, so this is harmless but the variable must exist).
- A `.env` line glued to the previous one (no trailing newline) silently corrupts a value; see the troubleshooting table in section 10.

### 7.2 Database layer

`app/database.py` holds the shared SQLAlchemy plumbing.

```python
engine = create_engine(settings.database_url, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, expire_on_commit=False)
```

| Piece | What it does | Why |
|---|---|---|
| `engine` | Owns the connection pool to Postgres | One per process |
| `pool_pre_ping=True` | Tests a pooled connection before handing it out; replaces dead ones | Survives Postgres restarts and idle-connection drops without a failed request |
| `SessionLocal` | Factory for `Session` objects (one per request) | A session is a unit of work, not a global |
| `autocommit=False` | Work happens in a transaction until you commit | Explicit commits are easier to reason about |
| `autoflush=False` | Queries do not silently write pending changes first | Predictable: nothing is sent until you flush or commit |
| `expire_on_commit=False` | Objects keep their loaded attributes after `commit()` | Avoids surprise re-queries when serialising the response |

**Base and the naming convention.**

```python
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)
```

Without this, constraints get database-generated names that differ between machines. Alembic can then neither autogenerate a reliable `DROP CONSTRAINT` nor compare models to the database cleanly. With it, `User.email`'s index is always `ix_users_email`, the primary key of `datasets` is always `pk_datasets`, and so on, everywhere.

**The session dependency.**

```python
def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
```

This is a generator dependency: FastAPI runs the code up to `yield`, injects the session into the route, then runs `finally` after the request. The session is therefore always closed, even if the route raises.

**The transaction story.**

```python
def commit_or_rollback(db: Session) -> None:
    """Commit the session; on any failure roll back (leaving it usable) and re-raise."""
    try:
        db.commit()
    except Exception:
        db.rollback()
        raise
```

A `Session` starts a transaction automatically on first use. `db.add(...)` only stages an object in memory. `commit()` sends the INSERT/UPDATE/DELETE and makes it permanent atomically. If a commit fails (for instance a unique violation), the session is left in a "needs rollback" state and any further use raises an error; `commit_or_rollback` rolls back so the session stays usable, then re-raises so the caller can translate the error (as `create_user` does with `IntegrityError`). Read-only endpoints never commit; `db.close()` in `get_db` ends their transaction and returns the connection to the pool.

**Gotchas.** With `autoflush=False`, an object you `db.add()` is invisible to your next `select()` until you commit or call `db.flush()`. Forgetting `commit_or_rollback` means your change is silently discarded when the session closes.

### 7.3 Data model

All four tables are created by `0001_initial.py`. Only `users` and `datasets` are used by endpoints in Phase 1.

```mermaid
erDiagram
    users ||--o{ datasets : owns
    datasets ||--o{ sales_records : contains
    datasets ||--o{ processing_jobs : tracked_by
    users {
        int id PK
        string email UK
        string hashed_password
        boolean is_active
        timestamptz created_at
    }
    datasets {
        int id PK
        int owner_id FK
        string name
        text description
        string original_filename
        string status
        int row_count
        timestamptz created_at
        timestamptz updated_at
    }
    sales_records {
        bigint id PK
        int dataset_id FK
        string order_id
        string product
        numeric revenue
        string customer_id
        date order_date
        string region
    }
    processing_jobs {
        uuid id PK
        int dataset_id FK
        string status
        text error_message
        int total_rows
        int valid_rows
        int invalid_rows
        timestamptz created_at
        timestamptz started_at
        timestamptz finished_at
    }
```

**users** (used now)

| Column | Type | Constraints / default | Notes |
|---|---|---|---|
| `id` | Integer | PK | |
| `email` | String(255) | NOT NULL, unique index `ix_users_email` | Stored lowercase by `normalize_email` (code only) |
| `hashed_password` | String(255) | NOT NULL | Argon2 string, never the password |
| `is_active` | Boolean | NOT NULL, server default true | Inactive users cannot log in or use tokens |
| `created_at` | DateTime(timezone=True) | NOT NULL, server default `now()` | |

**datasets** (used now)

| Column | Type | Constraints / default | Notes |
|---|---|---|---|
| `id` | Integer | PK | |
| `owner_id` | Integer | NOT NULL, FK `users.id` ON DELETE CASCADE, indexed | Never exposed in responses |
| `name` | String(255) | NOT NULL | |
| `description` | Text | nullable | |
| `original_filename` | String(255) | nullable | For Week 4 uploads |
| `status` | String(20) | NOT NULL, default and server default `created` | Values from `DatasetStatus` |
| `row_count` | Integer | nullable | For Week 4 |
| `created_at` | DateTime(timezone=True) | NOT NULL, server default `now()` | |
| `updated_at` | DateTime(timezone=True) | NOT NULL, server default `now()`, ORM `onupdate=func.now()` | No update endpoint yet |

**sales_records** (Week 4)

| Column | Type | Constraints | Notes |
|---|---|---|---|
| `id` | BigInteger | PK, autoincrement | Millions of rows are expected |
| `dataset_id` | Integer | NOT NULL, FK `datasets.id` ON DELETE CASCADE | |
| `order_id` | String(100) | NOT NULL | Unique per dataset |
| `product` | String(255) | NOT NULL | |
| `revenue` | Numeric(14, 2) | NOT NULL | Exact decimal money |
| `customer_id` | String(100) | nullable | |
| `order_date` | Date | NOT NULL | |
| `region` | String(100) | NOT NULL | |

**processing_jobs** (Week 6)

| Column | Type | Constraints / default | Notes |
|---|---|---|---|
| `id` | Uuid | PK, ORM default `uuid.uuid4` | Unguessable, safe to put in URLs |
| `dataset_id` | Integer | NOT NULL, FK ON DELETE CASCADE, indexed | |
| `status` | String(20) | NOT NULL, default `pending` | Values from `JobStatus` |
| `error_message` | Text | nullable | |
| `total_rows`, `valid_rows`, `invalid_rows` | Integer | nullable | |
| `created_at` | DateTime(timezone=True) | NOT NULL, server default `now()` | |
| `started_at`, `finished_at` | DateTime(timezone=True) | nullable | |

**Indexes and why each exists**

| Index | Table | Why |
|---|---|---|
| `ix_users_email` (unique) | users | Login looks users up by email; uniqueness also enforces "one account per email" even under concurrency |
| `ix_datasets_owner_id` | datasets | Finds one owner's datasets; supports the FK |
| `ix_datasets_owner_id_created_at` | datasets | Serves "my datasets, newest first" |
| `uq_sales_records_dataset_id_order_id` (unique) | sales_records | No duplicate order inside one dataset; Week 4 duplicate handling relies on it |
| `ix_sales_records_dataset_id_order_date` | sales_records | Date-range and daily/monthly revenue queries (Week 5) |
| `ix_sales_records_dataset_id_region` | sales_records | Sales by region |
| `ix_sales_records_dataset_id_product` | sales_records | Top products |
| `ix_processing_jobs_dataset_id` | processing_jobs | Jobs for a dataset; supports the FK |

Observation: `sales_record.py` explicitly avoids a separate `dataset_id` index because it is the leading column of the composite indexes. `datasets` has both `ix_datasets_owner_id` and `ix_datasets_owner_id_created_at`; since a B-tree on `(owner_id, created_at)` can already serve `owner_id`-only lookups, the single-column one is likely redundant. It is harmless at this size and a good "what would you clean up" interview answer.

**Foreign keys and cascades.** Every child table has `ondelete="CASCADE"`: deleting a user deletes their datasets, which deletes their sales records and jobs, all inside Postgres. The ORM relationships use `cascade="all, delete-orphan", passive_deletes=True`, which tells SQLAlchemy "do not load the children to delete them one by one; the database will do it." `test_deleting_a_user_cascades_to_their_datasets` proves it.

**Design choices worth being able to explain.**

- Enums as strings: `status` is `String(20)`, with `DatasetStatus(str, Enum)` and `JobStatus(str, Enum)` as the Python-side vocabulary. A native PG enum type needs a migration (and awkward `ALTER TYPE`) every time a status is added.
- `Numeric(14, 2)` for `revenue`: floats cannot represent 0.10 exactly; money needs exact decimals.
- `DateTime(timezone=True)` is `timestamptz`: stores an absolute instant (UTC), avoiding timezone bugs.
- `Uuid` for `processing_jobs.id`: job ids go into URLs (`/jobs/{job_id}` in Week 6) and should not be guessable or reveal volume.
- `status` columns set both an ORM `default` and a `server_default`; `created_at` uses only `server_default=func.now()`. Either way the database can fill the value, so rows inserted outside the ORM (a script, plain SQL) are still correct.

### 7.4 Migrations (Alembic)

**What a migration is.** A migration is a versioned script that moves the schema from one state to the next, with an `upgrade()` and a `downgrade()`. Alembic records the current version in an `alembic_version` table. This beats `Base.metadata.create_all()`, which only creates missing tables and never alters existing ones.

**`alembic.ini`.**

```ini
script_location = %(here)s/migrations
prepend_sys_path = .
# sqlalchemy.url = driver://user:pass@localhost/dbname   (commented out on purpose)
```

- `script_location` says where migration scripts live; `prepend_sys_path = .` lets `env.py` do `import app`.
- The DB URL is intentionally absent so the password and host live in exactly one place (`.env`), not in a committed file.

**`migrations/env.py`, the important lines.**

```python
from app import models  # noqa: F401  (registers every table on Base.metadata)
...
config.set_main_option("sqlalchemy.url", settings.database_url.replace("%", "%%"))
target_metadata = Base.metadata
```

- Importing `app.models` is what registers all tables on `Base.metadata`; without it autogenerate would see an empty model and propose dropping everything.
- The URL comes from app settings. `%` is doubled because Alembic's config uses `ConfigParser`, where `%` starts interpolation; a URL-encoded password like `p%40ss` would otherwise crash.
- `target_metadata = Base.metadata` is the "desired state" that autogenerate compares against the live database.

```python
connectable = engine_from_config(
    config.get_section(config.config_ini_section, {}),
    prefix="sqlalchemy.",
    poolclass=pool.NullPool,
)
...
context.configure(connection=connection, target_metadata=target_metadata, compare_type=True)
```

- `NullPool`: a migration is a short-lived command, so connections are opened and closed directly, with no pool lingering.
- `compare_type=True`: detect column type changes (for example `String(100)` to `String(255)`), not just added/removed columns. It is explicit so the intent is visible.
- Offline mode (`run_migrations_offline`) renders SQL with `literal_binds=True` instead of connecting, useful for handing SQL to a DBA.

**Anatomy of `0001_initial.py`.** Header ids: `revision = "0001_initial"`, `down_revision = None` (it is the first). `upgrade()` creates tables in dependency order (parents first): `users`, `datasets`, `sales_records`, `processing_jobs`. Constraint names are wrapped in `op.f(...)`, which says "this name is final, do not apply the naming convention again":

```python
sa.PrimaryKeyConstraint("id", name=op.f("pk_users")),
...
op.create_index(op.f("ix_users_email"), "users", ["email"], unique=True)
```

`downgrade()` reverses it exactly, children before parents (`processing_jobs`, then `sales_records`, `datasets`, `users`), dropping indexes before each table.

**Why it was hand-written.** The schema was designed up front and written deliberately so every index and constraint name is visible and reviewed, rather than trusting autogenerate for the very first migration. The proof it is correct is `alembic check`: it runs autogenerate's comparison and fails if the models and the migrated database differ. It passes (prints "No new upgrade operations detected") when they match, and CI runs it on every push.

**Workflow for adding a column later (example: `Dataset.source_url`).**

1. Edit the model: `source_url: Mapped[str | None] = mapped_column(String(500))` in `app/models/dataset.py`.
2. Generate a draft: `uv run alembic revision --autogenerate -m "add datasets.source_url"`.
3. Read the generated file in `migrations/versions/`. Autogenerate cannot detect renames (it emits drop plus add, which loses data), and it can miss things. Edit by hand if needed. A new NOT NULL column on a table with rows needs a default or a three-step add/backfill/constrain.
4. Apply: `uv run alembic upgrade head`.
5. Verify parity: `uv run alembic check`.
6. Test the way back once: `uv run alembic downgrade -1`, then `uv run alembic upgrade head`.
7. Commit the model change and the migration file together.

Useful extras: `uv run alembic current` (what version is the DB at), `uv run alembic history`.

### 7.5 Security

All of this lives in `app/core/security.py`.

**Password hashing (argon2id).**

```python
_password_hash = PasswordHash.recommended()

def hash_password(password: str) -> str:
    return _password_hash.hash(password)

def verify_password(password: str, hashed_password: str) -> bool:
    return _password_hash.verify(password, hashed_password)
```

- A hash is a one-way function: you can check a password against it but cannot recover the password. Encryption, by contrast, is reversible with a key. Never encrypt passwords; hash them.
- An argon2 string looks like `$argon2id$v=19$m=...,t=...,p=...$<salt>$<hash>`. It carries the variant (`argon2id`), the cost parameters (memory, time, parallelism), a random per-password salt, and the digest. Verification reads the parameters back out of the string, which is why costs can be raised later without breaking old hashes.
- The salt is random per hash, so the same password hashes differently each time. That defeats rainbow tables and hides which users share a password. `test_hashing_twice_gives_different_hashes` asserts it.
- Why not SHA-256 or MD5? They are designed to be fast, so an attacker with a stolen database can try billions of guesses per second. Argon2 is deliberately slow and memory-hard, which makes GPU cracking expensive. Why not bcrypt? bcrypt is still acceptable, but argon2id is the current recommendation and `PasswordHash.recommended()` is a one-liner.
- `max_length=128` on passwords (see schemas) bounds the work an attacker can force by sending huge passwords.

**JWT anatomy.** A token is three base64url parts: `header.payload.signature`.

| Part | In this project | Notes |
|---|---|---|
| Header | `{"alg": "HS256", "typ": "JWT"}` | Says how it was signed |
| Payload (claims) | `{"sub": "<user id>", "iat": <issued-at>, "exp": <expiry>}` | Base64 is encoding, not encryption: anyone can read it. Never put secrets in it |
| Signature | HMAC-SHA256 over `header.payload` using `SECRET_KEY` | Proves the token was issued by someone with the key and was not modified |

```python
def create_access_token(subject: str, expires_delta: timedelta | None = None) -> str:
    now = datetime.now(UTC)
    expires = expires_delta or timedelta(minutes=settings.access_token_expire_minutes)
    claims = {"sub": subject, "iat": now, "exp": now + expires}
    return jwt.encode(claims, settings.secret_key, algorithm=settings.jwt_algorithm)
```

`sub` (subject) is the user id as a string. `iat` is issued-at, `exp` is expiry (30 minutes by default).

```python
def decode_access_token(token: str) -> str | None:
    try:
        payload = jwt.decode(
            token,
            settings.secret_key,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "exp"]},
        )
    except jwt.PyJWTError:
        return None
    subject = payload.get("sub")
    return subject if isinstance(subject, str) else None
```

- `algorithms=[settings.jwt_algorithm]` pins the accepted algorithm. This defeats the classic "alg=none" attack (a forged token with no signature) and algorithm-confusion attacks. `test_unsigned_token_returns_none` proves an `alg=none` token is rejected.
- `require: ["sub", "exp"]` means tokens without an expiry or subject are rejected; a token that never expires would be a permanent credential.
- Every failure (bad signature, expired, malformed, wrong algorithm, missing claims) is a subclass of `jwt.PyJWTError`, so one `except` turns all of them into `None`, and the dependency turns `None` into one uniform 401.
- The signing key is the whole security of the system: if `SECRET_KEY` leaks, anyone can mint valid tokens for any user. That is why config validation insists on a long, non-placeholder key.

**Constant-time-ish login.**

```python
DUMMY_HASH = _password_hash.hash("dummy-password-for-timing-equalisation")
...
password_ok = verify_password(password, user.hashed_password if user else DUMMY_HASH)
if user is None or not password_ok or not user.is_active:
    return None
```

If login returned instantly for unknown emails but spent ~100 ms hashing for known ones, an attacker could measure response time to learn which emails are registered (a timing side channel). So `authenticate` always performs exactly one argon2 verification, using a dummy hash when there is no such user.

**Identical errors.** Unknown email, wrong password and inactive user all return the same `401 Incorrect email or password`. Different messages would tell an attacker which part was wrong (user enumeration).

**The 409-on-register trade-off.** `POST /auth/register` with an existing email returns `409 Email already registered`. That is friendly and clear for real users, but it reveals that the email has an account, which somewhat undermines the care taken at login. Production systems often reply "check your email" regardless, and send a verification mail. Phase 1 chooses clarity; the trade-off is listed in section 9.

### 7.6 Schemas (Pydantic v2)

Schemas are the API's contract, separate from the ORM models. Request models define what clients may send; response models define what the server will ever reveal.

| Schema | File | Direction | Fields and rules |
|---|---|---|---|
| `UserCreate` | `schemas/user.py` | request | `email: EmailStr`, `password: str` with `min_length=8, max_length=128` |
| `UserRead` | `schemas/user.py` | response | `id`, `email`, `is_active`, `created_at` |
| `Token` | `schemas/auth.py` | response | `access_token`, `token_type="bearer"` |
| `DatasetCreate` | `schemas/dataset.py` | request | `name` (1 to 255), `description` (optional, max 5000), whitespace stripped |
| `DatasetRead` | `schemas/dataset.py` | response | `id, name, description, original_filename, status, row_count, created_at, updated_at` |
| `Page[T]` | `schemas/common.py` | response | `items: list[T]`, `total`, `limit`, `offset` |

```python
class DatasetCreate(BaseModel):
    # strip_whitespace runs before min_length, so "   " is rejected as empty.
    name: str = Field(min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=5000)

    model_config = ConfigDict(str_strip_whitespace=True)
```

- `from_attributes=True` (`model_config = ConfigDict(from_attributes=True)` on `UserRead` and `DatasetRead`) lets Pydantic read attributes off an ORM object (`DatasetRead.model_validate(item)`) instead of requiring a dict.
- Why responses never include `hashed_password` or `owner_id`: the response model is an allow-list. `response_model=UserRead` makes FastAPI drop every field not declared, so a future column cannot leak by accident. Tests assert `"hashed_password" not in body` and `"owner_id" not in body`.
- `max_length=128` on the password and `max_length=5000` on description bound the payload sizes the database and argon2 must handle.
- The generic envelope uses Python 3.12 syntax: `class Page[T](BaseModel)`. Routes use `Page[DatasetRead]`, which FastAPI documents precisely in OpenAPI. One envelope serves every future list endpoint (DRY).
- `DatasetRead.status` is typed `str`, not the `DatasetStatus` enum; the DB column is a plain string too.

Gotcha: `EmailStr` validates the email format, but it is the service (`normalize_email`, see 7.7) that guarantees the stored value is trimmed and lowercase.

### 7.7 Services layer

**Why it exists.** Routers deal with HTTP (status codes, headers, request shapes). Services deal with the domain (users, datasets, ownership, transactions). Separating them means the logic is testable without HTTP (`conftest.make_user` calls `user_service.create_user` directly), reusable by future Celery workers (Week 6) where there is no request, and the router stays small (Single Responsibility).

**`user_service`**

| Function | What it does |
|---|---|
| `normalize_email(email)` | `email.strip().lower()`; the single place email canonicalisation happens |
| `get_by_email(db, email)` | Looks up a user by normalized email, or `None` |
| `get_by_id(db, user_id)` | `db.get(User, user_id)`; used by `get_current_user` |
| `create_user(db, email, password)` | Normalizes, hashes, inserts, commits; converts `IntegrityError` into `EmailAlreadyRegistered` |
| `authenticate(db, email, password)` | The constant-time-ish check described in 7.5; returns the `User` or `None` |

`create_user` does not "check then insert". It simply inserts and lets the unique index decide:

```python
db.add(user)
try:
    commit_or_rollback(db)
except IntegrityError:
    raise EmailAlreadyRegistered(email) from None
```

A check-then-insert has a race: two simultaneous requests both see "no such email" and both insert. Relying on the database constraint is the only race-free way.

**`dataset_service`**

| Function | What it does |
|---|---|
| `create_dataset(db, owner, payload)` | Inserts a dataset with `owner_id=owner.id`, commits, refreshes |
| `list_datasets(db, owner_id, limit, offset)` | Returns `(items, total)` for one owner, newest first |
| `get_dataset(db, owner_id, dataset_id)` | One dataset or `None`; the ownership check |
| `delete_dataset(db, owner_id, dataset_id)` | Returns `False` if not found/not owned, else deletes and returns `True` |

**Ownership inside the query.**

```python
stmt = select(Dataset).where(Dataset.id == dataset_id, Dataset.owner_id == owner_id)
return db.scalar(stmt)
```

The ownership rule is part of the SQL `WHERE`, not an `if dataset.owner_id != user.id` afterwards. A forgotten `if` is a classic IDOR (insecure direct object reference) bug; a query that cannot return other people's rows cannot leak them. `delete_dataset` reuses `get_dataset`, so the rule exists once.

**Domain errors to HTTP.** The service raises `EmailAlreadyRegistered`, a plain Python exception that knows nothing about HTTP. The router maps it:

```python
except user_service.EmailAlreadyRegistered:
    raise HTTPException(
        status_code=status.HTTP_409_CONFLICT, detail="Email already registered"
    ) from None
```

(`from None` hides the internal exception chain from the traceback.) Likewise, services return `None`/`False` for "not found" and the router decides it is a 404.

### 7.8 API layer

**`app/main.py`** creates `FastAPI(title="Intelligent Analytics Platform")`, includes the three routers and defines `GET /health`, which returns `{"status": "ok"}` without touching the database (it only proves the process is up; a DB-aware readiness check is a Week 10 topic).

**`app/api/deps.py`**

| Item | Purpose |
|---|---|
| `DbSession = Annotated[Session, Depends(get_db)]` | Type alias: add `db: DbSession` to any route to get a session |
| `oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")` | Reads `Authorization: Bearer <token>`; responds 401 with `WWW-Authenticate: Bearer` if absent; tells `/docs` where to log in |
| `get_current_user(token, db)` | Decodes the token, parses `sub` as an int, loads the user; any failure raises the same 401 `Could not validate credentials` |
| `CurrentUser = Annotated[User, Depends(get_current_user)]` | Type alias for "the authenticated user" |
| `Pagination` / `get_pagination` / `PaginationParams` | Frozen dataclass with `limit` (1 to 100, default 20) and `offset` (>= 0, default 0) |

```python
user = user_service.get_by_id(db, user_id)
if user is None or not user.is_active:
    raise _credentials_error()
```

Checking the database on every request means a deleted or deactivated user is locked out immediately, even though their JWT is still cryptographically valid. That is the price of stateless tokens made safe.

**Routers**

- `auth.py`: `register` (201, maps `EmailAlreadyRegistered` to 409) and `login` (form login, 401 on failure, returns `Token(access_token=create_access_token(subject=str(user.id)))`).
- `users.py`: `read_me` returns the `CurrentUser` as `UserRead`.
- `datasets.py`: create, list, get, delete. `_not_found()` builds the one shared 404.

**Endpoint reference**

| Method | Path | Auth | Request | Success | Error statuses |
|---|---|---|---|---|---|
| GET | `/health` | no | none | 200 `{"status": "ok"}` | none |
| POST | `/auth/register` | no | JSON `{email, password}` | 201 `UserRead` | 409 duplicate email, 422 validation |
| POST | `/auth/login` | no | form `username` (the email), `password` | 200 `Token` | 401 bad credentials, 422 missing fields |
| GET | `/users/me` | yes | none | 200 `UserRead` | 401 |
| POST | `/datasets` | yes | JSON `{name, description?}` | 201 `DatasetRead` | 401, 422 |
| GET | `/datasets` | yes | query `limit` (1-100, default 20), `offset` (default 0) | 200 `Page[DatasetRead]` | 401, 422 |
| GET | `/datasets/{dataset_id}` | yes | path id 1..2147483647 | 200 `DatasetRead` | 401, 404, 422 |
| DELETE | `/datasets/{dataset_id}` | yes | path id 1..2147483647 | 204, empty body | 401, 404, 422 |

There is no update (PUT/PATCH) endpoint yet. Do not assume one.

**Status codes as used here**

| Code | Meaning in this project |
|---|---|
| 401 Unauthorized | "Who are you?" fails: missing/invalid/expired token, unknown or inactive user, bad login. Always with `WWW-Authenticate: Bearer` |
| 403 Forbidden | "I know who you are, you may not do this." The code never returns 403: other users' datasets are hidden behind 404 instead |
| 404 Not Found | Dataset missing or not yours (indistinguishable) |
| 409 Conflict | Registering an email that already exists |
| 422 Unprocessable Entity | FastAPI/Pydantic validation failed: bad email, short password, empty name, `limit=0`, id out of range |

**The Path guard.**

```python
# Bounded to the INTEGER column range so huge ids are a 422, not a database error (500).
DatasetId = Annotated[int, Path(ge=1, le=2_147_483_647)]
```

`datasets.id` is a 32-bit `INTEGER`. Passing `99999999999` to Postgres would raise a numeric-out-of-range error, which would surface as a 500. Validating the range up front turns it into a clean 422 (tests: `test_out_of_range_dataset_id_returns_422`).

**OAuth2 password form login.** `login` takes `Annotated[OAuth2PasswordRequestForm, Depends()]`, which reads `application/x-www-form-urlencoded` data, not JSON. The OAuth2 spec fixes the field names `username` and `password`; this API treats `username` as the email (see the comment in `login`). Following the standard is what makes Swagger UI work: in `/docs`, click Authorize, enter email and password, and Swagger POSTs the form to `tokenUrl="/auth/login"`, stores the returned token and sends `Authorization: Bearer ...` on later calls. Form parsing is why `python-multipart` is a dependency.

### 7.9 Pagination

```python
def list_datasets(db: Session, owner_id: int, limit: int, offset: int) -> tuple[list[Dataset], int]:
    total = db.scalar(select(func.count()).select_from(Dataset).where(Dataset.owner_id == owner_id))
    stmt = (
        select(Dataset)
        .where(Dataset.owner_id == owner_id)
        .order_by(Dataset.created_at.desc(), Dataset.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(db.scalars(stmt)), total or 0
```

| Aspect | Behaviour |
|---|---|
| Parameters | `limit` default 20, 1 to 100; `offset` default 0, >= 0 (enforced by `Query(ge=..., le=...)` in `get_pagination`) |
| Response | `{items, total, limit, offset}`; `total` is the count for this owner, not just this page, so a UI can draw page numbers |
| Ordering | Newest first by `created_at`, with `id` as the tie-breaker |
| Count query | A second query, `SELECT count(*) ... WHERE owner_id = ...` |
| Past the end | `offset=10` with one row gives `items == []` and `total == 1` (not an error) |

Why the tie-breaker: `created_at` is set by `now()`, which in Postgres is the transaction start time, so two rows can share a timestamp. Without a unique secondary sort key, the database may return tied rows in different orders between requests, so a row can appear on two pages or none. `id` is unique, so the order is total and stable.

Why bounds: `limit <= 100` stops a client asking for a million rows; `offset >= 0` avoids a database error.

**Known limitation: deep OFFSET.** `OFFSET 100000` makes Postgres walk and discard 100,000 rows before returning yours, so cost grows with the page number. Also if rows are inserted between page requests, items shift between pages. The alternative is keyset (cursor) pagination: `WHERE (created_at, id) < (:last_created_at, :last_id) ... LIMIT n`. Offset is fine for per-user dataset lists (small); it matters for the large `sales_records` listing in Week 4. The count and the page are also two separate queries, so under concurrent writes `total` can be momentarily out of step with `items`.

### 7.10 Testing

**Strategy.** Tests run the real FastAPI app against a real PostgreSQL database, using a separate database whose name must end in `_test`.

- Why real Postgres, not mocks or SQLite: the behaviours that matter here are database behaviours: unique indexes (409 on duplicates), foreign keys and `ON DELETE CASCADE`, `Numeric`, `timestamptz`, `now()` defaults. A mock would only prove that your code calls the mock. SQLite would differ in constraint and type behaviour.
- Safety guard in `conftest.py`:

```python
_test_db_name = make_url(settings.test_database_url).database or ""
if not _test_db_name.endswith("_test"):
    raise RuntimeError(
        f"Refusing to run tests: TEST_DATABASE_URL database {_test_db_name!r} "
        "does not end with '_test'."
    )
```

The fixtures drop and truncate tables, so this refuses to run against any database that is not clearly throwaway.

- Schema lifecycle: a session-scoped fixture calls `Base.metadata.create_all(test_engine)` once and `drop_all` at the end.
- Isolation: an autouse fixture truncates all tables before every test:

```python
tables = ", ".join(f'"{table.name}"' for table in reversed(Base.metadata.sorted_tables))
with test_engine.begin() as conn:
    conn.execute(text(f"TRUNCATE TABLE {tables} RESTART IDENTITY CASCADE"))
```

`RESTART IDENTITY` resets ids so each test starts at 1; `CASCADE` handles foreign keys. This is simpler and closer to production than wrapping each test in a rolled-back transaction (which would hide real commit behaviour such as `commit_or_rollback`).

- Overriding the app's DB: `app.dependency_overrides[get_db] = override_get_db` makes every request in a test use a session on the test engine, so the production database is never touched.

**Fixtures**

| Fixture | Scope | What it does |
|---|---|---|
| `_schema` | session, autouse | `create_all` before the suite, `drop_all` and `dispose()` after |
| `_clean_tables` | function, autouse | `TRUNCATE ... RESTART IDENTITY CASCADE` before each test |
| `db` | function | A `Session` bound to the test engine, for direct DB setup and assertions |
| `client` | function | `TestClient(app)` with `get_db` overridden; clears overrides after |
| `make_user` | function | Factory: creates a user through `user_service.create_user`, returns an `Account` |
| `auth_headers` | function | Factory: logs in via `/auth/login` and returns `{"Authorization": "Bearer ..."}` |
| `user`, `other_user` | function | Pre-made `alice@example.com` and `bob@example.com` |
| `headers`, `other_headers` | function | Bearer headers for alice and bob |

`tests/support.py` defines `Account`, a frozen dataclass holding the persisted `User` plus the plain password (the DB only has the hash, and login tests need the original). It also exposes `.email`.

Detail worth knowing: the `db` fixture session and the request's session are different sessions. A test that edits data via `db` must `db.commit()` before calling the API, or the request will not see it (see `test_me_with_inactive_user_returns_401`).

**Test files** (54 test functions; roughly 64 cases once parametrised, by static count)

| File | Functions | Covers | Representative tests |
|---|---|---|---|
| `test_health.py` | 1 | App boots, `/health` | `test_health` |
| `test_security.py` | 11 | Hashing and JWT in isolation: salt, verify, claims, expiry, forgery, tampering, `alg=none` | `test_hashing_twice_gives_different_hashes`, `test_expired_token_returns_none`, `test_unsigned_token_returns_none` |
| `test_auth.py` | 11 | Register (201, no leaked hash, lowercase, 409 case-insensitive, 422) and login (token, wrong password, unknown email, case-insensitive, inactive) | `test_register_duplicate_email_is_case_insensitive`, `test_login_inactive_user_returns_401` |
| `test_users.py` | 7 | `/users/me`: ok, no token, malformed, expired, non-numeric subject, deleted user, inactive user | `test_me_with_token_of_deleted_user_returns_401` |
| `test_datasets.py` | 24 | Auth required on every route, create defaults and validation, list scoping/ordering/pagination/bounds, get, path id bounds, delete, ownership isolation, cascade | `test_get_other_users_dataset_returns_404`, `test_list_pagination_slices_with_limit_and_offset`, `test_deleting_a_user_cascades_to_their_datasets` |

**Not covered yet:** the migration itself is not exercised by pytest (tests build the schema with `create_all`; the CI `alembic upgrade head` + `alembic check` steps cover that gap), no concurrency/race tests, no load or performance tests, no tests for `/health` when the DB is down, no coverage measurement, and nothing for features that do not exist yet (uploads, jobs). `sales_records` and `processing_jobs` have no behavioural tests.

### 7.11 Tooling and CI

**uv.** `pyproject.toml` declares dependencies (`[project] dependencies`) and dev tools (`[dependency-groups] dev`: httpx, pytest, ruff). `uv.lock` pins every transitive version, so your laptop and CI install identical packages. `uv sync` creates `.venv` from the lock; `uv sync --locked` (used in CI) fails if `pyproject.toml` and `uv.lock` disagree, catching a forgotten lock update. `uv run <cmd>` runs inside that environment.

**pytest config.** `pythonpath = ["."]` lets tests `import app` and `import tests.support`; `testpaths = ["tests"]`.

**ruff config.**

```toml
[tool.ruff]
target-version = "py312"
line-length = 100

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP"]
```

Rules: `E` pycodestyle errors, `F` pyflakes (unused imports/names), `I` import sorting, `B` bugbear (likely bugs), `UP` pyupgrade (modern syntax). Two per-file exceptions: `tests/conftest.py` ignores `E402` (imports must follow the `SECRET_KEY` line) and migrations ignore `E501` (long `op.*` lines).

**GitHub Actions** (`.github/workflows/ci.yml`), job `lint-and-test` on `ubuntu-latest`, triggered by pushes to `main` and all pull requests, with `permissions: contents: read`:

| Step | Command | Purpose |
|---|---|---|
| Postgres service | `services: postgres` (image `postgres:16`, db `analytics_test`, health check `pg_isready`) | A real throwaway database next to the job; steps wait until it is healthy |
| Env vars | `DATABASE_URL`, `TEST_DATABASE_URL` (both the CI database), `SECRET_KEY` (a fixed CI-only key) | Satisfies `Settings`; the CI key is not a real secret |
| Checkout, `setup-uv` | `actions/checkout@v4`, `astral-sh/setup-uv@v6` with cache | Get code and uv |
| Install | `uv sync --locked` | Reproducible deps |
| Lint | `uv run ruff check .` | Style and bug patterns |
| Format check | `uv run ruff format --check .` | Fails if formatting differs; does not rewrite |
| Migrate | `uv run alembic upgrade head` | Proves the migration runs on an empty DB |
| Parity | `uv run alembic check` | Fails if models and migrations drifted |
| Test | `uv run pytest -q` | The suite |

## 8. Design decisions and trade-offs

| Decision | Alternatives | Why chosen |
|---|---|---|
| Sync SQLAlchemy (`def` routes) | Async SQLAlchemy with `async def` | Simpler to learn, debug and test; FastAPI runs sync routes in a threadpool. Async can be revisited if concurrency demands it |
| Services layer between routers and DB | Query directly in route functions | Keeps HTTP separate from business rules; testable without HTTP; reusable by Celery workers later |
| 404 (not 403) for other users' datasets | 403 Forbidden | 403 confirms the id exists; 404 reveals nothing and blocks id probing (IDOR enumeration) |
| Status as `String(20)` + Python Enum | Native PostgreSQL enum type | Adding a status needs no migration; PG enums are awkward to alter |
| Argon2id via pwdlib | bcrypt, scrypt, PBKDF2, SHA-256 | Current best-practice, memory-hard; trivial API; salt and parameters embedded in the string |
| SQLAlchemy `naming_convention` | Let Postgres auto-name constraints | Deterministic names make autogenerate, drops and `alembic check` reliable |
| Hand-written first migration | `alembic revision --autogenerate` | Deliberate, reviewed schema; `alembic check` proves it matches the models |
| `Numeric(14, 2)` for revenue | `Float` | Exact decimal arithmetic for money; up to 999,999,999,999.99 |
| `BigInteger` PK on `sales_records` | `Integer` | This table will hold millions of rows; a 32-bit id caps at about 2.1 billion and migrating a PK type later is painful |
| Separate `*_test` DB, truncate per test | Same DB, SQLite, rollback-per-test transactions | Real Postgres behaviour; a name guard prevents wiping dev data; truncate keeps tests independent and exercises real commits |
| Email lowercased in code only | DB check constraint or `citext` | Simple and testable now; the DB does not enforce it (see section 9) |
| Stateless JWT access token | Server-side sessions | No session store needed; the per-request user lookup still gives immediate lock-out for deleted/inactive users |
| Offset pagination | Keyset/cursor | Simple, supports page numbers, fine for small per-user lists |

## 9. Known limitations and deferred items

| Limitation | Impact | Planned handling |
|---|---|---|
| No rate limiting or brute-force protection on `/auth/login` and `/auth/register` | Passwords can be guessed at network speed (argon2 slows each guess, not the count) | Not scheduled in `plan.md`; sensible alongside Week 10 hardening |
| Lowercase email not enforced by the database | Rows inserted outside the service (a script, SQL) could create case-variant duplicates | Not scheduled; add a CHECK constraint `email = lower(email)` via a migration (the `ck` naming convention is ready) |
| Deep OFFSET pagination | Slow and unstable for very large offsets | Matters when `sales_records` listing arrives (Week 4); index review in Week 11 |
| No connection pool tuning | Defaults of `create_engine` (pool size, overflow) are used | Natural fit for Week 10 deployment |
| No refresh tokens, no logout, no token revocation | A stolen token works until it expires (30 min) | Not in `plan.md`; would be a later hardening step |
| No email verification, no password reset | Anyone can register any address | Not in `plan.md` |
| Registration reveals existing emails (409) | User enumeration through the register endpoint | Accepted trade-off for clarity; revisit with rate limiting and email flows |
| No request body size limit | A huge JSON body is read before validation (field `max_length` limits apply after parsing) | File size limits arrive with CSV upload (Week 4); a global limit is not scheduled |
| No update endpoint for datasets | Cannot rename or edit a dataset | Not in the Phase 1 API list; see Exercise 1 |
| `/health` does not check the database | Reports "ok" even if Postgres is down | Health vs readiness is a Week 10 topic |
| `sales_records`, `processing_jobs`, `DatasetStatus` transitions unused | Tables exist but nothing writes them | Weeks 4 and 6 |
| Migrations not covered by pytest | Tests use `create_all` | Mitigated by CI `alembic upgrade head` + `alembic check` |

## 10. How to run everything from scratch

You run these yourself in a terminal; this document does not execute anything.

**Prerequisites:** Python 3.12 or newer, [uv](https://docs.astral.sh/uv/), PostgreSQL running locally (for example `brew install postgresql@16` and `brew services start postgresql@16`), and `openssl`.

```bash
# 1. Install dependencies from the lockfile
uv sync

# 2. Create the databases (dev and test)
createdb analytics
createdb analytics_test

# 3. Create .env from the template, WITHOUT the placeholder key
grep -v '^SECRET_KEY=' .env.example > .env

# 4. Append a real key. The leading \n guarantees it starts on its own line
printf '\nSECRET_KEY=%s\n' "$(openssl rand -hex 32)" >> .env

# 5. Create the tables
uv run alembic upgrade head

# 6. Confirm models and migrations match (expect "No new upgrade operations detected")
uv run alembic check

# 7. Start the API (docs at http://127.0.0.1:8000/docs)
uv run uvicorn app.main:app --reload

# 8. In another terminal: tests and lint
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

Optional: `uv run python -m scripts.check_db` prints the Postgres version to prove the connection works (from the repo root so `app` is importable).

**curl walkthrough** (server running on port 8000):

```bash
BASE=http://127.0.0.1:8000

# Register
curl -s -X POST $BASE/auth/register \
  -H 'Content-Type: application/json' \
  -d '{"email":"alice@example.com","password":"correct-horse-battery"}'

# Login (form data, not JSON) and capture the token
TOKEN=$(curl -s -X POST $BASE/auth/login \
  -d 'username=alice@example.com' -d 'password=correct-horse-battery' \
  | python3 -c 'import sys, json; print(json.load(sys.stdin)["access_token"])')

# Create a dataset
curl -s -X POST $BASE/datasets \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"name":"Q1 sales","description":"First quarter"}'

# List (paginated), get one, delete one
curl -s "$BASE/datasets?limit=10&offset=0" -H "Authorization: Bearer $TOKEN"
curl -s $BASE/datasets/1 -H "Authorization: Bearer $TOKEN"
curl -s -i -X DELETE $BASE/datasets/1 -H "Authorization: Bearer $TOKEN"

# No token: expect 401 with WWW-Authenticate: Bearer
curl -s -i $BASE/datasets
```

**Troubleshooting**

| Symptom | Likely cause | Fix |
|---|---|---|
| App refuses to start: "SECRET_KEY is still the .env.example placeholder" | You copied `.env.example` unchanged | Generate a key as in steps 3 and 4 |
| Validation error: `secret_key` too short | Key under 32 characters | Use `openssl rand -hex 32` (64 chars) |
| Odd values or a missing setting after using `echo "SECRET_KEY=..." >> .env` | The file had no trailing newline, so the new text glued onto the last line (for example `ACCESS_TOKEN_EXPIRE_MINUTES=30SECRET_KEY=...`) | Open `.env`, split the lines; use the `printf '\n...'` append from step 4 |
| `connection refused` / `could not connect to server` | Postgres is not running | `brew services start postgresql@16` (or your version); check with `pg_isready` |
| `database "analytics" does not exist` | `createdb` not run | `createdb analytics` and `createdb analytics_test` |
| `alembic upgrade head` fails with `relation "users" already exists` | Leftover tables in that database (for example from `create_all`) with no `alembic_version` | Drop and recreate the database (`dropdb` then `createdb`) and re-run the upgrade |
| `Refusing to run tests: ... does not end with '_test'` | `TEST_DATABASE_URL` points at a non-test database | Fix the URL; the guard is protecting your data |
| Tests fail on stale schema after changing a model | Leftover tables in `analytics_test` from an aborted run | `dropdb analytics_test && createdb analytics_test` |
| `alembic check` reports new operations | Model changed without a migration | Follow the workflow in 7.4 |

## 11. Glossary

| Term | Meaning |
|---|---|
| ORM | Object-Relational Mapper: maps Python classes to tables so you work with objects, not raw SQL (SQLAlchemy) |
| Engine | SQLAlchemy object that owns the connection pool to one database |
| Session | A unit of work: tracks objects you loaded or added and flushes them in a transaction |
| Transaction | A group of statements that succeed or fail together (atomicity) |
| Commit / rollback | Make the transaction permanent / undo it |
| Migration | A versioned script that evolves the database schema |
| Autogenerate | Alembic comparing models to the DB to draft a migration; always review the result |
| Foreign key | A column that must match a primary key in another table, enforcing referential integrity |
| `ON DELETE CASCADE` | Deleting a parent row automatically deletes its child rows |
| Index | A lookup structure that makes filters and sorts fast, at the cost of slower writes and more space |
| Dependency injection | The framework supplies what a function needs (`Depends`), instead of the function creating it |
| Schema (Pydantic) | A class describing and validating the shape of data entering or leaving the API |
| Service layer | Functions holding business logic, independent of HTTP |
| Hash vs encryption | A hash is one-way (verify only); encryption is reversible with a key |
| Salt | Random data mixed into each password hash so equal passwords differ |
| JWT | JSON Web Token: signed `header.payload.signature` string carrying claims |
| Claim | A field in the JWT payload (`sub`, `iat`, `exp`) |
| Bearer token | A credential sent as `Authorization: Bearer <token>`; whoever holds it is authenticated |
| Authentication vs authorization | Who you are vs what you may do |
| IDOR | Insecure Direct Object Reference: accessing another user's object by guessing its id |
| User enumeration | Learning which accounts exist through differing responses or timings |
| Timing side channel | Leaking secrets through how long an operation takes |
| Idempotent | Repeating the operation has the same effect as doing it once (`DELETE` conceptually; `POST` is not) |
| Pagination | Returning large result sets in slices (`limit`/`offset` here) |
| Fixture | A pytest setup function whose result is injected into tests by parameter name |
| Dependency override | Swapping a dependency (like `get_db`) for another during tests |
| Fail-fast | Detect misconfiguration at startup, not at the first request |
| CI | Continuous Integration: automated checks on every push or PR |

## 12. Self-check

### Interview-style questions

<details>
<summary>1. Why do you hash passwords instead of encrypting them, and why argon2?</summary>

Hashing is one-way, so even a database leak does not reveal passwords, whereas encryption is reversible if the key leaks. Argon2id is deliberately slow and memory-hard, with a per-password salt, making bulk guessing expensive.
</details>

<details>
<summary>2. What is inside a JWT and why can you not trust it without verifying it?</summary>

It is base64url `header.payload.signature`; the payload is readable by anyone. The HMAC signature, made with the server's secret key, proves it was issued by us and not altered, so we must verify it and the `exp` claim on every request.
</details>

<details>
<summary>3. How does this project defend against the JWT "alg=none" attack?</summary>

`jwt.decode` is called with `algorithms=[settings.jwt_algorithm]`, and the setting is typed `Literal["HS256"]`. A token declaring `none` (or any other algorithm) raises a `PyJWTError`, which becomes a 401; `test_unsigned_token_returns_none` covers it.
</details>

<details>
<summary>4. Why does login always run a password verification, even for unknown emails?</summary>

To equalise response time, so an attacker cannot use timing to discover which emails are registered. `authenticate` verifies against `DUMMY_HASH` when the user is missing.
</details>

<details>
<summary>5. Why return 404 instead of 403 for someone else's dataset?</summary>

403 confirms the resource exists, enabling id enumeration. The ownership filter is inside the SQL query, so other users' rows are indistinguishable from missing ones.
</details>

<details>
<summary>6. Where is ownership enforced, and why there?</summary>

In `dataset_service.get_dataset`, as `WHERE id = :id AND owner_id = :owner_id`. Putting it in the query means no code path can forget a post-hoc `if`, which is the classic IDOR bug.
</details>

<details>
<summary>7. What does `get_db` do and why is it a generator?</summary>

It opens a `SessionLocal()` session, yields it to the route, and closes it in `finally`. The generator form lets FastAPI inject the session and guarantee cleanup even when the route raises.
</details>

<details>
<summary>8. Explain `autoflush=False` and `expire_on_commit=False`.</summary>

`autoflush=False` stops queries from silently sending pending changes, making writes explicit. `expire_on_commit=False` keeps loaded attributes usable after commit, avoiding surprise reloads when building the response.
</details>

<details>
<summary>9. Why a naming convention on `MetaData`, and what is `op.f()`?</summary>

It gives every constraint and index a deterministic name, so Alembic can reliably drop, alter and compare them. `op.f()` marks a name as already final so the convention is not applied a second time.
</details>

<details>
<summary>10. Why `alembic check` in CI, and why run `upgrade head` first?</summary>

Tests use `create_all`, so they never run the migration. `upgrade head` proves the migration works on an empty database and `check` proves the models and migrations have not drifted.
</details>

<details>
<summary>11. Why `Numeric(14, 2)` and not `Float` for revenue?</summary>

Floats are binary approximations (0.1 is not exact), which causes rounding errors in sums. Numeric is exact decimal arithmetic suitable for money.
</details>

<details>
<summary>12. Why order by `created_at DESC, id DESC` in the list query?</summary>

`created_at` can tie (it is the transaction time), and tied rows may come back in arbitrary order. The unique `id` tie-breaker makes ordering deterministic so pages never duplicate or skip rows.
</details>

<details>
<summary>13. What are the limits of offset pagination?</summary>

Large offsets force the database to scan and discard rows, so cost grows with page depth, and concurrent inserts shift items between pages. Keyset pagination (`WHERE (created_at, id) < ...`) fixes both.
</details>

<details>
<summary>14. Why do the tests use a real PostgreSQL database and how are they isolated?</summary>

The important behaviour (unique indexes, FKs, cascades, defaults) lives in the database and mocks would not exercise it. A `_test` database with a name guard is built once with `create_all`, and every test starts after `TRUNCATE ... RESTART IDENTITY CASCADE`.
</details>

<details>
<summary>15. What trade-offs does `POST /auth/register` make, and what race does it avoid?</summary>

It returns a clear 409 for duplicate emails at the cost of revealing which emails exist. It avoids a check-then-insert race by inserting and catching `IntegrityError` from the unique index.
</details>

### Hands-on exercises

No new libraries are needed for any of these.

1. **Add `PATCH /datasets/{dataset_id}`.** Add a `DatasetUpdate` schema with optional `name` and `description`, a `dataset_service.update_dataset(db, owner_id, dataset_id, payload)` that reuses `get_dataset` (ownership stays in the query) and uses `payload.model_dump(exclude_unset=True)`, and a route returning `DatasetRead` or the shared 404. Notice that `updated_at` will now actually change (`onupdate=func.now()`). Write tests for success, 404 on another user's dataset, and 422.
2. **Add a nullable column through a migration.** Add `source_url: Mapped[str | None] = mapped_column(String(500))` to `Dataset`, run `alembic revision --autogenerate`, read the generated file, upgrade, run `alembic check`, then practise `downgrade -1` and `upgrade head`. Expose it in `DatasetCreate` and `DatasetRead`.
3. **Add a test for a missing behaviour.** Write `test_register_rejects_password_over_128_chars` (expect 422), and `test_login_missing_password_returns_422`, following the style of `tests/test_auth.py`.
4. **Add a lowercase-email CHECK constraint.** Add `CheckConstraint("email = lower(email)", name="email_lowercase")` to `User.__table_args__`, autogenerate the migration, confirm the constraint is named `ck_users_email_lowercase` by the naming convention, and add a test that inserts a mixed-case email directly through the `db` fixture and expects `IntegrityError`.
5. **Make `/health` check the database.** Add a `GET /health/ready` route that depends on `DbSession`, runs `db.execute(text("select 1"))`, and returns `{"status": "ok"}`; decide what status to return when it fails and write a test for the success path using the existing `client` fixture.
