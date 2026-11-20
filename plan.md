# Intelligent Analytics Platform: 12-Week Project Roadmap

Detailed step-by-step instructions live in [GUIDE.md](GUIDE.md).

## Goal

Build a production-style backend application that allows users to upload datasets, analyse data, and generate ML-powered predictions through APIs.

## Tech stack

| Area | Tools |
|---|---|
| Language and API | Python, FastAPI, Pydantic |
| Tooling | uv (`pyproject.toml`, `uv.lock`), Pytest, GitHub Actions |
| Database | PostgreSQL (Homebrew), SQLAlchemy, Alembic |
| Background work | Redis, Celery |
| Data and ML | Pandas, Scikit-learn, MLflow |
| Packaging | Docker, Docker Compose |

## Pace and learning approach

- Every week follows the same loop: predict, build the smallest thing, break it on purpose, explain it in the learning log, write the test.
- Each week lists a "Learn this week" line. If you cannot explain those concepts aloud, the week is not done.
- Tests are written every week, starting in Week 1. They are not saved for later.
- Do not paste code you cannot explain.

## Progress tracker

Week 1 is in progress.

| Done | Week | Deliverable |
|---|---|---|
| [ ] | Week 1 (in progress) | FastAPI + PostgreSQL setup, first migration, first tests |
| [ ] | Week 2 | Authentication and CRUD APIs |
| [ ] | Week 3 | Database design, pagination, broader tests, minimal CI |
| [ ] | Week 4 | CSV ingestion pipeline (heavy week) |
| [ ] | Week 5 | Analytics APIs |
| [ ] | Week 6 | Redis + Celery background processing (heavy week) |
| [ ] | Week 7 | Docker + caching |
| [ ] | Week 8 | Sales prediction model |
| [ ] | Week 9 | MLflow + model serving |
| [ ] | Week 10 | Deployment and logging |
| [ ] | Week 11 | Testing and documentation |
| [ ] | Week 12 | Final portfolio-ready project |

## Buffer and scope

- Week 4 (CSV ingestion) and Week 6 (Celery) are heavy weeks. They may spill over, so use the buffer.
- If you fall behind, cut MLflow and model-serving extras before you cut tests or docs.
- A polished backend beats an unfinished platform with too many technologies.
- Priorities, in order: a reliable upload-to-analytics backend, background processing, Docker deployment. Treat MLflow and model serving as the final extension.

---

## Phase 1: Backend foundations

### Week 1: Project setup and database integration

**Goal:** A running FastAPI app connected to a Homebrew PostgreSQL database, with a first migration and tests.

**Learn this week:** ASGI and uvicorn, SQLAlchemy sessions, FastAPI dependency injection, migrations versus `create_all`.

**Tasks**

- [ ] Create the GitHub repository.
- [ ] Initialise the project with uv (`pyproject.toml`, `uv.lock`) instead of venv + pip.
- [ ] Set up the FastAPI application.
- [ ] Install PostgreSQL with Homebrew (no Docker for Postgres yet) and configure the connection through `.env`.
- [ ] Set up SQLAlchemy and a `get_db` dependency.
- [ ] Create the initial `Dataset` model.
- [ ] Set up Alembic and create the first migration.
- [ ] Implement the health-check endpoint.
- [ ] Add Pydantic request and response schemas.
- [ ] Write pytest tests: a `/health` test and a dataset-create test.

**APIs**

Datasets are not authenticated yet. Ownership arrives in Week 2.

```text
GET  /health
POST /datasets
GET  /datasets
GET  /datasets/{dataset_id}
```

**Day-by-day**

| Day | Focus |
|---|---|
| 1 | Skeleton, uv, FastAPI, `/health`, first pytest |
| 2 | Homebrew Postgres, `.env` config, DB connection |
| 3 | SQLAlchemy `Dataset` model, sessions, `get_db` dependency |
| 4 | Alembic setup and first migration |
| 5 | Pydantic schemas, `POST /datasets` and `GET /datasets` |
| 6 | Tests with a test DB, `GET /datasets/{id}` |
| 7 | README architecture section and learning log |

**Deliverable:** Running FastAPI application connected to PostgreSQL, with an Alembic-managed `datasets` table and passing tests.

### Week 2: Authentication and CRUD

**Goal:** Users can register, log in, and manage only their own datasets.

**Learn this week:** Password hashing, JWT structure and expiry, FastAPI auth dependencies, 401 versus 403.

**Tasks**

- [ ] Implement user registration and login.
- [ ] Hash passwords.
- [ ] Implement JWT authentication.
- [ ] Add authentication dependencies in FastAPI.
- [ ] Add user-specific dataset access (dataset ownership).
- [ ] Implement CRUD operations.
- [ ] Add proper HTTP status codes and error handling.
- [ ] Write tests for registration, login and ownership.

**APIs**

```text
POST   /auth/register
POST   /auth/login
GET    /users/me
POST   /datasets
GET    /datasets
GET    /datasets/{id}
DELETE /datasets/{id}
```

**Deliverable:** Authenticated backend where users can manage their own datasets.

### Week 3: Database design and testing

**Goal:** A well-structured database layer with migrations, broader tests and a minimal CI pipeline.

**Learn this week:** Schema design and relationships, transactions, indexes, pagination strategies.

**Tasks**

- [ ] Design database relationships.
- [ ] Implement the full set of SQLAlchemy models.
- [ ] Extend Alembic migrations for the new tables.
- [ ] Add foreign keys and indexes.
- [ ] Implement database transactions.
- [ ] Add pagination.
- [ ] Broaden the unit and integration tests with Pytest.
- [ ] Add a minimal GitHub Actions workflow (lint + pytest). Full CI polish stays in Week 11.

**Initial database schema**

| Table | Purpose |
|---|---|
| `users` | User accounts |
| `datasets` | Dataset metadata |
| `sales_records` | Imported sales data |
| `processing_jobs` | Processing status |

**Deliverable:** Well-structured database layer with migrations, tests and a minimal CI workflow.

---

## Phase 2: Data ingestion and backend engineering

### Week 4: CSV upload and data processing

First major milestone. Heavy week: may spill over, use the buffer.

**Goal:** A complete CSV upload, validation and PostgreSQL storage pipeline.

**Learn this week:** File upload handling, validation layers, Pandas parsing and dtypes, idempotency and duplicates.

**Tasks**

- [ ] Implement CSV file upload.
- [ ] Validate file format and size.
- [ ] Validate required columns.
- [ ] Detect invalid rows and data types.
- [ ] Store uploaded files.
- [ ] Parse CSV using Pandas.
- [ ] Insert valid records into PostgreSQL.
- [ ] Handle duplicate records and malformed data.
- [ ] Write tests for valid and invalid uploads.

**Sample CSV**

The CSV schema is used consistently from the start: `order_id`, `product`, `revenue`, `customer_id`, `order_date`, `region`. The date column is needed by Weeks 5 and 8.

| order_id | product | revenue | customer_id | order_date | region |
|---|---|---|---|---|---|
| 101 | Laptop | 60000 | C001 | 2025-01-05 | North |
| 102 | Phone | 25000 | C002 | 2025-01-06 | South |
| 103 | Tablet | 18000 | C003 | 2025-01-07 | West |

As a file:

```csv
order_id,product,revenue,customer_id,order_date,region
101,Laptop,60000,C001,2025-01-05,North
102,Phone,25000,C002,2025-01-06,South
103,Tablet,18000,C003,2025-01-07,West
```

**APIs**

```text
POST /datasets/upload
GET  /datasets/{id}/status
GET  /datasets/{id}/records
```

**Deliverable:** Complete CSV upload, validation and PostgreSQL storage pipeline.

### Week 5: Analytics APIs

**Goal:** Users can upload datasets and retrieve meaningful analytics through APIs.

**Learn this week:** SQL aggregation (`GROUP BY`, date truncation), SQL versus Pandas trade-offs, query filtering and sorting.

**Tasks**

- [ ] Implement analytical operations using SQL and Pandas where appropriate.
- [ ] Total revenue.
- [ ] Average order value.
- [ ] Sales by region.
- [ ] Top-selling products.
- [ ] Daily and monthly revenue.
- [ ] Date-based filtering.
- [ ] Pagination and sorting.
- [ ] Write tests with a small known dataset and hand-computed expected values.

**APIs**

```text
GET /datasets/{id}/summary
GET /datasets/{id}/revenue
GET /datasets/{id}/top-products
GET /datasets/{id}/sales-by-region
```

**Deliverable:** Users can upload datasets and retrieve meaningful analytics through APIs.

### Week 6: Background processing with Celery

Heavy week: may spill over, use the buffer.

**Goal:** Large dataset uploads are processed asynchronously with trackable job status.

**Learn this week:** Message brokers and queues, Celery workers and tasks, idempotent retries, job state machines.

**Tasks**

- [ ] Introduce Redis.
- [ ] Set up Celery workers.
- [ ] Move large CSV processing out of the API request lifecycle.
- [ ] Implement background jobs.
- [ ] Track job status.
- [ ] Add retry handling.
- [ ] Handle worker failures.
- [ ] Write tests for job status transitions and failures.

**Processing flow**

```mermaid
flowchart TD
    A[CSV upload API] --> B[Redis queue]
    B --> C[Celery worker]
    C --> D[Validate -> Process -> Store]
    D --> E[PostgreSQL + Job status]
```

**APIs**

```text
POST /datasets/upload
GET  /jobs/{job_id}
```

**Deliverable:** Large dataset uploads can be processed asynchronously.

### Week 7: Redis caching and Docker

**Goal:** The whole application runs locally through Docker Compose, with Redis caching on analytics.

**Learn this week:** Cache keys, TTL and invalidation, Dockerfile layers, Compose networking and volumes.

**Tasks**

- [ ] Cache frequently requested analytics.
- [ ] Implement cache expiration.
- [ ] Invalidate the cache when datasets change.
- [ ] Write a Dockerfile for FastAPI.
- [ ] Create the Docker Compose configuration.
- [ ] Containerize PostgreSQL, Redis and Celery (Postgres moves from Homebrew to Docker here).
- [ ] Configure persistent database volumes.
- [ ] Add environment-based configuration.
- [ ] Write tests for cache hits and invalidation.

**Target command**

```bash
docker compose up --build
```

**Deliverable:** Entire application can run locally through Docker Compose, with Redis caching.

---

## Phase 3: ML engineering and MLOps

### Week 8: ML model development

ML integration begins.

**Goal:** A trained model that predicts daily sales from processed data, judged against a naive baseline.

**Learn this week:** Feature engineering for time series, time-based train/test splits, data leakage, MAE and RMSE.

**ML problem:** Predict daily sales using historical sales and date-related features.

**Tasks**

- [ ] Prepare the sales dataset for ML (aggregate to daily revenue).
- [ ] Build a naive baseline (for example yesterday's value or the same day last week) and record its MAE and RMSE.
- [ ] Perform feature engineering.
- [ ] Create training and testing datasets with a time-based split, not a random split.
- [ ] Check for data leakage: no feature may use information from the future relative to the prediction date.
- [ ] Train a baseline regression model.
- [ ] Evaluate using MAE and RMSE, and compare against the naive baseline.
- [ ] Save trained model artifacts.
- [ ] Create separate training and prediction modules.
- [ ] Write tests for preprocessing and prediction shape.
- [ ] Optional stretch goal: anomaly detection on daily revenue.

**Suggested structure**

```text
ml/
├── preprocessing.py
├── train.py
├── predict.py
└── model.py
```

**Deliverable:** A trained model that can predict sales using processed data and beats (or honestly reports against) a naive baseline.

### Week 9: MLflow and model serving

**Goal:** FastAPI serves predictions from a tracked ML model.

**Learn this week:** Experiment tracking, model registry and versioning, loading models for inference, separating ML logic from routing.

**Tasks**

- [ ] Integrate MLflow.
- [ ] Track model parameters.
- [ ] Log evaluation metrics.
- [ ] Store model artifacts.
- [ ] Understand model registry and versioning.
- [ ] Load models for inference.
- [ ] Separate ML logic from API routing.
- [ ] Write tests for the prediction endpoint.

**APIs**

```text
POST /datasets/{id}/predict
GET  /models
GET  /models/{model_id}
```

**Deliverable:** FastAPI can serve predictions from a tracked ML model.

### Week 10: Production deployment and monitoring

**Goal:** A deployed analytics platform with ML inference and experiment tracking.

**Learn this week:** Structured logging, health checks versus readiness, deployment environments and secrets, failure handling for model loading.

**Tasks**

- [ ] Choose a deployment target early (for example Render, Fly.io or a VPS).
- [ ] Add prediction API tests.
- [ ] Handle model loading failures.
- [ ] Add model version selection.
- [ ] Log predictions.
- [ ] Validate inference inputs.
- [ ] Add structured application logging.
- [ ] Configure health checks.
- [ ] Deploy the Dockerized application.
- [ ] Document the ML training and inference pipeline.

**Deliverable:** Deployed analytics platform with ML inference and experiment tracking.

---

## Phase 4: Production polish

### Week 11: Testing, reliability and documentation

**Goal:** A well-tested and documented backend project, with CI polished beyond the Week 3 minimum.

**Learn this week:** Test pyramid and coverage, authorization testing, query plans and indexes, documenting design trade-offs.

**Tasks**

- [ ] Improve unit and integration test coverage.
- [ ] Test authentication and authorization.
- [ ] Test invalid CSV uploads.
- [ ] Test background job failures.
- [ ] Test cache invalidation.
- [ ] Test prediction endpoints.
- [ ] Polish the GitHub Actions CI workflow (started in Week 3).
- [ ] Review database indexes and slow queries.
- [ ] Document architecture and database schema.

**Documentation to create**

- [ ] Architecture diagram.
- [ ] Database ER diagram.
- [ ] API documentation.
- [ ] Local setup guide.
- [ ] Deployment guide.
- [ ] Design decisions and trade-offs.

**Deliverable:** A well-tested and documented backend project.

### Week 12: Final polish and portfolio presentation

**Goal:** A complete GitHub portfolio project.

**Learn this week:** Explaining design trade-offs, API design review, telling the project story for interviews.

**Tasks**

- [ ] Fix outstanding bugs.
- [ ] Review API design.
- [ ] Verify the Docker Compose setup from scratch.
- [ ] Ensure automated tests pass.
- [ ] Finalize the README.
- [ ] Add screenshots of API documentation and analytics results.
- [ ] Record a short project demo.
- [ ] Document limitations and future improvements.
- [ ] Make the repository publicly presentable.

**Deliverable:** A complete GitHub portfolio project that you can confidently explain in backend and data/ML engineering interviews.

---

## Dashboard mapping (optional)

Two dashboard mockup ideas map onto the Week 5 APIs (full paths are `/datasets/{id}/...`):

| Dashboard element | API |
|---|---|
| KPI cards | `GET /summary` |
| Revenue trend (monthly or daily) | `GET /revenue` |
| Revenue by region | `GET /sales-by-region` |
| Best-selling products table | `GET /top-products` |

Conversion rate, channel breakdown and year-over-year comparison need extra data that the CSV schema does not contain, so they are out of scope. A small Streamlit or React dashboard is an optional extension after Week 12.

## Final project structure

The repository should gradually evolve towards this structure:

```text
intelligent-analytics/
│
├── app/
│   ├── api/
│   │   ├── auth.py
│   │   ├── datasets.py
│   │   ├── analytics.py
│   │   └── predictions.py
│   │
│   ├── core/
│   │   ├── config.py
│   │   └── security.py
│   │
│   ├── models/
│   ├── schemas/
│   ├── services/
│   ├── database.py
│   └── main.py
│
├── workers/
│   └── tasks.py
│
├── ml/
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict.py
│   └── model.py
│
├── migrations/
├── tests/
├── .github/
│   └── workflows/
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── uv.lock
└── README.md
```

## Final milestone checklist

- [ ] Week 1: FastAPI + PostgreSQL setup
- [ ] Week 2: Authentication and CRUD APIs
- [ ] Week 3: Database design, migrations and tests
- [ ] Week 4: CSV ingestion pipeline
- [ ] Week 5: Analytics APIs
- [ ] Week 6: Redis + Celery background processing
- [ ] Week 7: Docker + caching
- [ ] Week 8: Sales prediction model
- [ ] Week 9: MLflow + model serving
- [ ] Week 10: Deployment and logging
- [ ] Week 11: Testing and documentation
- [ ] Week 12: Final portfolio-ready project
