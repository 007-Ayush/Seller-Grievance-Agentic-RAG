# Intelligent Analytics Platform

An end-to-end backend application where users upload datasets, analyse their data, and get insights and ML-powered predictions through APIs. It is a lightweight, simplified take on an analytics platform, think a small Mixpanel-style service with ML predictions.

**Status: planning - Week 1 in progress (learning project).** Nothing described below is built yet. Everything is planned.

## What problem does it solve?

Imagine a business uploads its sales CSV with these columns:

`Order ID`, `Product`, `Revenue`, `Customer ID`, `Order date`, `Region`

The platform processes the file and answers questions through APIs:

- What was the total revenue last month?
- Which product generated the most revenue?
- Which region has the highest sales?
- Can we predict next month's sales?
- Are there unusual drops or spikes in revenue?

## Planned features

| Feature | Description | Status |
|---|---|---|
| User management | Registration, login and authentication | Planned |
| Dataset upload | Upload CSV files through APIs | Planned |
| Data storage | Store dataset metadata and processed records in PostgreSQL | Planned |
| Analytics | Generate aggregations, summaries and statistics | Planned |
| Query APIs | Filter and retrieve dataset information | Planned |
| ML predictions | Predict future values using trained ML models | Planned |
| Background processing | Process large CSV files asynchronously | Planned |
| Caching | Cache frequently requested analytics | Planned |
| Model tracking | Track model versions and experiments | Planned |

## Architecture (planned)

A client talks to a FastAPI service that exposes REST endpoints for auth, datasets, analytics and predictions. FastAPI stores users, dataset metadata, processed records and model metadata in PostgreSQL. Heavy work (CSV processing, model training and inference) is handed to a background worker through a task queue. Redis serves as a cache for frequent analytics queries and as the queue broker. The ML layer covers forecasting and anomaly detection, with model and experiment tracking.

```mermaid
flowchart LR
    Client --> API["FastAPI (REST API)<br/>auth, datasets, analytics, predictions"]
    API --> DB[("PostgreSQL<br/>users, dataset metadata,<br/>records, model metadata")]
    API --> Cache[("Redis<br/>cache + queue broker")]
    API -- enqueue task --> Queue["Task queue"]
    Queue --> Worker["Background worker<br/>CSV processing,<br/>training / inference"]
    Worker --> DB
    Worker --> ML["ML layer<br/>forecasting + anomaly detection"]
    ML --> Tracking["Model / experiment tracking"]
```

### Proposed stack

> Proposed stack - may change as the project evolves.

| Area | Choice |
|---|---|
| API | FastAPI |
| Database | PostgreSQL |
| ORM and migrations | SQLAlchemy + Alembic |
| Cache | Redis |
| Task queue | Celery or similar |
| Analytics | pandas / DuckDB |
| Models | scikit-learn / statsmodels |
| Tracking | MLflow-style experiment tracking |
| Packaging | Docker Compose |
| Testing | pytest |

*To be refined: the full architecture explanation is a Week 1 deliverable.*

## Roadmap

### Week 1 deliverables

- [ ] 1. Create a GitHub repository
- [ ] 2. Set up a Python virtual environment
- [ ] 3. Create a basic FastAPI application
- [ ] 4. Connect FastAPI to PostgreSQL
- [ ] 5. Create a `datasets` table
- [ ] 6. Implement `GET /health` and `POST /datasets`
- [ ] 7. Write a README explaining the architecture

### Later weeks (tentative)

Order and scope may change.

- CSV upload and validation
- Background processing
- Analytics endpoints
- Caching
- Forecasting and anomaly detection, with backtesting against a naive baseline
- Model and experiment tracking
- Auth hardening
- Docker and CI
- Deployment

## Learning goals

- **Backend fundamentals:** REST design, authentication, database schema and migrations, async jobs, caching, testing.
- **Data science practice:** exploratory data analysis, time-series forecasting, anomaly detection, honest evaluation with baselines and time-based splits, experiment tracking.
- **Engineering habits:** configuration via environment variables, tests, documentation.

## Project structure (planned)

This is a suggestion, not a commitment. None of it exists yet.

```text
intelligent-analytics-platform/
├── app/
│   ├── main.py
│   ├── db.py
│   ├── models.py
│   ├── schemas.py
│   └── routers/
├── migrations/
├── tests/
├── docker-compose.yml
└── README.md
```

## Getting started

Getting started (coming in Week 1): setup instructions will be added as Week 1 progresses (virtual environment, PostgreSQL, running the API).

## License / notes

Personal learning project. Sample data will come from public datasets, and no private data will be stored in this repo.
