from fastapi import FastAPI

from app.api import auth, datasets, users

app = FastAPI(title="Seller Grievance Agentic RAG API")

app.include_router(auth.router)
app.include_router(users.router)
app.include_router(datasets.router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
