from pydantic import BaseModel


class Page[T](BaseModel):
    """Generic paginated response envelope."""

    items: list[T]
    total: int
    limit: int
    offset: int
