from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DatasetCreate(BaseModel):
    # strip_whitespace runs before min_length, so "   " is rejected as empty.
    name: str = Field(min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=5000)

    model_config = ConfigDict(str_strip_whitespace=True)


class DatasetRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    description: str | None
    original_filename: str | None
    status: str
    row_count: int | None
    created_at: datetime
    updated_at: datetime
