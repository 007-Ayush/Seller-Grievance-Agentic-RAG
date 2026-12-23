from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING

from sqlalchemy import DateTime, ForeignKey, Index, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

if TYPE_CHECKING:
    from app.models.processing_job import ProcessingJob
    from app.models.sales_record import SalesRecord
    from app.models.user import User


class DatasetStatus(StrEnum):
    created = "created"
    uploaded = "uploaded"
    processing = "processing"
    ready = "ready"
    failed = "failed"


class Dataset(Base):
    __tablename__ = "datasets"
    __table_args__ = (Index("ix_datasets_owner_id_created_at", "owner_id", "created_at"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    owner_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(255))
    description: Mapped[str | None] = mapped_column(Text)
    original_filename: Mapped[str | None] = mapped_column(String(255))
    # Plain string column (not a PG enum type) so adding a status needs no migration.
    status: Mapped[str] = mapped_column(
        String(20),
        default=DatasetStatus.created.value,
        server_default=DatasetStatus.created.value,
    )
    row_count: Mapped[int | None]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    owner: Mapped["User"] = relationship(back_populates="datasets")
    sales_records: Mapped[list["SalesRecord"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan", passive_deletes=True
    )
    processing_jobs: Mapped[list["ProcessingJob"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan", passive_deletes=True
    )
