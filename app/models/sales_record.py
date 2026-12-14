from datetime import date
from decimal import Decimal
from typing import TYPE_CHECKING

from sqlalchemy import BigInteger, ForeignKey, Index, Numeric, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

if TYPE_CHECKING:
    from app.models.dataset import Dataset


class SalesRecord(Base):
    __tablename__ = "sales_records"
    # dataset_id is indexed by the unique constraint and every composite index below
    # (it is their leading column), so a separate single-column index would be redundant.
    __table_args__ = (
        UniqueConstraint("dataset_id", "order_id", name="uq_sales_records_dataset_id_order_id"),
        Index("ix_sales_records_dataset_id_order_date", "dataset_id", "order_date"),
        Index("ix_sales_records_dataset_id_region", "dataset_id", "region"),
        Index("ix_sales_records_dataset_id_product", "dataset_id", "product"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"))
    order_id: Mapped[str] = mapped_column(String(100))
    product: Mapped[str] = mapped_column(String(255))
    revenue: Mapped[Decimal] = mapped_column(Numeric(14, 2))
    customer_id: Mapped[str | None] = mapped_column(String(100))
    order_date: Mapped[date]
    region: Mapped[str] = mapped_column(String(100))

    dataset: Mapped["Dataset"] = relationship(back_populates="sales_records")
