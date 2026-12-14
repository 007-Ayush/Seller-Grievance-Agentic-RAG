from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database import commit_or_rollback
from app.models import Dataset, User
from app.schemas.dataset import DatasetCreate


def create_dataset(db: Session, owner: User, payload: DatasetCreate) -> Dataset:
    dataset = Dataset(owner_id=owner.id, name=payload.name, description=payload.description)
    db.add(dataset)
    commit_or_rollback(db)
    db.refresh(dataset)
    return dataset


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


def get_dataset(db: Session, owner_id: int, dataset_id: int) -> Dataset | None:
    # Filtering on owner_id here is the ownership check: another user's dataset
    # is indistinguishable from a missing one.
    stmt = select(Dataset).where(Dataset.id == dataset_id, Dataset.owner_id == owner_id)
    return db.scalar(stmt)


def delete_dataset(db: Session, owner_id: int, dataset_id: int) -> bool:
    dataset = get_dataset(db, owner_id, dataset_id)
    if dataset is None:
        return False
    db.delete(dataset)
    commit_or_rollback(db)
    return True
