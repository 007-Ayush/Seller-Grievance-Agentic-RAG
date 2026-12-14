from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, status

from app.api.deps import CurrentUser, DbSession, PaginationParams
from app.schemas.common import Page
from app.schemas.dataset import DatasetCreate, DatasetRead
from app.services import dataset_service

router = APIRouter(prefix="/datasets", tags=["datasets"])

# Bounded to the INTEGER column range so huge ids are a 422, not a database error (500).
DatasetId = Annotated[int, Path(ge=1, le=2_147_483_647)]


def _not_found() -> HTTPException:
    # Same response for "missing" and "someone else's": never reveal existence.
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found")


@router.post("", response_model=DatasetRead, status_code=status.HTTP_201_CREATED)
def create_dataset(payload: DatasetCreate, db: DbSession, user: CurrentUser):
    return dataset_service.create_dataset(db, user, payload)


@router.get("", response_model=Page[DatasetRead])
def list_datasets(db: DbSession, user: CurrentUser, page: PaginationParams):
    items, total = dataset_service.list_datasets(db, user.id, page.limit, page.offset)
    return Page[DatasetRead](
        items=[DatasetRead.model_validate(item) for item in items],
        total=total,
        limit=page.limit,
        offset=page.offset,
    )


@router.get("/{dataset_id}", response_model=DatasetRead)
def get_dataset(dataset_id: DatasetId, db: DbSession, user: CurrentUser):
    dataset = dataset_service.get_dataset(db, user.id, dataset_id)
    if dataset is None:
        raise _not_found()
    return dataset


@router.delete("/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_dataset(dataset_id: DatasetId, db: DbSession, user: CurrentUser) -> None:
    if not dataset_service.delete_dataset(db, user.id, dataset_id):
        raise _not_found()
