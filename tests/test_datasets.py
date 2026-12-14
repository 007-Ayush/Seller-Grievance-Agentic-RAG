import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Dataset
from tests.support import Account

Headers = dict[str, str]


def _create(client: TestClient, headers: Headers, name: str = "Sales", **extra: object):
    return client.post("/datasets", json={"name": name, **extra}, headers=headers)


def _create_id(client: TestClient, headers: Headers, name: str = "Sales") -> int:
    response = _create(client, headers, name)
    assert response.status_code == 201, response.text
    return response.json()["id"]


# --- authentication required -------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "url", "payload"),
    [
        ("POST", "/datasets", {"name": "Sales"}),
        ("GET", "/datasets", None),
        ("GET", "/datasets/1", None),
        ("DELETE", "/datasets/1", None),
    ],
)
def test_dataset_routes_require_authentication(
    client: TestClient, method: str, url: str, payload: dict | None
) -> None:
    response = client.request(method, url, json=payload)

    assert response.status_code == 401


# --- create ------------------------------------------------------------------------------


def test_create_dataset_returns_201_with_defaults(client: TestClient, headers: Headers) -> None:
    response = _create(client, headers, "Q1 sales", description="First quarter")

    assert response.status_code == 201
    body = response.json()
    assert body["name"] == "Q1 sales"
    assert body["description"] == "First quarter"
    assert body["status"] == "created"
    assert body["row_count"] is None
    assert body["original_filename"] is None
    assert isinstance(body["id"], int)
    assert body["created_at"]
    assert body["updated_at"]


def test_create_dataset_does_not_leak_owner(client: TestClient, headers: Headers) -> None:
    body = _create(client, headers).json()

    assert "owner_id" not in body
    assert "owner" not in body


def test_create_dataset_is_owned_by_the_caller(
    client: TestClient, db: Session, user: Account, headers: Headers
) -> None:
    dataset_id = _create_id(client, headers)

    dataset = db.get(Dataset, dataset_id)

    assert dataset is not None
    assert dataset.owner_id == user.user.id


def test_create_dataset_strips_whitespace_from_name(client: TestClient, headers: Headers) -> None:
    response = _create(client, headers, "  Sales  ")

    assert response.status_code == 201
    assert response.json()["name"] == "Sales"


@pytest.mark.parametrize("name", ["", "   ", "x" * 256])
def test_create_dataset_rejects_invalid_name(
    client: TestClient, headers: Headers, name: str
) -> None:
    response = _create(client, headers, name)

    assert response.status_code == 422


def test_create_dataset_rejects_missing_name(client: TestClient, headers: Headers) -> None:
    response = client.post("/datasets", json={"description": "no name"}, headers=headers)

    assert response.status_code == 422


def test_create_dataset_accepts_description_at_max_length(
    client: TestClient, headers: Headers
) -> None:
    response = _create(client, headers, description="x" * 5000)

    assert response.status_code == 201


def test_create_dataset_rejects_description_over_max_length(
    client: TestClient, headers: Headers
) -> None:
    response = _create(client, headers, description="x" * 5001)

    assert response.status_code == 422


# --- list and pagination -----------------------------------------------------------------


def test_list_returns_only_my_datasets_with_correct_total(
    client: TestClient, headers: Headers, other_headers: Headers
) -> None:
    for name in ("a", "b", "c"):
        _create(client, headers, name)
    for name in ("x", "y"):
        _create(client, other_headers, name)

    response = client.get("/datasets", headers=headers)

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 3
    assert {item["name"] for item in body["items"]} == {"a", "b", "c"}
    assert body["limit"] == 20
    assert body["offset"] == 0


def test_list_is_empty_for_new_user(client: TestClient, headers: Headers) -> None:
    body = client.get("/datasets", headers=headers).json()

    assert body == {"items": [], "total": 0, "limit": 20, "offset": 0}


def test_list_orders_newest_first(client: TestClient, headers: Headers) -> None:
    for name in ("first", "second", "third"):
        _create(client, headers, name)

    names = [item["name"] for item in client.get("/datasets", headers=headers).json()["items"]]

    assert names == ["third", "second", "first"]


def test_list_pagination_slices_with_limit_and_offset(client: TestClient, headers: Headers) -> None:
    for name in ("d1", "d2", "d3", "d4", "d5"):
        _create(client, headers, name)

    page_1 = client.get("/datasets", params={"limit": 2, "offset": 0}, headers=headers).json()
    page_2 = client.get("/datasets", params={"limit": 2, "offset": 2}, headers=headers).json()
    page_3 = client.get("/datasets", params={"limit": 2, "offset": 4}, headers=headers).json()

    assert [i["name"] for i in page_1["items"]] == ["d5", "d4"]
    assert [i["name"] for i in page_2["items"]] == ["d3", "d2"]
    assert [i["name"] for i in page_3["items"]] == ["d1"]
    assert page_1["total"] == page_2["total"] == page_3["total"] == 5
    assert page_2["limit"] == 2
    assert page_2["offset"] == 2


def test_list_offset_past_the_end_returns_no_items_but_total(
    client: TestClient, headers: Headers
) -> None:
    _create(client, headers)

    body = client.get("/datasets", params={"offset": 10}, headers=headers).json()

    assert body["items"] == []
    assert body["total"] == 1


@pytest.mark.parametrize(
    "params",
    [{"limit": 101}, {"limit": 0}, {"offset": -1}],
)
def test_list_rejects_invalid_pagination(
    client: TestClient, headers: Headers, params: dict[str, int]
) -> None:
    response = client.get("/datasets", params=params, headers=headers)

    assert response.status_code == 422


# --- get ---------------------------------------------------------------------------------


def test_get_own_dataset_returns_200(client: TestClient, headers: Headers) -> None:
    dataset_id = _create_id(client, headers, "Mine")

    response = client.get(f"/datasets/{dataset_id}", headers=headers)

    assert response.status_code == 200
    assert response.json()["name"] == "Mine"


def test_get_other_users_dataset_returns_404(
    client: TestClient, headers: Headers, other_headers: Headers
) -> None:
    dataset_id = _create_id(client, other_headers)

    response = client.get(f"/datasets/{dataset_id}", headers=headers)

    assert response.status_code == 404
    assert response.json() == {"detail": "Dataset not found"}


def test_get_missing_dataset_returns_404(client: TestClient, headers: Headers) -> None:
    response = client.get("/datasets/999999", headers=headers)

    assert response.status_code == 404
    assert response.json() == {"detail": "Dataset not found"}


# --- path id bounds ----------------------------------------------------------------------


@pytest.mark.parametrize("method", ["GET", "DELETE"])
@pytest.mark.parametrize("dataset_id", [0, 99999999999])
def test_out_of_range_dataset_id_returns_422(
    client: TestClient, headers: Headers, method: str, dataset_id: int
) -> None:
    response = client.request(method, f"/datasets/{dataset_id}", headers=headers)

    assert response.status_code == 422


# --- delete ------------------------------------------------------------------------------


def test_delete_own_dataset_returns_204_then_get_is_404(
    client: TestClient, headers: Headers
) -> None:
    dataset_id = _create_id(client, headers)

    delete_response = client.delete(f"/datasets/{dataset_id}", headers=headers)
    get_response = client.get(f"/datasets/{dataset_id}", headers=headers)

    assert delete_response.status_code == 204
    assert delete_response.content == b""
    assert get_response.status_code == 404


def test_delete_missing_dataset_returns_404(client: TestClient, headers: Headers) -> None:
    response = client.delete("/datasets/999999", headers=headers)

    assert response.status_code == 404


def test_delete_other_users_dataset_returns_404_and_keeps_it(
    client: TestClient, headers: Headers, other_headers: Headers
) -> None:
    dataset_id = _create_id(client, other_headers, "Bob's")

    response = client.delete(f"/datasets/{dataset_id}", headers=headers)
    still_there = client.get(f"/datasets/{dataset_id}", headers=other_headers)

    assert response.status_code == 404
    assert still_there.status_code == 200
    assert still_there.json()["name"] == "Bob's"


def test_deleting_one_users_dataset_does_not_affect_another_users(
    client: TestClient, headers: Headers, other_headers: Headers
) -> None:
    mine = _create_id(client, headers, "Mine")
    theirs = _create_id(client, other_headers, "Theirs")

    client.delete(f"/datasets/{mine}", headers=headers)

    assert client.get(f"/datasets/{theirs}", headers=other_headers).status_code == 200
    assert client.get("/datasets", headers=other_headers).json()["total"] == 1


def test_deleting_a_user_cascades_to_their_datasets(
    client: TestClient, db: Session, user: Account, headers: Headers
) -> None:
    _create_id(client, headers)
    _create_id(client, headers)

    db.delete(user.user)
    db.commit()

    remaining = db.scalar(select(func.count()).select_from(Dataset))
    assert remaining == 0
