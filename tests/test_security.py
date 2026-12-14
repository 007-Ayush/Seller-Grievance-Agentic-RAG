from datetime import UTC, datetime, timedelta

import jwt

from app.core.config import settings
from app.core.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)


def test_hash_is_not_the_plain_password() -> None:
    hashed = hash_password("s3cret-pass")

    assert hashed != "s3cret-pass"


def test_hashing_twice_gives_different_hashes() -> None:
    assert hash_password("s3cret-pass") != hash_password("s3cret-pass")


def test_verify_password_accepts_correct_password() -> None:
    assert verify_password("s3cret-pass", hash_password("s3cret-pass")) is True


def test_verify_password_rejects_wrong_password() -> None:
    assert verify_password("wrong-pass", hash_password("s3cret-pass")) is False


def test_token_round_trip_returns_subject() -> None:
    token = create_access_token("42")

    assert decode_access_token(token) == "42"


def test_token_contains_expected_claims() -> None:
    token = create_access_token("42", timedelta(minutes=5))

    claims = jwt.decode(token, settings.secret_key, algorithms=[settings.jwt_algorithm])

    assert claims["sub"] == "42"
    assert claims["exp"] - claims["iat"] == 300


def test_expired_token_returns_none() -> None:
    token = create_access_token("42", timedelta(seconds=-1))

    assert decode_access_token(token) is None


def test_garbage_token_returns_none() -> None:
    assert decode_access_token("not-a-jwt") is None
    assert decode_access_token("") is None


def test_token_signed_with_another_key_returns_none() -> None:
    forged = jwt.encode(
        {"sub": "42", "exp": datetime.now(UTC) + timedelta(minutes=5)},
        "x" * 40,
        algorithm=settings.jwt_algorithm,
    )

    assert decode_access_token(forged) is None


def test_tampered_payload_returns_none() -> None:
    # The payload of one token glued onto the signature of another must fail verification.
    header_1, _payload_1, signature_1 = create_access_token("1").split(".")
    _header_2, payload_2, _signature_2 = create_access_token("2").split(".")

    tampered = f"{header_1}.{payload_2}.{signature_1}"

    assert decode_access_token(tampered) is None


def test_unsigned_token_returns_none() -> None:
    unsigned = jwt.encode(
        {"sub": "42", "exp": datetime.now(UTC) + timedelta(minutes=5)}, None, algorithm="none"
    )

    assert decode_access_token(unsigned) is None
