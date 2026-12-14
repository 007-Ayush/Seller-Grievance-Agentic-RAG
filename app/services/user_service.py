from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.security import DUMMY_HASH, hash_password, verify_password
from app.database import commit_or_rollback
from app.models import User


class EmailAlreadyRegistered(Exception):
    """Raised when registering an email that already exists."""


def normalize_email(email: str) -> str:
    return email.strip().lower()


def get_by_email(db: Session, email: str) -> User | None:
    return db.scalar(select(User).where(User.email == normalize_email(email)))


def get_by_id(db: Session, user_id: int) -> User | None:
    return db.get(User, user_id)


def create_user(db: Session, email: str, password: str) -> User:
    user = User(email=normalize_email(email), hashed_password=hash_password(password))
    db.add(user)
    try:
        commit_or_rollback(db)
    except IntegrityError:
        raise EmailAlreadyRegistered(email) from None
    db.refresh(user)
    return user


def authenticate(db: Session, email: str, password: str) -> User | None:
    user = get_by_email(db, email)
    # Always run exactly one password verification, even for unknown emails,
    # so response time does not reveal whether an account exists.
    password_ok = verify_password(password, user.hashed_password if user else DUMMY_HASH)
    if user is None or not password_ok or not user.is_active:
        return None
    return user
