from dataclasses import dataclass

from app.models import User


@dataclass(frozen=True)
class Account:
    """A persisted user plus the plain password (the DB only stores the hash)."""

    user: User
    password: str

    @property
    def email(self) -> str:
        return self.user.email
