from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str
    test_database_url: str = "postgresql+psycopg://localhost/analytics_test"
    secret_key: str = Field(min_length=32)
    jwt_algorithm: Literal["HS256"] = "HS256"
    access_token_expire_minutes: int = 30

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @field_validator("secret_key")
    @classmethod
    def _reject_example_placeholder(cls, value: str) -> str:
        if value.startswith("change-me"):
            raise ValueError(
                "SECRET_KEY is still the .env.example placeholder; "
                "generate one with: openssl rand -hex 32"
            )
        return value


settings = Settings()
