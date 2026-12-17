from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND = Path(__file__).resolve().parents[2]

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class Settings(BaseSettings):
    # Deliberately never load the legacy, tracked .env file.
    model_config = SettingsConfigDict(
        env_prefix="KINVOICE_", env_file=BACKEND / ".env.local", extra="ignore", hide_input_in_errors=True
    )
    mode: Literal["disabled", "demo", "offline", "local", "remote"] = "disabled"
    auth_db: Path = BACKEND / "data" / "ccare_auth.db"
    api_key: str = Field(default="", repr=False)
    api_base: str = ""
    model: str = ""
    provider_label: str = ""
    provider_privacy_url: str = ""
    provider_kind: Literal["compatible", "deepseek"] = "compatible"
    session_seconds: int = Field(default=3600, ge=60, le=86400)
    call_timeout: float = Field(default=12, gt=0, le=30)
    turn_timeout: float = Field(default=45, gt=0, le=90)
    max_tokens: int = Field(default=700, ge=100, le=2000)
    # Ask the provider to keep its own reasoning content so the UI can show it.
    # Off by default: some providers reject the parameter, and reasoning is a
    # display aid only — it never replaces the checked reply.
    allow_reasoning: bool = False

    @model_validator(mode="after")
    def provider_configuration(self):
        if self.mode == "remote":
            if not all((self.api_key, self.model, self.provider_label)):
                raise ValueError("Remote mode requires a new key, model and provider label")
            endpoint = urlsplit(self.api_base)
            if endpoint.scheme != "https" or not endpoint.hostname or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
                raise ValueError("Remote provider must use HTTPS")
            if self.provider_kind == "deepseek" and (endpoint.hostname != "api.deepseek.com" or endpoint.path.rstrip("/") not in ("", "/v1")):
                raise ValueError("DeepSeek profile requires its official API endpoint")
            if not self.provider_privacy_url.startswith("https://"):
                raise ValueError("Configure the provider privacy notice before enabling remote mode")
        if self.mode == "local":
            # Ollama / vLLM / LM Studio on this machine: plain HTTP on loopback is
            # expected, no key is required, and no conversation leaves the host.
            if not all((self.model, self.provider_label)):
                raise ValueError("Local mode requires a model name and provider label")
            endpoint = urlsplit(self.api_base)
            if (endpoint.scheme not in ("http", "https") or endpoint.hostname not in LOOPBACK_HOSTS
                    or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment):
                raise ValueError("Local provider must be an http(s) loopback endpoint (127.0.0.1/localhost/::1)")
        return self
