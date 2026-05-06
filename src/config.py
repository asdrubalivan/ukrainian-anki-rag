from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="UAR_",
        extra="ignore",
    )

    anki_collection_path: Path | None = Field(
        default=None,
        description="Override path to collection.anki2. If None, auto-detected.",
    )
    anki_profile: str | None = Field(
        default=None,
        description="Anki profile name. If None, the first detected profile is used.",
    )

    data_dir: Path = Field(default=Path("data"))
    output_dir: Path = Field(default=Path("output"))

    duckdb_filename: str = Field(default="index.duckdb")
    tatoeba_tsv_filename: str = Field(default="tatoeba_uk_en.tsv")

    embedding_model: str = Field(default="text-embedding-3-small")
    embedding_dim: int = Field(default=1536)

    llm_model: str = Field(default="claude-opus-4-7")
    llm_max_tokens: int = Field(default=4096)

    cost_guard_threshold_usd: float = Field(
        default=0.10,
        description="build_index.py requires --confirm if estimated cost exceeds this.",
    )

    openai_api_key: str | None = Field(default=None)
    anthropic_api_key: str | None = Field(default=None)

    @property
    def duckdb_path(self) -> Path:
        return self.data_dir / self.duckdb_filename

    @property
    def tatoeba_tsv_path(self) -> Path:
        return self.data_dir / self.tatoeba_tsv_filename
