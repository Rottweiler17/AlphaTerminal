from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for AlphaTerminal."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AlphaTerminal"
    app_env: str = "development"
    log_level: str = "INFO"
    execution_mode: Literal["PAPER_ONLY", "ARMED_MT5", "ARMED_BROKER"] = "PAPER_ONLY"
    cors_origins: list[str] = ["http://localhost:3010", "http://127.0.0.1:3010"]

    postgres_user: str = "alphaterminal"
    postgres_password: str = "alphaterminal_dev"
    postgres_db: str = "alphaterminal"
    postgres_host: str = "127.0.0.1"
    postgres_port: int = 5434

    data_root: Path = Path("D:/Trading/AlphaTerminal/data")
    parquet_root: Path = Path("D:/Trading/AlphaTerminal/data/parquet")
    models_root: Path = Path("D:/Trading/AlphaTerminal/data/models")
    features_root: Path = Path("D:/Trading/AlphaTerminal/data/features")

    # Note: the file named "..._2018_2025.csv" actually covers 2018-01 to 2020-12-16.
    tickstory_xauusd_part1: Path = Path(
        "D:/Trading/Orderflow Bot/XAUUSD_M1_TICKSTORY_2018_2025.csv"
    )
    tickstory_xauusd_part2: Path = Path(
        "D:/Trading/Orderflow Bot/XAUUSD_M1_TICKSTORY_2021_2025.csv"
    )
    # Directory holding MT5 "Export bars" files named <MT5SYMBOL>_M1_*.csv
    mt5_csv_dir: Path = Path("D:/Trading/AlphaTerminal/data")
    legacy_correlations_dir: Path = Path("D:/Trading/forex_hedge_algo/correlation_output")

    @property
    def tickstory_xauusd_csvs(self) -> list[Path]:
        return [self.tickstory_xauusd_part1, self.tickstory_xauusd_part2]

    @property
    def database_url(self) -> str:
        return (
            f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


settings = Settings()
