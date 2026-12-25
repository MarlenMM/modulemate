"""Local workspace configuration. Provider credentials belong to browser sessions."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    data_dir: Path


def load_settings() -> Settings:
    load_dotenv(ROOT / ".env")
    return Settings(
        data_dir=Path(os.getenv("MODULEMATE_DATA_DIR", str(ROOT / "data"))).expanduser().resolve(),
    )
