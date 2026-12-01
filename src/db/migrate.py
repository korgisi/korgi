import logging
from pathlib import Path

from alembic import command
from alembic.config import Config

from src.core.config import PACKAGE_DIR

logger = logging.getLogger(__name__)


def alembic_config(url: str | None = None) -> Config:
    config = Config(str(PACKAGE_DIR / "alembic.ini"))
    config.set_main_option("script_location", str(Path(PACKAGE_DIR / "migrations")))
    if url:
        config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    config.attributes["configure_logging"] = False
    return config


def upgrade_to_head(url: str | None = None) -> None:
    """Apply every pending migration. Blocking: call it before the event loop
    starts, or from a thread."""
    command.upgrade(alembic_config(url), "head")
    logger.info("Database schema is at the latest migration")
