from __future__ import annotations

from src.api.schemas.server import PushConfig, ServerFeatures, ServerInfo
from src.core.push import server_id_for_secret
from src.core.settings import Settings
from src.core.version import server_version


class ServerInfoService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def get(self) -> ServerInfo:
        push_config: PushConfig | None = None
        if (
            self._settings.push_relay_url is not None
            and self._settings.push_relay_secret is not None
        ):
            push_config = PushConfig(
                relay_url=self._settings.push_relay_url,
                server_id=server_id_for_secret(
                    self._settings.push_relay_secret.get_secret_value()
                ),
            )
        return ServerInfo(
            name=self._settings.server_name,
            version=server_version(),
            min_app_version=self._settings.min_app_version,
            features=ServerFeatures(
                push=push_config is not None,
                mcp=True,
                mcp_approval=True,
            ),
            push=push_config,
        )
