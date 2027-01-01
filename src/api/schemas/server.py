from src.api.schemas.base import ApiModel


class PushConfig(ApiModel):
    relay_url: str
    server_id: str


class ServerFeatures(ApiModel):
    push: bool
    mcp: bool
    mcp_approval: bool = True


class ServerInfo(ApiModel):
    name: str
    version: str
    min_app_version: str | None
    features: ServerFeatures
    push: PushConfig | None = None
