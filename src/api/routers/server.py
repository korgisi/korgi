from typing import Annotated

from fastapi import APIRouter, Depends

from src.api.dependencies import get_settings
from src.api.schemas.server import ServerInfo
from src.api.services.server_info import ServerInfoService
from src.core.settings import Settings

router = APIRouter(tags=["server"])


@router.get("/server", operation_id="getServer", summary="Server info")
async def get_server(settings: Annotated[Settings, Depends(get_settings)]) -> ServerInfo:
    """Public. Lets the app check that a URL is a Korgi server and that the
    app and server versions match."""
    return ServerInfoService(settings).get()
