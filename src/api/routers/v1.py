from fastapi import APIRouter, Depends

from src.api.dependencies import require_supported_app_version
from src.api.routers import (
    artifacts,
    auth,
    bookmarks,
    bots,
    chats,
    devices,
    events,
    files,
    goals,
    mcp,
    me,
    memory,
    models,
    notifications,
    persona,
    runs,
    server,
    settings,
    usage,
)
from src.api.schemas.errors import ErrorResponse

API_V1_PREFIX = "/api/v1"

router = APIRouter(
    prefix=API_V1_PREFIX,
    dependencies=[Depends(require_supported_app_version)],
    responses={
        400: {
            "model": ErrorResponse,
            "description": "`validation_error` or `bad_request`",
        },
        426: {"model": ErrorResponse, "description": "`app_outdated`"},
        500: {"model": ErrorResponse, "description": "`internal_error`"},
    },
)
router.include_router(server.router)
router.include_router(auth.router)
router.include_router(me.router)
router.include_router(settings.router)
router.include_router(bots.router)
router.include_router(chats.router)
router.include_router(goals.router)
router.include_router(runs.router)
router.include_router(bookmarks.router)
router.include_router(artifacts.router)
router.include_router(files.router)
router.include_router(notifications.router)
router.include_router(devices.router)
router.include_router(mcp.router)
router.include_router(persona.router)
router.include_router(memory.router)
router.include_router(models.router)
router.include_router(usage.router)
router.include_router(events.router)
