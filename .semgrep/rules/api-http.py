# Test cases for api-http.yml (--test mode ignores `paths:`, so both rules
# evaluate this file).
from fastapi import APIRouter

router = APIRouter()


@router.get("/server")
# ok: api-router-module-only-handlers
# ruleid: api-service-module-only-class
async def get_server() -> dict:
    return {}


@router.post("/things", status_code=201)
# ok: api-router-module-only-handlers
# ruleid: api-service-module-only-class
def create_thing() -> dict:
    return {}


# ruleid: api-router-module-only-handlers, api-service-module-only-class
def build_payload() -> dict:
    return {}


# ruleid: api-router-module-only-handlers, api-service-module-only-class
async def _load_thing(thing_id: str) -> dict:
    return {"id": thing_id}


class ThingService:
    # ok: api-router-module-only-handlers, api-service-module-only-class
    async def get(self) -> dict:
        # ok: api-router-module-only-handlers, api-service-module-only-class
        def inner() -> dict:
            return {}

        return inner()
