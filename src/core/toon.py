from __future__ import annotations

import json
from typing import Any

from pytoony import json2toon


def encode_toon(value: Any) -> str:
    """Encode any JSON-serialisable value to TOON for token-efficient delivery."""
    return json2toon(json.dumps(value, default=str))
