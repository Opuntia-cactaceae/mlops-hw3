"""Collision resistant operation keys; identity and purpose are independent namespaces."""

import hashlib
import json


def operation_key(purpose: str, user_id: str, key: str) -> str:
    encoded = json.dumps([purpose, user_id, key], ensure_ascii=False, separators=(",", ":"))
    return purpose + ":" + hashlib.sha256(encoded.encode()).hexdigest()
