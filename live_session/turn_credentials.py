"""Short-lived TURN credentials for authenticated WebRTC participants."""

import base64
import hashlib
import hmac
import os
import secrets
import time
from pathlib import Path


def ice_servers():
    url = os.environ.get("ULTRACLEAR_TURN_URL")
    secret_file = os.environ.get("ULTRACLEAR_TURN_SECRET_FILE")
    if not url and not secret_file:
        return []
    if not url or not secret_file or not url.startswith("turn:") or "?" in url:
        raise RuntimeError("TURN URL or secret file is not configured correctly")
    secret = Path(secret_file).read_bytes().strip()
    if len(secret) < 32:
        raise RuntimeError("TURN secret is too short")
    username = f"{int(time.time()) + 86400}:{secrets.token_hex(16)}"
    credential = base64.b64encode(hmac.new(secret, username.encode(), hashlib.sha1).digest()).decode()
    return [{"urls": [f"{url}?transport=udp", f"{url}?transport=tcp"],
             "username": username, "credential": credential}]
