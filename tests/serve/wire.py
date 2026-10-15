"""Small WebSocket helpers shared by the serving tests."""

from __future__ import annotations

import json
from typing import Any

from websockets.asyncio.client import ClientConnection


async def recv_json(websocket: ClientConnection) -> dict[str, Any]:
    """Receive the next JSON message, skipping binary frames."""
    while True:
        message = await websocket.recv()
        if isinstance(message, bytes):
            continue
        payload: dict[str, Any] = json.loads(message)
        return payload


async def recv_pcm_until_end(websocket: ClientConnection) -> tuple[bytes, dict[str, Any]]:
    """Collect binary frames until the end message; returns (pcm, end)."""
    pcm = bytearray()
    while True:
        message = await websocket.recv()
        if isinstance(message, bytes):
            pcm.extend(message)
            continue
        payload = json.loads(message)
        if payload["type"] == "end":
            return bytes(pcm), payload
        if payload["type"] == "error":
            raise AssertionError(f"server error: {payload}")
