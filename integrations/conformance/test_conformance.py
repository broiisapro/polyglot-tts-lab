"""Standalone entry point for the shared conformance suite.

Run from the repository root::

    uv run pytest integrations/conformance -q

Both plugin packages import the same tests from ``conformance_suite`` and run
them as part of their own test commands.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from conformance_suite import (  # noqa: E402
    conformance_server,
    conformance_server_factory,
    test_busy_error_while_request_active,
    test_cancel_stops_stream_and_connection_stays_usable,
    test_chunk_order_and_sample_rate,
    test_connection_reuse_sequential_requests,
    test_connection_usable_after_error,
    test_error_codes_and_shapes,
    test_start_and_end_message_shapes,
)

__all__ = [
    "conformance_server",
    "conformance_server_factory",
    "test_busy_error_while_request_active",
    "test_cancel_stops_stream_and_connection_stays_usable",
    "test_chunk_order_and_sample_rate",
    "test_connection_reuse_sequential_requests",
    "test_connection_usable_after_error",
    "test_error_codes_and_shapes",
    "test_start_and_end_message_shapes",
]
