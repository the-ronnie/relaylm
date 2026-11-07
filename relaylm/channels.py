"""gRPC settings shared by every RelayLM process."""

from __future__ import annotations

import grpc

# Reconnect quickly after a peer restarts. By default gRPC waits up to 2 minutes between
# reconnect attempts, and calls made while it waits fail at once with UNAVAILABLE, even
# after the peer is back. Recovery has to reach a restarted worker within a second.
#
# Each channel also gets its own connections. By default channels to the same address in
# one process share them, so a new channel would inherit an old one's reconnect backoff;
# callers open a fresh channel exactly to get rid of that.
CHANNEL_OPTIONS = [
    ("grpc.initial_reconnect_backoff_ms", 100),
    ("grpc.min_reconnect_backoff_ms", 100),
    ("grpc.max_reconnect_backoff_ms", 1000),
    ("grpc.use_local_subchannel_pool", 1),
]

# Never let two processes share a port (gRPC enables SO_REUSEPORT by default): a restarted
# worker must not bind next to a paused zombie that still holds the port.
SERVER_OPTIONS = [("grpc.so_reuseport", 0)]


def channel(address: str) -> grpc.Channel:
    return grpc.insecure_channel(address, options=CHANNEL_OPTIONS)
