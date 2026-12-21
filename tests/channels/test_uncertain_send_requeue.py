"""Unconfirmed sends are requeued once with backoff instead of being dropped."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from nanobot.bus.delivery import DeliveryRejectedError, DeliveryRequest
from nanobot.bus.events import OutboundMessage
from nanobot.bus.queue import MessageBus
from nanobot.channels import manager as manager_module
from nanobot.channels.base import BaseChannel
from nanobot.channels.manager import ChannelManager
from nanobot.config.schema import Config


def make_manager(tmp_path):
    config = Config.model_validate({"channels": {"websocket": {"enabled": False}}})
    return ChannelManager(config, MessageBus(), config_path=tmp_path / "config.json")


def make_message() -> OutboundMessage:
    return OutboundMessage(
        "synthetic",
        "chat",
        "nightly result",
        delivery=DeliveryRequest("run-1", "synthetic:chat", None),
    )


def row(manager):
    with manager._outbox._connect() as db:
        return dict(db.execute("SELECT * FROM deliveries").fetchone())


def retry_counter(manager) -> int:
    payload = json.loads(row(manager)["payload"])
    return int((payload.get("metadata") or {}).get("_delivery_retry", 0))


async def test_network_error_requeues_with_backoff(tmp_path):
    manager = make_manager(tmp_path)
    channel = MagicMock(spec=BaseChannel, send=AsyncMock(side_effect=TimeoutError("response lost")))
    msg = make_message()
    await manager.bus.publish_outbound(msg)

    await manager._send_scheduled(channel, msg)

    stored = row(manager)
    assert stored["status"] == "pending"
    assert stored["payload"] is not None, "a requeue must keep the message body"
    assert stored["error"].startswith("TimeoutError")
    assert retry_counter(manager) == 1
    assert stored["next_attempt"] > stored["updated"]


async def test_definite_rejection_stays_terminal(tmp_path):
    manager = make_manager(tmp_path)
    channel = MagicMock(
        spec=BaseChannel, send=AsyncMock(side_effect=DeliveryRejectedError("blocked"))
    )
    msg = make_message()
    await manager.bus.publish_outbound(msg)

    await manager._send_scheduled(channel, msg)

    stored = row(manager)
    assert stored["status"] == "failed"
    assert stored["payload"] is None


async def test_retry_budget_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(manager_module, "UNCERTAIN_SEND_REQUEUE_DELAYS", (0, 0, 0))
    manager = make_manager(tmp_path)
    channel = MagicMock(spec=BaseChannel, send=AsyncMock(side_effect=TimeoutError("again")))
    await manager.bus.publish_outbound(make_message())

    statuses = []
    for _ in range(4):
        ready = manager._outbox.ready()
        assert len(ready) == 1, statuses
        await manager._send_scheduled(channel, ready[0])
        statuses.append(row(manager)["status"])

    assert statuses == ["pending", "pending", "pending", "unknown"]
    assert channel.send.await_count == 4


async def test_cancelled_send_is_not_requeued(tmp_path):
    manager = make_manager(tmp_path)
    channel = MagicMock(spec=BaseChannel, send=AsyncMock(side_effect=asyncio.CancelledError()))
    msg = make_message()
    await manager.bus.publish_outbound(msg)

    with pytest.raises(asyncio.CancelledError):
        await manager._send_scheduled(channel, msg)

    assert row(manager)["status"] == "unknown"


def test_ptb_hierarchy_is_classified_before_name_walk():
    errors = pytest.importorskip("telegram.error")
    # RetryAfter subclasses BadRequest, which subclasses NetworkError: the
    # isinstance checks must win over the name-based MRO walk.
    assert manager_module._uncertain_send_error(errors.RetryAfter(1)) is True
    assert manager_module._uncertain_send_error(errors.BadRequest("nope")) is False
    assert manager_module._uncertain_send_error(TimeoutError("t")) is True
    assert manager_module._uncertain_send_error(ValueError("bug")) is False
