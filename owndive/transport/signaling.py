"""Typed JSON envelope for bidirectional WebRTC DataChannel messages."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List

from owndive.protocol import ActionCommand, ActionType


class MessageType(str, Enum):
    INTENT = "intent"              # Client -> Server: user text/voice goal or redirection
    SCREEN_INFO = "screen_info"    # Client -> Server: physical screen resolution & monitor metadata
    CONTROL_STATE = "control_state"  # Client -> Server: paused / resumed / killed state
    ACK = "ack"                    # Client -> Server: executed action log
    ACTION_BATCH = "action_batch"  # Server -> Client: approved actions + HUD message
    HUD_STATUS = "hud_status"      # Server -> Client: live status pill update
    BARGE_IN = "barge_in"          # Bidirectional: voice speech detected -> flush in-flight actions


@dataclass
class DataChannelMessage:
    type: MessageType
    payload: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_json(self) -> str:
        return json.dumps(
            {
                "type": self.type.value,
                "payload": self.payload,
                "timestamp": self.timestamp,
            },
            ensure_ascii=False,
        )

    @classmethod
    def from_json(cls, raw: str) -> "DataChannelMessage":
        data = json.loads(raw)
        return cls(
            type=MessageType(str(data["type"])),
            payload=dict(data.get("payload", {})),
            timestamp=float(data.get("timestamp", time.time())),
        )


def serialize_actions(actions: List[ActionCommand]) -> List[Dict[str, Any]]:
    return [a.to_dict() for a in actions]


def deserialize_actions(items: List[Dict[str, Any]]) -> List[ActionCommand]:
    out: List[ActionCommand] = []
    for item in items:
        try:
            atype = ActionType(str(item.get("type", "wait")).lower())
        except ValueError:
            continue
        out.append(
            ActionCommand(
                type=atype,
                x=item.get("x"),
                y=item.get("y"),
                to_x=item.get("to_x"),
                to_y=item.get("to_y"),
                text=item.get("text"),
                keys=item.get("keys"),
                dx=int(item.get("dx", 0) or 0),
                dy=int(item.get("dy", 0) or 0),
                duration_sec=float(item.get("duration_sec", 0.0) or 0.0),
                label=item.get("label"),
                shape=str(item.get("shape", "circle")),
                reason=str(item.get("reason", "")),
                high_consequence=bool(item.get("high_consequence", False)),
            )
        )
    return out
