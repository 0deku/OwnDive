"""Core data models and protocol schemas for OwnDive."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class ActionType(str, Enum):
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    RIGHT_CLICK = "right_click"
    MOVE = "move"
    DRAG = "drag"
    TYPE = "type"
    HOTKEY = "hotkey"
    SCROLL = "scroll"
    WAIT = "wait"
    INSPECT = "inspect"
    ASK = "ask"
    FOCUS_WINDOW = "focus_window"
    OPEN_APP = "open_app"
    ANNOTATE = "annotate"
    DONE = "done"


class RiskLevel(str, Enum):
    SAFE = "safe"
    REVIEW_PAUSE = "review_pause"
    ESCALATE = "escalate"
    BLOCK = "block"


@dataclass
class FrameEvent:
    """A single captured desktop frame with metadata."""

    timestamp: float
    frame_id: int
    width: int
    height: int
    screen_width: int
    screen_height: int
    jpeg_b64: str
    diff_score: float


@dataclass
class UserIntentEvent:
    """A user voice transcript or text instruction arriving mid-stream."""

    timestamp: float
    text: str
    source: str = "text"  # "text" | "voice"


@dataclass
class ActionCommand:
    """Structured action emitted by the Brain and consumed by Safety + HID/Overlay.

    Coordinates (x, y, to_x, to_y) are normalized to [0.0, 1.0] relative to
    the captured screen so the model is resolution-independent.
    """

    type: ActionType
    x: Optional[float] = None
    y: Optional[float] = None
    to_x: Optional[float] = None
    to_y: Optional[float] = None
    text: Optional[str] = None
    keys: Optional[List[str]] = None
    dx: int = 0
    dy: int = 0
    duration_sec: float = 0.0
    label: Optional[str] = None
    shape: str = "circle"  # "circle" | "box" | "text"
    reason: str = ""
    high_consequence: bool = False

    def to_pixel_coords(self, screen_width: int, screen_height: int) -> Tuple[int, int]:
        """Convert normalized [0, 1] coordinates to integer screen pixels."""
        px = int(max(0.0, min(1.0, self.x or 0.0)) * screen_width)
        py = int(max(0.0, min(1.0, self.y or 0.0)) * screen_height)
        return px, py

    def to_target_pixel_coords(self, screen_width: int, screen_height: int) -> Tuple[int, int]:
        px = int(max(0.0, min(1.0, self.to_x or 0.0)) * screen_width)
        py = int(max(0.0, min(1.0, self.to_y or 0.0)) * screen_height)
        return px, py

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type.value,
            "x": self.x,
            "y": self.y,
            "to_x": self.to_x,
            "to_y": self.to_y,
            "text": self.text,
            "keys": self.keys,
            "dx": self.dx,
            "dy": self.dy,
            "duration_sec": self.duration_sec,
            "label": self.label,
            "shape": self.shape,
            "reason": self.reason,
            "high_consequence": self.high_consequence,
        }


@dataclass
class SafetyVerdict:
    """Result returned by the two-tier synchronous safety stack."""

    allowed: bool
    level: RiskLevel
    tier: int  # 1 or 2
    category: str = "none"
    reason: str = ""
    latency_ms: float = 0.0


@dataclass
class ModelTurnOutput:
    """Parsed model output containing brief thought, optional spoken/HUD message, and actions."""

    thought: str = ""
    message: str = ""
    actions: List[ActionCommand] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def parse_model_output(raw_text: str) -> ModelTurnOutput:
    """Parse JSON model output robustly (handles fenced code blocks or raw JSON)."""
    text = raw_text.strip()
    match = _JSON_BLOCK_RE.search(text)
    if match:
        candidate = match.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        candidate = text[start : end + 1] if start != -1 and end > start else "{}"

    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        return ModelTurnOutput(thought="Failed to parse JSON", message=text[:160])

    actions: List[ActionCommand] = []
    for item in payload.get("actions", []):
        try:
            action_type = ActionType(str(item.get("type", "wait")).lower())
        except ValueError:
            continue
        actions.append(
            ActionCommand(
                type=action_type,
                x=_opt_float(item.get("x")),
                y=_opt_float(item.get("y")),
                to_x=_opt_float(item.get("to_x")),
                to_y=_opt_float(item.get("to_y")),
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

    return ModelTurnOutput(
        thought=str(payload.get("thought", "")),
        message=str(payload.get("message", "")),
        actions=actions,
    )


def _opt_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _parse_coord_pair(token: str) -> Optional[Tuple[float, float]]:
    """Parse 'x,y' where values > 1.0 are normalized thousandths (0..1000) and <= 1.0 are floats."""
    cleaned = token.strip().strip("()")
    if "," not in cleaned:
        return None
    parts = cleaned.split(",", 1)
    try:
        rx = float(parts[0].strip())
        ry = float(parts[1].strip())
    except ValueError:
        return None
    if rx > 1.0 or ry > 1.0:
        rx /= 1000.0
        ry /= 1000.0
    return (max(0.0, min(1.0, rx)), max(0.0, min(1.0, ry)))


_DSL_LIST_PREFIX_RE = re.compile(r"^(?:[-*•]+|\d+[.)、])\s+")
_DSL_FUNC_CALL_RE = re.compile(r"^([a-zA-Z_]+)\s*\((.*)\)\s*$")
_DSL_VERB_ALIASES = {
    "focus_window": "focus",
    "open_app": "open",
    "unicode_type": "type",
    "paste": "type",
    "press": "key",
}
_DSL_STRING_VERBS = {
    "focus",
    "open",
    "type",
    "msg",
    "ask",
    "done",
    "confirm",
    "key",
    "hotkey",
}


def _strip_outer_quotes(text: str) -> str:
    s = text.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in {"'", '"'}:
        return s[1:-1].strip()
    return s


def parse_dsl_line(
    line: str,
    pending_confirm: Optional[str] = None,
) -> Optional[Tuple[str, Any]]:
    """Parse one Skydive compact Line DSL command into ('msg'|'confirm'|'action', payload)."""
    raw = line.strip()
    if not raw or raw.startswith("#") or raw.startswith("```"):
        return None

    # Strip optional markdown list prefixes and wrapping inline code backticks
    raw = _DSL_LIST_PREFIX_RE.sub("", raw).strip()
    if len(raw) >= 2 and raw[0] == "`" and raw[-1] == "`":
        raw = raw[1:-1].strip()
    if not raw:
        return None

    func_match = _DSL_FUNC_CALL_RE.match(raw)
    if func_match:
        verb = func_match.group(1).lower()
        arg = func_match.group(2).strip()
    else:
        parts = raw.split(None, 1)
        verb = parts[0].lower().rstrip(":")
        arg = parts[1].strip() if len(parts) > 1 else ""

    verb = _DSL_VERB_ALIASES.get(verb, verb)
    if func_match and verb in _DSL_STRING_VERBS:
        arg = _strip_outer_quotes(arg)

    if verb == "msg":
        return ("msg", arg) if arg else None
    if verb == "confirm":
        return ("confirm", arg or "Confirm irreversible action")

    high_conseq = pending_confirm is not None
    reason = pending_confirm or ""

    def _mk(cmd: ActionCommand) -> Tuple[str, ActionCommand]:
        if high_conseq:
            cmd.high_consequence = True
            if not cmd.reason:
                cmd.reason = reason
        return ("action", cmd)

    if verb in {"click", "double_click", "dclick", "right_click", "rclick", "move"}:
        norm_arg = re.sub(r"\s*,\s*", ",", arg)
        toks = norm_arg.split()
        if not toks:
            return None
        coords = _parse_coord_pair(toks[0])
        if coords is None and len(toks) >= 2:
            coords = _parse_coord_pair(f"{toks[0]},{toks[1]}")
        if coords is None:
            return None
        atype_map = {
            "click": ActionType.CLICK,
            "double_click": ActionType.DOUBLE_CLICK,
            "dclick": ActionType.DOUBLE_CLICK,
            "right_click": ActionType.RIGHT_CLICK,
            "rclick": ActionType.RIGHT_CLICK,
            "move": ActionType.MOVE,
        }
        return _mk(ActionCommand(type=atype_map[verb], x=coords[0], y=coords[1]))

    if verb == "drag":
        toks = re.sub(r"\s*,\s*", ",", arg).split()
        if len(toks) < 2:
            return None
        p1 = _parse_coord_pair(toks[0])
        p2 = _parse_coord_pair(toks[1])
        if p1 is None or p2 is None:
            return None
        return _mk(ActionCommand(type=ActionType.DRAG, x=p1[0], y=p1[1], to_x=p2[0], to_y=p2[1]))

    if verb == "type":
        return _mk(ActionCommand(type=ActionType.TYPE, text=arg)) if arg else None

    if verb in {"key", "hotkey"}:
        keys = [k.strip() for k in re.split(r"[+ ]+", arg) if k.strip()]
        return _mk(ActionCommand(type=ActionType.HOTKEY, keys=keys)) if keys else None

    if verb == "scroll":
        toks = arg.replace(",", " ").split()
        try:
            dx = int(float(toks[0])) if len(toks) >= 2 else 0
            dy = int(float(toks[1])) if len(toks) >= 2 else int(float(toks[0]))
        except (ValueError, IndexError):
            return None
        return _mk(ActionCommand(type=ActionType.SCROLL, dx=dx, dy=dy))

    if verb == "wait":
        try:
            tok = arg.split()[0].rstrip("sS") if arg else "0.5"
            dur = float(tok)
        except ValueError:
            dur = 0.5
        return _mk(ActionCommand(type=ActionType.WAIT, duration_sec=max(0.05, min(dur, 5.0))))

    if verb == "focus":
        return _mk(ActionCommand(type=ActionType.FOCUS_WINDOW, text=arg)) if arg else None

    if verb == "open":
        return _mk(ActionCommand(type=ActionType.OPEN_APP, text=arg)) if arg else None

    if verb == "inspect":
        return _mk(ActionCommand(type=ActionType.INSPECT))

    if verb == "ask":
        return _mk(ActionCommand(type=ActionType.ASK, text=arg)) if arg else None

    if verb == "annotate":
        norm_arg = re.sub(r"(\d)\s*,\s*(\d)", r"\1,\2", arg)
        toks = norm_arg.split(None, 2)
        if len(toks) < 2:
            return None
        shape = toks[0].lower() if toks[0].lower() in {"circle", "box", "text"} else "circle"
        coords = _parse_coord_pair(toks[1])
        if coords is None:
            return None
        label = toks[2].strip() if len(toks) > 2 else ""
        return _mk(
            ActionCommand(type=ActionType.ANNOTATE, shape=shape, x=coords[0], y=coords[1], label=label)
        )

    if verb == "done":
        return _mk(ActionCommand(type=ActionType.DONE, text=arg or None, reason=arg))

    return None


def parse_dsl_output(raw_text: str) -> ModelTurnOutput:
    """Parse a full Skydive Line DSL response (falling back to JSON if text starts with '{')."""
    stripped = raw_text.strip()
    if stripped.startswith("{") or stripped.startswith("```json"):
        return parse_model_output(stripped)

    message = ""
    actions: List[ActionCommand] = []
    pending_confirm: Optional[str] = None
    for line in stripped.splitlines():
        parsed = parse_dsl_line(line, pending_confirm=pending_confirm)
        if parsed is None:
            continue
        kind, payload = parsed
        if kind == "msg":
            message = str(payload)
        elif kind == "confirm":
            pending_confirm = str(payload)
        elif kind == "action":
            actions.append(payload)
            pending_confirm = None

    return ModelTurnOutput(thought="", message=message, actions=actions)
