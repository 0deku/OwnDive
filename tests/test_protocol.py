"""Unit tests for protocol parsing and normalized coordinate conversion."""

from owndive.protocol import ActionCommand, ActionType, parse_model_output


def test_parse_fenced_json_actions() -> None:
    raw = """```json
    {
      "thought": "Clicking the Search bar at top center",
      "message": "Opening search",
      "actions": [
        {"type": "click", "x": 0.5, "y": 0.1, "reason": "Focus search input"},
        {"type": "type", "text": "OwnDive", "reason": "Type query"}
      ]
    }
    ```"""
    out = parse_model_output(raw)
    assert out.message == "Opening search"
    assert len(out.actions) == 2
    assert out.actions[0].type == ActionType.CLICK
    assert out.actions[0].to_pixel_coords(1920, 1080) == (960, 108)
    assert out.actions[1].type == ActionType.TYPE
    assert out.actions[1].text == "OwnDive"


def test_coordinate_clamping() -> None:
    cmd = ActionCommand(type=ActionType.CLICK, x=1.5, y=-0.2)
    assert cmd.to_pixel_coords(1000, 800) == (1000, 0)
