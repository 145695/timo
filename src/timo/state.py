from dataclasses import dataclass, field
import json
import os
from pathlib import Path

from timo.config import SAMPLE_TASKS, STATE_FILE


def _default_todos():
    return [{"id": i + 1, "text": text, "done": False} for i, text in enumerate(SAMPLE_TASKS)]


@dataclass
class AppState:
    focus_min: int = 25
    break_min: int = 5
    task: str = ""
    todos: list[dict] = field(default_factory=_default_todos)
    next_id: int = 10
    harvest_min: int = 0
    harvest_tasks: int = 0
    completed: int = 0
    sound: bool = True
    sample: bool = True

    def to_dict(self) -> dict:
        return {
            "focus_min": self.focus_min,
            "break_min": self.break_min,
            "task": self.task,
            "todos": self.todos,
            "next_id": self.next_id,
            "harvest_min": self.harvest_min,
            "harvest_tasks": self.harvest_tasks,
            "completed": self.completed,
            "sound": self.sound,
            "sample": self.sample,
        }


def load_state(path: Path = STATE_FILE) -> AppState:
    state = AppState()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return state
    if not isinstance(data, dict):
        return state

    if isinstance(data.get("focus_min"), int) and not isinstance(data.get("focus_min"), bool):
        if 1 <= data["focus_min"] <= 180:
            state.focus_min = data["focus_min"]
    if isinstance(data.get("break_min"), int) and not isinstance(data.get("break_min"), bool):
        if 1 <= data["break_min"] <= 60:
            state.break_min = data["break_min"]
    if isinstance(data.get("task"), str):
        state.task = data["task"][:60]

    if isinstance(data.get("todos"), list):
        valid_todos = []
        seen_ids = set()
        for item in data["todos"]:
            if (
                isinstance(item, dict)
                and isinstance(item.get("id"), int)
                and not isinstance(item.get("id"), bool)
                and isinstance(item.get("text"), str)
                and item["id"] not in seen_ids
            ):
                valid_todos.append({
                    "id": item["id"],
                    "text": item["text"][:80],
                    "done": bool(item.get("done", False)),
                })
                seen_ids.add(item["id"])
        state.todos = valid_todos

    max_id = max((t["id"] for t in state.todos), default=0)
    raw_next = data.get("next_id")
    if isinstance(raw_next, int) and not isinstance(raw_next, bool) and raw_next > max_id:
        state.next_id = raw_next
    else:
        state.next_id = max(state.next_id, max_id + 1)

    for key in ("harvest_min", "harvest_tasks", "completed"):
        val = data.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            setattr(state, key, val)

    for key in ("sound", "sample"):
        val = data.get(key)
        if isinstance(val, bool):
            setattr(state, key, val)

    return state


def save_state(state: AppState, path: Path = STATE_FILE) -> None:
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state.to_dict()), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        pass
