"""Optional display text for completed clarification responses. Never dispatch a tool."""
import re

import score
from make_data import FIELDS, VALUES

GENERAL = "Could you clarify what you’d like and include the missing details?"
CUES = {
    "add_event": r"calendar|diary|planner|agenda|event|appointment|schedule|book|pencil in",
    "set_alarm": r"alarm|wake me|wake-up",
    "set_timer": r"timer|countdown",
    "set_light": r"lights?|lighting|brightness|dim|brighten",
    "set_heat": r"heating|heat|temperature|thermostat|degrees",
    "add_item": r"shopping list|grocery list|groceries|my list",
}
QUESTIONS = {
    "title": "What should I call the event?",
    "day": "Which day should I use?",
    "time": "What time should I use?",
    "room": "Which room do you mean?",
    "percent": "What brightness percentage would you like?",
    "degrees": "What temperature would you like in degrees Celsius?",
    "item": "Which item should go on the list?",
    "quantity": "How many should I add?",
    "minutes": "How many minutes should the timer run?",
}


def question(prompt: str, prediction: dict) -> str | None:
    """Offer a specific question only when one command and one missing slot are clear."""
    if prediction.get("ended") is not True or not isinstance(prediction.get("text"), str):
        return None
    try:
        obj = score.parse(prediction["text"])
    except (ValueError, RecursionError):
        return None
    if not score.valid(obj) or obj != {"tool": "clarify", "args": {}}:
        return None

    text = " ".join(prompt.casefold().split())
    matches = [tool for tool, pattern in CUES.items() if re.search(rf"\b(?:{pattern})\b", text)]
    if len(matches) != 1:
        return GENERAL
    tool = matches[0]

    def present(field):
        return any(re.search(rf"\b{re.escape(str(v))}\b", text) for v in VALUES[field])

    missing = [field for field in FIELDS[tool] if not present(field)]
    if len(missing) == 1:
        return QUESTIONS[missing[0]]
    if missing == ["day", "time"]:
        return "Which day and time should I use?"
    if missing == ["title", "day", "time"]:
        return "What event should I schedule, and on which day and at what time?"
    return GENERAL
