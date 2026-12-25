"""Blind English intent challenge. No model, training set or external files required."""

from random import Random


# Typical start hours keep the examples plausible, including meals.
_EVENTS = (
    ("team meeting", 9), ("book club", 18), ("training", 10), ("football", 16),
    ("yoga", 8), ("lunch", 12), ("dinner", 18), ("design review", 14),
    ("workshop", 11), ("rehearsal", 17), ("practice", 15), ("class", 9),
    ("demo", 13), ("code review", 10), ("run", 7), ("gym", 6),
    ("swimming", 8), ("project update", 14), ("tennis", 16), ("planning", 11),
    ("choir", 18), ("art class", 14), ("coffee", 10), ("study group", 17),
)
_DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()


# The two versions share the entire frame, with only the intent phrase swapped.
_PAIRS = {
    "cancel": (
        ("Please {} {title} on {day} at {time}.", "schedule", "cancel"),
        ("Can you {} my {day} {time} calendar entry for {title}?", "create", "delete"),
        ("{} {title} for {day} at {time}, please.", "Book", "Cancel"),
        ("On my calendar, {} {title} at {time} on {day}.", "add", "remove"),
        ("I'd like you to {} {title} on {day} at {time}.", "pencil in", "call off"),
        ("Please {} a calendar entry for {title} at {time} on {day}.", "make", "erase"),
        ("For {day} at {time}, could you {} {title}?", "schedule", "cancel"),
        ("{} my {title} slot on {day} at {time}.", "Reserve", "Clear"),
        ("Would you {} the {title} entry for {day} at {time}?", "add", "remove"),
        ("I need to {} {title} at {time} on {day}.", "schedule", "cancel"),
        ("In my diary, {} {day}'s {title} at {time}.", "write in", "cross out"),
        ("{day}, {time} - please {} the calendar slot for {title}.", "book", "delete"),
        ("Can I get you to {} {title} for {day} at {time}?", "book", "cancel"),
        ("I want {title} {} my calendar for {day} at {time}.", "added to", "taken off"),
        ("Would you mind {} {title} for {day} at {time}?", "booking", "cancelling"),
        ("Please go ahead and {} {day}'s {title} at {time}.", "schedule", "cancel"),
        ("Could you {} my booking for {title} on {day} at {time}?", "make", "drop"),
        ("I'd like the {title} slot at {time} on {day} {}.", "booked", "cancelled"),
        ("Please {} the {title} booking in my diary for {day} at {time}.", "enter", "erase"),
        ("Please {} the entry for {day} at {time} titled {title}.", "create", "delete"),
        ("I need {title} {} for {day} at {time}.", "scheduled", "called off"),
        ("Could we {} the {time} booking for {title} on {day}?", "make", "scrap"),
        ("I'd be grateful if you could {} {title} on {day} at {time}.", "set up", "cancel"),
        ("{title}, {day} at {time}. {} my calendar, please.", "Add it to", "Remove it from"),
    ),
    "modify": (
        ("Could you {} {title} on {day} at {time}?", "schedule", "reschedule"),
        ("Please {} my {day} {time} calendar entry for {title}.", "create", "rename"),
        ("On {day}, {} the {time} slot for {title}.", "reserve", "extend"),
        ("Would you {} {title} at {time} on {day}?", "book", "postpone"),
        ("I need the {day} {time} slot for {title} {}.", "booked", "moved"),
        ("Can we {} {title} on {day} at {time}?", "set up", "push back"),
        ("{} my appointment for {title} at {time} on {day}, please.", "Book", "Shorten"),
        ("For {title} on {day} at {time}, please {} the calendar entry.", "create", "edit"),
    ),
    "query": (
        ("Can you {} {title} on {day} at {time}?", "schedule", "check if I have"),
        ("Please {} the calendar entry for {title} on {day} at {time}.", "add", "show me"),
        ("Would you {} {title} at {time} on {day}?", "set up", "check whether I have"),
        ("For {day} at {time}, please {} a calendar slot for {title}.", "book", "look up"),
        ("Could you {} my {day} {time} booking for {title}?", "make", "find"),
        ("I'd like you to {} {title} on {day} at {time}.", "book", "tell me about"),
        ("{} {title} on my calendar for {day} at {time}.", "Put", "Find"),
        ("On {day}, could you {} {title} at {time}?", "pencil in", "see if I've got"),
    ),
}

_SINGLE = {
    "create": (
        "Put me down for {title} at {time} on {day}.",
        "I'd like {title} in my diary for {day} at {time}, please.",
        "Let's get {title} on the calendar for {day}, {time}.",
        "Block out {time} on {day} for {title}.",
        "Make a note in my calendar that I've got {title} on {day} at {time}.",
        "{title} starts at {time} on {day}. Could you put that in my diary?",
        "Save me a spot in the calendar on {day} at {time} for {title}.",
        "Pop {title} into my schedule for {day} at {time}, would you?",
        "I have {title} on {day} at {time}. Add it to my calendar.",
        "Mark {day} at {time} down for {title} in my calendar.",
    ),
    "cancel": (
        "Take {title} off my calendar for {day} at {time}.",
        "I can't make {title} on {day} at {time}. Please cancel it.",
        "Get rid of the {time} entry for {title} on {day}.",
        "Scratch {title} from my diary for {day} at {time}.",
        "{day}'s {title} at {time} is off. Clear it from my schedule.",
        "I no longer need that slot for {title} at {time} on {day}. Delete it.",
        "Free up my calendar by dropping {title} on {day} at {time}.",
        "Please undo the booking for {title} on {day} at {time}.",
    ),
    "modify": (
        "Move {day}'s {title} back by 15 minutes. It's currently at {time}.",
        "Make {title} at {time} on {day} half an hour longer.",
        "Change the location for {title} on {day} at {time} to the park.",
        "Could you bring {day}'s {time} start for {title} forward by an hour?",
        "Switch the {title} appointment on {day} at {time} to a weekly event.",
        "Add Sam to the guest list for {title} at {time} on {day}.",
    ),
    "query": (
        "Is {title} still in my diary for {day} at {time}?",
        "Who else is coming to {title} on {day} at {time}?",
        "What's the venue for {day}'s {title} at {time}?",
        "Did I already put {title} in the calendar for {day} at {time}?",
        "How long is {title} at {time} on {day} supposed to last?",
        "Am I double booked for {title} on {day} at {time}?",
    ),
    "missing": (
        # No title
        "I'd like to put something on my calendar for {day} at {time}.",
        "Make a calendar entry for {time} on {day}.",
        "Could you add an appointment to my diary for {day}, {time}?",
        "For {day} please schedule an event starting at {time}.",
        "There's an event at {time} on {day}. Put it in the calendar.",
        # No day
        "Get {title} into my diary for {time}, please.",
        "Please schedule {title} to start at {time}.",
        "Add an entry for {title} at {time} to my calendar.",
        "I need a slot on the calendar for {title} at {time}.",
        "Can you put me down for {title} starting at {time}?",
        # No time
        "I'd like you to book {title} for {day}.",
        "Add {title} to my calendar on {day}, please.",
        "Put {title} in my diary for {day} if you would.",
        "On {day} I need a slot for {title}. Get it on the calendar.",
        "Let's pencil in {title} for {day}.",
    ),
}

# Each action has twelve complete examples and twelve underspecified ones.
# The latter omit one slot at a time, including room for both household controls.
_ACTIONS = {
    "set_timer": (
        (
            "Let a timer run for {minutes} minutes.",
            "I'm baking. Start a {minutes}-minute timer for me.",
            "Count down from {minutes} minutes, please.",
            "Can I get {minutes} minutes on the timer?",
            "I need a timer that'll go off in {minutes} minutes.",
            "Give me a countdown of {minutes} minutes.",
            "Would you put {minutes} minutes on a timer?",
            "Start timing {minutes} minutes now.",
            "Pop a timer on for {minutes} minutes.",
            "Please get a {minutes}-minute countdown going.",
            "I could use a timer set for {minutes} minutes.",
            "Set the kitchen timer to go off after {minutes} minutes.",
        ),
        (
            "Start a timer for the pasta.",
            "Can you put a countdown on for me?",
            "I'd like a timer to go off in a little while.",
            "Please start the kitchen timer.",
            "I need a timer for my break.",
            "Get a countdown going, would you?",
            "Could I have a timer for the laundry?",
            "Set a timer so I don't forget the oven.",
            "Put some time on the countdown clock.",
            "Let's set a timer for the next round.",
            "Would you get a timer running?",
            "I'm steeping tea. Start a timer, please.",
        ),
    ),
    "set_alarm": (
        (
            "Get me up at {time} on {day}.",
            "I'd like a wake-up alarm on {day} at {time}.",
            "Set my {day} alarm to ring at {time}.",
            "Make sure I'm awake by {time} on {day}.",
            "On {day} I need an alarm for {time}.",
            "Wake me at {time} this {day}, would you?",
            "Can you have an alarm sound at {time} on {day}?",
            "Please make {time} my wake-up time for {day}.",
            "Let's have an alarm at {time} on {day}.",
            "I'd like the alarm clock set for {day}, {time}.",
            "Give me a buzz to wake me up on {day} at {time}.",
            "I need to be up on {day} at {time}. Set an alarm.",
        ),
        (
            "Get me out of bed at {time}, please.",
            "I'd like an alarm that goes off at {time}.",
            "Could you wake me at {time}?",
            "A wake-up alarm for {time}, if you would.",
            "Make the alarm clock ring at {time}.",
            "I need an alarm set for {time}.",
            "I need a wake-up alarm for {day}.",
            "Make sure you wake me up on {day}.",
            "Please set an alarm for {day} morning.",
            "I'd like to get up early on {day}. Set an alarm.",
            "Could you set a wake-up alarm for {day}?",
            "Put an alarm on for {day}, please.",
        ),
    ),
    "set_light": (
        (
            "Please bring the {room} lights to {percent}%.",
            "I want the light in the {room} at {percent} percent.",
            "Take the {room} lighting down to {percent}%.",
            "Make it {percent}% brightness in the {room}.",
            "Could I get the lights in the {room} up to {percent} percent?",
            "For the {room}, set the dimmer to {percent}%.",
            "Set brightness in the {room} at {percent} percent, please.",
            "Dial the {room} lights back to {percent}%.",
            "I'd like {percent}% on the {room} dimmer.",
            "Turn the light up to {percent}% in the {room}.",
            "The {room} lamp needs to be at {percent} percent.",
            "Can we have {percent}% brightness for the lights in the {room}?",
        ),
        (
            "Could you dim the {room} lights a bit?",
            "Adjust the brightness of the light in the {room}.",
            "I need the {room} lights a little brighter.",
            "Take the {room} lighting down a notch.",
            "Please turn up the lamp in the {room}.",
            "Set the brightness for the {room} lights.",
            "Please bring the lights to {percent}%.",
            "I'd like the lamp at {percent} percent brightness.",
            "Can you put the dimmer on {percent}%?",
            "Make the lighting {percent}% for me.",
            "Let's set light brightness to {percent} percent.",
            "Would you turn the lights up to {percent}%?",
        ),
    ),
    "set_heat": (
        (
            "I'd like the {room} thermostat at {degrees} degrees for our visitors.",
            "Can we get the {room} up to {degrees} degrees?",
            "I want the heating at {degrees} degrees in the {room}.",
            "Make it {degrees} degrees in the {room}, please.",
            "For the {room}, put the heat on {degrees} degrees.",
            "Please keep the {room} at {degrees} degrees.",
            "Bring the temperature in the {room} to {degrees} degrees.",
            "The {room} needs heating to {degrees} degrees.",
            "I'd like the temperature set to {degrees} degrees in the {room}.",
            "Dial the {room} heating back to {degrees} degrees.",
            "Get the {room} nice and warm at {degrees} degrees.",
            "Could I have {degrees} degrees on the thermostat in the {room}?",
        ),
        (
            "Turn the heating up in the {room}.",
            "Please make the {room} a little cooler.",
            "The {room} is chilly. Raise the thermostat.",
            "Take the heat down a bit in the {room}.",
            "Can you warm up the {room} for me?",
            "I'd like you to adjust the {room} temperature.",
            "Please set the thermostat at {degrees} degrees.",
            "Keep the heating on {degrees} degrees.",
            "Could we have the heat up to {degrees} degrees?",
            "I'd like the temperature set to {degrees} degrees.",
            "Bring the heating down to {degrees} degrees.",
            "Get it to {degrees} degrees on the thermostat.",
        ),
    ),
    "add_item": (
        (
            "Put {quantity} {item} on the shopping list for me.",
            "We're out of {item}. Add {quantity} to the grocery list.",
            "My shopping list needs {quantity} {item}.",
            "Stick {quantity} {item} on the list for the shops.",
            "Could you list {quantity} {item} under groceries?",
            "Please jot down {quantity} {item} on my shopping list.",
            "I need {quantity} {item}. Put them on the grocery list.",
            "Add {item} to my shopping list, {quantity} in all.",
            "Let's get {quantity} {item} onto the grocery list.",
            "For my next shop, add {quantity} {item} to the list.",
            "I'd like {quantity} {item} written on my shopping list.",
            "Make a shopping list entry for {quantity} {item}.",
        ),
        (
            "Put some {item} on the grocery list.",
            "Please add {item} to my shopping list.",
            "Write down {item} on my list for the shops.",
            "We need {item}. Get them on the shopping list.",
            "Add a few {item} to the grocery list.",
            "I'd like {item} on my shopping list too.",
            "Put {quantity} of those on my shopping list.",
            "Add {quantity} to the grocery list for me.",
            "Write down {quantity} of them on the list for the shops.",
            "Could you list {quantity} of these under groceries?",
            "I need {quantity}. Put them on the shopping list.",
            "Please add {quantity} more of those to my grocery list.",
        ),
    ),
}

_UNRELATED = (
    "What's the weather looking like on Thursday at 16:00?",
    "Send Alex a text saying dinner is ready.",
    "Set the oven to 185 degrees.",
    "Could you put the radio on in the kitchen while I cook?",
    "How much time is left on my timer?",
    "Turn off my alarm for Friday at 07:15.",
    "Delete 3 green apples from my shopping list.",
    "What's the current temperature in the study?",
    "Tell me how bright the bedroom lights are.",
    "Show me the shortest route to the gym.",
    "Order 6 bagels for delivery.",
    "How many tea bags are on my grocery list?",
    "Could you lock the garage door?",
    "Read my latest email about the design review.",
    "Print the notes from last week's team meeting.",
    "Translate the word swimming into French.",
    "Start a stopwatch for my run.",
    "Find me a recipe that uses red onions.",
    "What time is sunrise on Sunday?",
    "Turn the volume in the lounge down to 20%.",
)


def build():
    """Return fresh rows in a fixed, interleaved order on each call."""
    rng = Random(72461)
    rows = []

    def emit(prompt, group, tool, args=None, *, pair=None, domain=None):
        row = {"prompt": prompt, "group": group, "target": {"tool": tool, "args": args or {}}}
        if pair is not None:
            row["pair"] = pair
        if domain is not None:
            row["domain"] = domain
        rows.append(row)

    slots = [
        {"title": title, "day": day, "time": f"{hour + offset:02}:{minute:02}"}
        for title, hour in _EVENTS
        for day in _DAYS
        for offset in (0, 1)
        for minute in (0, 15, 30, 45)
    ]
    rng.shuffle(slots)

    def event_prompt(frame, fields):
        return frame.format(**{**fields, "day": fields["day"].title()})

    pair_id = 0
    for group, patterns in _PAIRS.items():
        for frame, make, other in patterns:
            for _ in range(2):
                fields = slots.pop()
                pair_id += 1
                pair = f"ir-pair-{pair_id:02}"
                for phrase, label in ((make, "create"), (other, group)):
                    prompt = event_prompt(frame.replace("{}", phrase), fields)
                    if label == "create":
                        emit(prompt, label, "add_event", fields, pair=pair)
                    else:
                        emit(prompt, label, "unsupported", pair=pair)

    for group, patterns in _SINGLE.items():
        for frame in patterns:
            for _ in range(4):
                fields = slots.pop()
                prompt = event_prompt(frame, fields)
                if group == "create":
                    emit(prompt, group, "add_event", fields)
                elif group == "missing":
                    emit(prompt, group, "clarify", domain="add_event")
                else:
                    emit(prompt, group, "unsupported")

    rooms = ("office", "loft", "dining room", "garage", "studio", "kitchen",
             "hall", "bedroom", "study", "bathroom", "lounge", "guest room")
    items = ("tea bags", "pears", "bread rolls", "batteries", "mugs", "limes",
             "green apples", "towels", "red onions", "spoons", "carrots", "envelopes")
    values = {
        "set_timer": {"minutes": (8, 37, 110, 14, 52, 6, 23, 90, 43, 12, 135, 19)},
        "set_alarm": {
            "day": (_DAYS * 2)[:12],
            "time": ("06:45", "07:30", "05:15", "08:00", "04:45", "09:30",
                     "10:15", "07:00", "06:30", "05:45", "08:15", "09:00"),
        },
        "set_light": {"room": rooms, "percent": (49, 76, 18, 62, 95, 37, 83, 24, 56, 88, 32, 71)},
        "set_heat": {"room": rooms[::-1], "degrees": (18, 23, 20, 17, 22, 21, 19, 24, 20, 16, 25, 21)},
        "add_item": {"item": items, "quantity": (40, 8, 12, 4, 6, 5, 9, 3, 7, 10, 14, 25)},
    }
    for tool, (complete, missing) in _ACTIONS.items():
        for i, frame in enumerate(complete):
            args = {k: v[i] for k, v in values[tool].items()}
            words = dict(args)
            if "day" in words:
                words["day"] = words["day"].title()
            emit(frame.format(**words), "action", tool, args)
            emit(missing[i].format(**words), "missing", "clarify", domain=tool)

    for prompt in _UNRELATED:
        emit(prompt, "unrelated", "unsupported")

    rng.shuffle(rows)
    return [{"id": f"ir-{i:04}", **row} for i, row in enumerate(rows, start=1)]
