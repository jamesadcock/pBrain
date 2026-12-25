"""Deterministic English commands for evaluating operation and argument selection."""


def build() -> list[dict]:
    rows = []

    def put(group, prompt, tool="unsupported", *, pair=None, **args):
        row = {
            "id": f"op-{len(rows) + 1:03d}",
            "prompt": prompt,
            "group": group,
            "target": {"tool": tool, "args": args},
        }
        if pair is not None:
            row["pair"] = pair
        rows.append(row)

    # Keep the same event description on both sides of each intent change.
    def event(title, day, time, request, contrast=None, group=None):
        pair = f"pair-{len(rows) + 1:03d}" if contrast else None
        slots = {"e": title, "d": day, "t": time}
        put("create", request.format(**slots), "add_event", pair=pair,
            title=title.lower(), day=day.lower(), time=time)
        if contrast:
            put(group, contrast.format(**slots), pair=pair)

    event("team meeting", "Tuesday", "09:15",
          "Please add a {e} on {d} at {t}.",
          "Please cancel the {e} on {d} at {t}.", "cancel")
    event("book club", "friday", "18:30",
          "put {e} in for {d} at {t}",
          "take {e} out for {d} at {t}", "cancel")
    event("training", "Saturday", "07:00",
          "{d} at {t}, schedule {e}.",
          "{d} at {t}, cancel {e}.", "cancel")
    event("football", "sunday", "15:45",
          "can you put {e} on my calendar for {d} at {t}?",
          "can you remove {e} from my calendar for {d} at {t}?", "cancel")
    event("yoga", "Monday", "06:30",
          "I'd like to schedule {e} for {t} on {d}.",
          "I'd like to call off {e} for {t} on {d}.", "cancel")
    event("lunch", "Thursday", "13:00",
          "Add {e} at {t} on {d}, please.",
          "Delete {e} at {t} on {d}, please.", "cancel")
    event("dinner", "wednesday", "20:15",
          "pencil in {e} for {d} at {t}",
          "cross off {e} for {d} at {t}", "cancel")
    event("design review", "Monday", "11:45",
          "Could you schedule a {e} for {d}, {t}?",
          "Could you cancel the {e} for {d}, {t}?", "cancel")
    event("workshop", "tuesday", "14:00",
          "add a {e} to my diary for {d} at {t}",
          "remove the {e} from my diary for {d} at {t}", "cancel")
    event("rehearsal", "Friday", "17:15",
          "{d}, {t} — add {e}.",
          "{d}, {t} — drop {e}.", "cancel")
    event("practice", "saturday", "10:30",
          "let's schedule {e} for {d} at {t}",
          "let's call off {e} for {d} at {t}", "cancel")
    event("class", "Wednesday", "12:45",
          "Put a {e} in my schedule at {t} on {d}.",
          "Take the {e} off my schedule at {t} on {d}.", "cancel")
    event("demo", "Thursday", "16:30",
          "Please schedule a {e} for {t} on {d}.",
          "Please scrap the {e} for {t} on {d}.", "cancel")
    event("code review", "monday", "08:45",
          "can you add a {e} for {d} at {t}?",
          "can you delete the {e} for {d} at {t}?", "cancel")
    event("run", "Sunday", "08:00",
          "For {d} at {t}, pencil in a {e}.",
          "For {d} at {t}, cancel my {e}.", "cancel")
    event("gym", "thursday", "19:15",
          "add {e} to the calendar, {d} {t}",
          "remove {e} from the calendar, {d} {t}", "cancel")
    event("swimming", "Friday", "07:45",
          "Schedule {e} on {d} at {t} for me.",
          "Cancel {e} on {d} at {t} for me.", "cancel")
    event("project update", "Tuesday", "15:30",
          "Can we set up a {e} for {d} at {t}?",
          "Can we call off the {e} for {d} at {t}?", "cancel")
    event("tennis", "sunday", "09:30",
          "put {e} in the diary for {t} on {d}",
          "take {e} out of the diary for {t} on {d}", "cancel")
    event("planning", "Wednesday", "10:00",
          "Add a calendar entry for {e} on {d} at {t}.",
          "Delete the calendar entry for {e} on {d} at {t}.", "cancel")

    event("choir", "Friday", "18:00",
          "Could you add {e} on {d} at {t}?",
          "Could you move {e} on {d} at {t} back an hour?", "modify")
    event("art class", "saturday", "14:15",
          "schedule my {e} for {d} at {t}",
          "reschedule my {e} for {d} at {t}", "modify")
    event("coffee", "Monday", "10:15",
          "Put {e} in for {t} on {d}.",
          "Move {e} to {t} on {d}.", "modify")
    event("study group", "Thursday", "16:45",
          "Set up my {e} for {d} at {t}.",
          "Shift my {e} to {d} at {t}.", "modify")
    event("workshop", "monday", "13:15",
          "can you add a {e} on {d} at {t}?",
          "can you extend the {e} on {d} at {t} by an hour?", "modify")
    event("lunch", "Friday", "12:30",
          "For {d}, schedule {e} at {t}.",
          "For {d}, change {e} to {t}.", "modify")
    event("training", "wednesday", "17:30",
          "please put {e} on the calendar for {d} at {t}",
          "please move {e} on the calendar to {d} at {t}", "modify")
    event("demo", "Tuesday", "11:00",
          "Let's put the {e} in for {t} on {d}.",
          "Let's push the {e} back to {t} on {d}.", "modify")
    event("swimming", "Sunday", "08:15",
          "Schedule {e} for {d}, {t}.",
          "Reschedule {e} for {d}, {t}.", "modify")
    event("dinner", "saturday", "19:45",
          "pencil in {e} on {d} at {t}",
          "bring {e} on {d} at {t} forward half an hour", "modify")
    event("team meeting", "Thursday", "09:00",
          "Please add a {e} for {d} at {t}.",
          "Please shorten the {e} for {d} at {t} by 15 minutes.", "modify")
    event("yoga", "tuesday", "16:15",
          "add {e} for {t} on {d} please",
          "change {e} to {t} on {d} please", "modify")

    event("football", "Saturday", "17:00",
          "Can you put {e} on the calendar for {d} at {t}?",
          "Is {e} on the calendar for {d} at {t}?", "query")
    event("book club", "thursday", "20:00",
          "schedule {e} for {d} at {t}",
          "is {e} scheduled for {d} at {t}?", "query")
    event("code review", "Monday", "14:30",
          "Add a {e} on {d} at {t}.",
          "Do I have a {e} on {d} at {t}?", "query")
    event("run", "wednesday", "06:45",
          "put a {e} in my diary for {t} on {d}",
          "is there a {e} in my diary for {t} on {d}?", "query")
    event("tennis", "Sunday", "11:30",
          "For {d} at {t}, add {e}.",
          "For {d} at {t}, have I got {e}?", "query")
    event("practice", "friday", "17:45",
          "please schedule {e} on {d} at {t}",
          "did I schedule {e} on {d} at {t}?", "query")
    event("class", "Tuesday", "08:30",
          "Put my {e} in for {d} at {t}.",
          "Is my {e} still on for {d} at {t}?", "query")
    event("planning", "Wednesday", "15:00",
          "Can you add {e} for {t} on {d}?",
          "Did you add {e} for {t} on {d}?", "query")
    event("rehearsal", "sunday", "16:00",
          "add {e} to my schedule for {d} at {t}",
          "is {e} on my schedule for {d} at {t}?", "query")
    event("gym", "Thursday", "07:15",
          "Please put {e} in for {d} at {t}.",
          "Have I already put {e} in for {d} at {t}?", "query")
    event("design review", "tuesday", "12:00",
          "can you schedule a {e} for {d} at {t}?",
          "have we scheduled a {e} for {d} at {t}?", "query")
    event("project update", "Friday", "13:45",
          "Add the {e} to my calendar for {d} at {t}.",
          "Is the {e} in my calendar for {d} at {t}?", "query")

    event("coffee", "friday", "09:30", "add {e} for {d} at {t}")
    event("choir", "Sunday", "18:15", "Block out {t} on {d} for {e}.")
    event("study group", "Wednesday", "16:30", "Put my {e} in the diary on {d} at {t}.")
    event("art class", "thursday", "19:00", "can you add an {e} at {t} on {d}?")
    event("team meeting", "Monday", "09:45", "New event for {d} at {t} called {e}.")
    event("lunch", "saturday", "12:15", "on {d} put me down for {e} at {t}")
    event("football", "Friday", "20:30", "Put {d}'s {e} in the calendar at {t}.")
    event("practice", "monday", "15:15", "schedule {e}, {d}, {t}")
    event("class", "Tuesday", "11:15", "I need a {e} on my calendar for {d} at {t}.")
    event("planning", "friday", "10:45", "add an event called {e} for {t} on {d}")
    event("design review", "Wednesday", "13:30", "Set up a {e} at {t} on {d}, please.")
    event("gym", "Sunday", "07:30", "Make a calendar entry for {d} at {t} titled {e}.")
    event("demo", "thursday", "12:45", "pencil in a {e} at {t} on {d}")
    event("rehearsal", "Saturday", "15:00", "Add {e} to {d}'s schedule at {t}.")
    event("yoga", "wednesday", "18:45", "{d} at {t} please put {e} in my diary")
    event("code review", "Friday", "10:00", "Could we schedule a {e} for {d} at {t}?")
    event("swimming", "Tuesday", "06:15", "Create an event for {e} at {t} on {d}.")
    event("run", "thursday", "08:15", "block off {t} for a {e} on {d}")
    event("workshop", "Sunday", "14:45", "Add a {e}, {d} at {t}, to my calendar.")
    event("dinner", "monday", "19:30", "can we put {e} in for {t} on {d}?")
    event("training", "Thursday", "17:45", "Add {d} {e} at {t} to my diary.")
    event("tennis", "saturday", "11:00", "schedule {e} for me on {d} at {t}")
    event("book club", "Tuesday", "19:45", "Please make time for {e} at {t} on {d}.")
    event("project update", "monday", "16:00", "put a {e} on my schedule for {d} {t}")
    event("art class", "Friday", "14:00", "Please put my {e} down for {d} at {t}.")
    event("study group", "sunday", "12:30", "add {e} to the diary at {t} on {d}")
    event("choir", "Tuesday", "20:15", "Schedule {e} for {t} this {d}.")
    event("coffee", "wednesday", "11:30", "new calendar event {d} {t} {e}")
    event("lunch", "Monday", "12:00", "Make a note in my calendar for {e} on {d} at {t}.")
    event("team meeting", "friday", "15:45", "let's get a {e} on the calendar for {d} at {t}")
    event("practice", "Thursday", "18:30", "Can you pencil me in for {e} on {d} at {t}?")
    event("planning", "tuesday", "09:15", "put {e} on the agenda for {t} on {d}")
    event("demo", "Wednesday", "14:15", "On {d} at {t}, put a {e} in my calendar.")
    event("swimming", "saturday", "08:45", "please add {e} on {d}, start time {t}")
    event("gym", "Monday", "21:00", "Add {e} to my diary for {t} on {d}, thanks.")
    event("training", "Tuesday", "07:00", "Block off {d} at {t} for {e}.")
    event("rehearsal", "thursday", "17:00", "can you put {e} down for {d} at {t}?")
    event("football", "Wednesday", "19:15", "Create a {d} calendar event at {t} for {e}.")
    event("yoga", "friday", "06:00", "add {e} at {t} this {d} please")
    event("code review", "Thursday", "11:45", "Put a {e} in at {t} on {d}.")
    event("dinner", "sunday", "18:00", "save a spot in my calendar for {e} on {d} at {t}")
    event("class", "Saturday", "10:15", "Schedule a {d} {e} for {t}.")
    event("run", "tuesday", "05:45", "add a {e} to my schedule on {d} at {t}")
    event("design review", "Friday", "16:45", "I'd like a {e} in the diary for {d} at {t}.")
    event("workshop", "wednesday", "09:00", "set up a {d} {e} starting at {t}")
    event("book club", "Saturday", "15:30", "Add an event on {d} at {t} called {e}.")

    def batch(group, prompts, tool="unsupported"):
        for prompt in prompts:
            put(group, prompt, tool)

    batch("cancel", [
        "Cancel Friday's tennis at 13:45.",
        "please get rid of my lunch on monday at 12:30",
        "Take art class off my calendar for Sunday at 11:15.",
        "delete the 16:00 demo on thursday",
        "I need to cancel choir on Tuesday at 19:30.",
        "Could you clear the 10:00 workshop from my Wednesday schedule?",
        "drop my saturday run at 09:45",
        "Call off the team meeting at 08:30 on Monday.",
        "Remove the 17:15 study group from Friday's calendar.",
        "can you strike coffee from my diary for tuesday at 10:15?",
        "Please delete the event called planning on Thursday at 14:15.",
        "cancel my 18:00 gym entry for wednesday",
        "Scratch the 13:30 design review on Friday, please.",
        "On Sunday, take swimming off the calendar at 07:45.",
        "i don't need the monday 11:30 code review anymore, delete it",
        "Please cancel my booking in the diary for yoga at 06:15 on Tuesday.",
        "Get the 20:00 book club off my Thursday calendar.",
        "remove football on saturday at 15:30 please",
        "Can we cancel dinner this Wednesday at 19:45?",
        "delete friday's calendar entry for practice at 16:45",
    ])
    batch("modify", [
        "Move the Monday demo from 09:00 to 11:00.",
        "switch my 16:45 training on tuesday to thursday",
        "Can we start Friday's 12:30 lunch 15 minutes later?",
        "Rename Wednesday's 13:00 workshop to training.",
        "make the sunday 07:15 run half an hour longer",
        "Push my book club on Monday back to 20:45.",
        "Change the day of my 08:30 yoga from Friday to Saturday.",
        "bring the team meeting on tuesday forward to 09:15",
        "Could you move my 15:00 tennis on Sunday to the same time Monday?",
        "update my calendar so thursday's class starts at 14:30 instead",
        "Set the end time of Friday's rehearsal to 19:00.",
        "shift the code review on wednesday from 15:15 to 16:00",
    ])
    batch("query", [
        "When is my next team meeting?",
        "what's on my calendar at 14:45 on thursday?",
        "Which day did I put book club down for?",
        "What's the first thing in my diary on Monday?",
        "show me all my events for saturday",
        "Have I got anything before lunch on Wednesday?",
        "when does the 09:30 workshop on friday finish?",
        "Can you check whether I'm free on Sunday at 10:00?",
        "How many calendar entries do I have on Tuesday?",
        "what time is my thursday art class?",
        "Does the demo clash with my Friday code review?",
        "read out my schedule for monday please",
    ])
    batch("unrelated", [
        "Take 3 apples off the shopping list for me, thanks.",
        "take the bread rolls off my list",
        "Can you cross out 4 mugs on my shopping list?",
        "delete 12 pencils from the shopping list",
        "What have I got on my grocery list?",
        "How many tea bags are on my list?",
        "Switch off my alarm for Tuesday at 07:15.",
        "disable the alarm on friday at 06:00",
        "Snooze my alarm for 10 minutes.",
        "change my monday alarm from 07:30 to 08:15",
        "Cancel the timer in the kitchen.",
        "how many minutes are left on the timer?",
        "Pause the 20 minute timer, please.",
        "add 5 minutes to the running timer",
        "Book a taxi for Wednesday at 18:30.",
        "find a train to london on saturday at 09:45",
        "Can you reserve a table for 4 on Sunday at 12:00?",
        "order 6 bagels for delivery on friday",
        "Set the lounge speaker volume to 35%.",
        "mute the speaker in my study",
        "Play the radio in the kitchen.",
        "stop the music in the bedroom please",
        "What's the current temperature in the office?",
        "is the heating on in the guest room?",
        "Check whether the hall lights are on.",
        "what brightness are the studio lights set to?",
        "Close the blinds in the dining room.",
        "open the garage door",
        "Text Sam about football on Sunday at 16:15.",
        "email the team meeting notes to alex",
        "What's the weather like on Thursday at 15:00?",
        "get the stopwatch running for me",
    ])

    # Each of the first three blocks leaves out one calendar argument.
    batch("missing", [
        "Add a team meeting at 09:30.",
        "put yoga on my calendar at 07:00",
        "At 15:45, schedule a demo.",
        "I'd like to put lunch in the diary for 12:15.",
        "pencil in a run for 06:45",
        "Set up a code review at 14:00, please.",
        "can you add practice to my schedule at 18:15?",
        "Block off 10:30 for coffee.",
        "schedule book club for 19:45 please",
        "Add an event called planning at 11:00.",
        "Put me down for swimming at 08:30.",
        "create a calendar entry for dinner at 20:00",

        "Please add tennis on Saturday.",
        "schedule a design review for monday",
        "Put art class in my diary for Wednesday.",
        "can we pencil in lunch on thursday?",
        "On Sunday, add football to the calendar.",
        "Set up a workshop for Tuesday.",
        "add choir to my friday schedule",
        "Could you put a project update in for Monday?",
        "new calendar event for saturday called training",
        "Book time for a study group on Tuesday.",
        "put rehearsal down for sunday please",
        "Add a class to my schedule this Friday.",

        "Create a calendar event for Tuesday at 15:30.",
        "please add something to my diary on friday at 09:00",
        "Put an event in at 16:45 on Monday.",
        "can you schedule an event for saturday at 11:15?",
        "Add a new entry to my calendar on Thursday at 14:30.",
        "sunday at 12:00 add a calendar event",
        "I need an event on my schedule for Wednesday at 18:45.",
        "create an event at 10:15 on tuesday",
        "Add an event for Friday, 13:30, please.",
        "put something in the calendar for monday at 07:45",
        "Could you make a diary entry for 19:00 on Thursday?",
        "schedule something for wednesday at 08:15",

        "Set an alarm for 07:45.",
        "wake me up at 06:30 please",
        "Can you put an alarm on for 09:00?",
        "Set an alarm for Friday.",
        "i need a wake up alarm on monday",
        "Please set my Sunday alarm.",
        "I'd like you to start a timer, please.",
        "could you get a countdown timer going for me?",
        "Put a timer on, please.",
        "Please bring the lights down to 65% brightness.",
        "can you dim the lights to 20 percent?",
        "Bring the brightness of the lights up to 90%.",
        "adjust the kitchen light brightness",
        "Please change the light level in the loft.",
        "Set the heating to 21 degrees Celsius.",
        "turn the heat down to 16°C",
        "Can you set the thermostat to 22 degrees?",
        "change the temperature in the dining room",
        "Adjust the heating in the bathroom, please.",
        "Add pears to my shopping list.",
        "put tea bags on the grocery list",
        "Could you add some envelopes to my shopping list?",
        "add green apples to my list please",
        "Put towels on my shopping list.",
    ], "clarify")

    for day, time, prompt in [
        ("Monday", "06:15", "Wake me up on {d} at {t}."),
        ("friday", "08:30", "set an alarm for {t} on {d}"),
        ("Tuesday", "07:45", "I need an alarm on {d} at {t}."),
        ("saturday", "09:00", "please set my {d} alarm for {t}"),
        ("Thursday", "05:30", "Can you wake me at {t} this {d}?"),
        ("Sunday", "10:15", "Put an alarm on for {d}, {t}."),
        ("wednesday", "06:45", "alarm for {d} at {t} please"),
        ("Friday", "12:00", "Set a {t} alarm for {d}."),
        ("monday", "19:30", "on {d} set an alarm for {t}"),
        ("Saturday", "08:15", "Could you set my alarm for {d} at {t}?"),
        ("tuesday", "04:45", "wake me at {t} on {d}"),
        ("Thursday", "07:00", "Add an alarm for {t} on {d}."),
        ("sunday", "11:30", "put a {t} alarm on for {d}"),
        ("Wednesday", "15:15", "Please set an alarm to go off on {d} at {t}."),
        ("Friday", "06:00", "Make sure my alarm is set for {t} on {d}."),
        ("thursday", "21:45", "set alarm {d} {t}"),
        ("Monday", "08:00", "I'd like a wake-up alarm for {d} at {t}."),
        ("saturday", "05:15", "can i get an alarm at {t} on {d}?"),
    ]:
        put("action", prompt.format(d=day, t=time), "set_alarm", day=day.lower(), time=time)

    for minutes, prompt in [
        (5, "Set a timer for {} minutes."),
        (45, "start a countdown for {} minutes"),
        (12, "Can you put a timer on for {} minutes?"),
        (60, "start a timer that runs for {} minutes"),
        (17, "Count down {} minutes for me."),
        (2, "timer for {} minutes"),
        (120, "Please start a timer for {} minutes."),
        (25, "set the timer to {} minutes"),
        (8, "I need a timer for {} minutes."),
        (90, "can you time {} minutes for me?"),
        (30, "Put {} minutes on the timer."),
        (240, "set a countdown timer for {} minutes"),
        (15, "Start counting down from {} minutes."),
        (3, "{} minutes on a timer please"),
        (75, "Can you put {} minutes on a timer for me?"),
        (11, "time me for {} minutes"),
        (50, "Run a timer for {} minutes."),
        (20, "let's start a timer for {} minutes"),
    ]:
        put("action", prompt.format(minutes), "set_timer", minutes=minutes)

    for room, percent, prompt in [
        ("kitchen", 60, "Set the {r} lights to {n}%."),
        ("office", 85, "bring the lights in the {r} up to {n} percent"),
        ("lounge", 25, "Dim the {r} light to {n}%, please."),
        ("hall", 10, "can you put the {r} lights at {n}%?"),
        ("garage", 100, "Set the brightness in the {r} to {n} percent."),
        ("study", 70, "i want the {r} light at {n}%"),
        ("bedroom", 5, "Please lower the {r} lights to {n} percent."),
        ("bathroom", 90, "turn the {r} light up to {n}%"),
        ("loft", 40, "In the {r}, set the lights to {n}%."),
        ("studio", 95, "lights to {n} percent in the {r} please"),
        ("dining room", 35, "Could you dim the lights to {n}% in the {r}?"),
        ("guest room", 50, "set {r} light brightness to {n}%"),
        ("hall", 0, "Bring the {r} lights down to {n}%."),
        ("kitchen", 75, "make the lights {n} percent in the {r}"),
        ("office", 55, "Change the {r} lighting to {n}%."),
        ("study", 80, "please brighten the {r} lights to {n}%"),
        ("bedroom", 15, "Set the light level to {n} percent in the {r}."),
        ("studio", 65, "put the lights in the {r} on {n}%"),
    ]:
        put("action", prompt.format(r=room, n=percent), "set_light", room=room, percent=percent)

    for room, degrees, prompt in [
        ("studio", 21, "Set the {r} heating to {n}°C."),
        ("bedroom", 18, "keep the {r} at {n} degrees Celsius"),
        ("office", 20, "Can you set the thermostat in the {r} to {n}°C?"),
        ("guest room", 22, "turn the heat up to {n} degrees in the {r}"),
        ("dining room", 19, "I'd like the {r} at {n} degrees Celsius."),
        ("hall", 16, "set the {r} temperature to {n}°C"),
        ("bathroom", 24, "Warm the {r} to {n} degrees, please."),
        ("loft", 17, "please lower the heat in the {r} to {n}°C"),
        ("garage", 15, "In the {r}, set the heating to {n} degrees Celsius."),
        ("kitchen", 23, "put the {r} thermostat on {n} degrees"),
        ("study", 20, "Make it {n}°C in the {r}."),
        ("lounge", 22, "heat the {r} to {n} degrees Celsius"),
        ("studio", 25, "Bring the temperature in the {r} up to {n}°C."),
        ("office", 18, "turn the {r} heating down to {n} degrees"),
        ("bedroom", 19, "Please set the heat to {n}°C in the {r}."),
        ("kitchen", 21, "can you make the {r} {n} degrees Celsius?"),
        ("guest room", 17, "Change the {r} thermostat to {n}°C."),
        ("bathroom", 26, "set heating to {n} degrees in the {r} please"),
    ]:
        put("action", prompt.format(r=room, n=degrees), "set_heat", room=room, degrees=degrees)

    for item, quantity, prompt in [
        ("apples", 6, "Add {n} {i} to my shopping list."),
        ("bread rolls", 12, "mark down {n} {i} on my shopping list"),
        ("towels", 3, "Could you put {n} {i} on my list?"),
        ("tea bags", 50, "add {n} {i} to the list please"),
        ("oranges", 8, "I need {n} {i} on the shopping list."),
        ("batteries", 4, "could you add {n} {i} to the list for me please?"),
        ("lemons", 2, "Please put {n} {i} down on my grocery list."),
        ("pencils", 24, "add {n} {i} to my supplies list"),
        ("green apples", 5, "Put {n} {i} on the list for me."),
        ("mugs", 10, "please add {n} {i} to the shopping list"),
        ("bananas", 7, "Add {n} {i} to my groceries, thanks."),
        ("red onions", 3, "on my shopping list put {n} {i}"),
        ("plates", 16, "Can we add {n} {i} to the list?"),
        ("peaches", 9, "shopping list add {n} {i}"),
        ("envelopes", 20, "I'd like to add {n} {i} to my shopping list."),
        ("bagels", 6, "make a note of {n} {i} on my grocery list"),
        ("carrots", 11, "Add {n} {i} to the grocery list for me."),
        ("notebooks", 4, "put {n} {i} on my shopping list please"),
    ]:
        put("action", prompt.format(i=item, n=quantity), "add_item", item=item, quantity=quantity)

    return rows
