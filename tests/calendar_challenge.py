"""Independent synthetic commands for evaluating calendar and household tools."""


def build() -> list[dict]:
    """Return a fresh, deterministic set of commands and their expected calls."""
    rows = []

    def emit(tool, text, **args):
        rows.append({
            "id": f"calendar-challenge-{len(rows) + 1:03d}",
            "prompt": text.format(**args),
            "target": {"tool": tool, "args": args},
        })

    def event(title, day, time, text):
        emit("add_event", text, title=title, day=day, time=time)

    event("team meeting", "thursday", "10:15", "add {title} on {day} at {time}")
    event("swimming", "tuesday", "07:30", "put {title} in my diary for {day} at {time}")
    event("code review", "friday", "15:45", "on {day} at {time} schedule a {title}")
    event("choir", "wednesday", "19:00", "pencil me in for {title} at {time} on {day}")
    event("study group", "monday", "18:15", "block out {time} on {day} for {title}")
    event("art class", "saturday", "11:30", "can you add {title} to my calendar for {day} at {time}")
    event("run", "sunday", "08:45", "set aside some time for a {title} on {day} at {time}")
    event("demo", "tuesday", "13:00", "schedule a {title} for {time} on {day}")
    event("coffee", "wednesday", "09:30", "put {day} at {time} down for {title}")
    event("rehearsal", "thursday", "18:45", "add a calendar entry for {title} on {day} at {time}")
    event("design review", "monday", "14:15", "book {time} on {day} in my diary for {title}")
    event("tennis", "friday", "17:30", "please schedule {title} for {day} at {time}")
    event("lunch", "saturday", "12:45", "i need {title} on my calendar at {time} on {day}")
    event("gym", "monday", "06:30", "add to my diary, {day} {time} {title}")
    event("book club", "sunday", "16:15", "can we put {title} down for {day} at {time}")
    event("training", "thursday", "08:00", "make a calendar entry for {day} at {time} called {title}")
    event("dinner", "tuesday", "20:15", "pencil in {title} for {time} on {day} please")
    event("yoga", "saturday", "07:45", "on {day} put {title} on the calendar at {time}")
    event("workshop", "friday", "11:00", "schedule {day} at {time} for a {title}")
    event("football", "sunday", "14:30", "i have {title} on {day} at {time}, add it to my diary")
    event("planning", "wednesday", "10:45", "save a slot on {day} at {time} for {title}")
    event("class", "tuesday", "09:15", "put {title} on my schedule for {day} at {time}")
    event("practice", "thursday", "17:00", "can you schedule {title} at {time} on {day}")
    event("project update", "monday", "16:30", "create an event called {title} for {day} at {time}")

    event("coffee", "friday", "08:15", "add {day} {time} {title} to my calendar")
    event("planning", "tuesday", "11:45", "let's schedule {title} on {day} at {time}")
    event("practice", "sunday", "15:30", "put me down for {title} on {day} at {time}")
    event("lunch", "wednesday", "13:15", "at {time} on {day} add {title} to my diary")
    event("design review", "thursday", "09:00", "add a {title} for {day} at {time} please")
    event("study group", "saturday", "14:45", "make room in my diary for {title} on {day} at {time}")
    event("team meeting", "monday", "12:00", "put a {title} on the calendar for {time} on {day}")
    event("demo", "friday", "16:15", "can you block {day} at {time} out for a {title}")
    event("gym", "wednesday", "19:30", "schedule {title} on {day} for {time}")
    event("book club", "thursday", "20:00", "add {title} to my schedule, {day} at {time}")
    event("training", "saturday", "10:30", "please put {day} {time} in the diary for {title}")
    event("rehearsal", "tuesday", "17:45", "i want to schedule {title} for {day} at {time}")
    event("art class", "sunday", "09:15", "enter {title} in my calendar at {time} on {day}")
    event("dinner", "friday", "19:45", "could you pencil in {title} on {day} at {time}")
    event("choir", "monday", "18:30", "save {day} at {time} for {title} in my calendar")
    event("yoga", "wednesday", "06:45", "slot in {title} at {time} on {day}")
    event("workshop", "tuesday", "15:00", "put a {title} in the diary on {day} for {time}")
    event("project update", "thursday", "14:30", "schedule a {title} on {day} at {time} for me")
    event("run", "saturday", "07:15", "add a {title} at {time} on {day} to the calendar")
    event("class", "monday", "10:00", "please add {title} for {time} on {day}")
    event("swimming", "sunday", "12:30", "put {title} in the calendar, {day} {time}")
    event("code review", "wednesday", "13:45", "i need a {title} scheduled for {day} at {time}")
    event("tennis", "tuesday", "18:00", "block off {time} for {title} on {day}")
    event("football", "friday", "20:30", "make an entry in my diary for {title} at {time} on {day}")

    event("gym", "thursday", "05:45", "can you schedule {day} {time} for {title}")
    event("class", "saturday", "16:00", "put {day} at {time} on the calendar as {title}")
    event("run", "wednesday", "21:15", "on {day} schedule a {title} for {time}")
    event("practice", "monday", "07:00", "add an event for {day} at {time} titled {title}")
    event("training", "friday", "12:15", "mark {day} at {time} in my diary for {title}")
    event("planning", "sunday", "19:15", "book a slot for {title} at {time} on {day} in my diary")
    event("lunch", "tuesday", "11:30", "pop {title} in my calendar for {day} at {time}")
    event("workshop", "thursday", "15:15", "please create a {title} event at {time} on {day}")
    event("coffee", "saturday", "10:45", "can you fit {title} into my schedule on {day} at {time}")
    event("demo", "monday", "09:45", "add a {title} on {day} for {time} to my diary")
    event("yoga", "sunday", "17:45", "schedule {title}, {day} at {time} please")
    event("dinner", "wednesday", "18:30", "put {title} down in the diary for {time} on {day}")

    # Each request leaves one argument unspecified.
    incomplete = (
        # Event without a time
        "add swimming to my diary on thursday",
        "schedule a team meeting for wednesday",
        "can you put yoga on the calendar for saturday",
        "on tuesday add a design review",
        "pencil in dinner for friday",
        "put me down for choir on monday",
        "block out some time on sunday for football",
        "i need a workshop scheduled on thursday",
        "add book club to my schedule for tuesday",
        "create an event called practice for wednesday",
        "put a run in my diary on saturday",
        "please schedule class for monday",
        "make a calendar entry for coffee on friday",
        # Event without a day
        "schedule a code review for 14:15",
        "put art class in the diary at 11:00",
        "add lunch to my calendar for 12:30",
        "at 16:45 put in a project update",
        "pencil me in for tennis at 09:00",
        "block off 19:15 for rehearsal",
        "can you schedule a demo at 10:45",
        "add study group at 17:30 to my diary",
        "put gym on my schedule at 06:15",
        "please add an event called planning at 13:45",
        "make a calendar entry for training at 08:30",
        "i need dinner on the calendar for 20:00",
        "book 15:15 in my diary for a team meeting",
        # Event without a title
        "add an event on saturday at 09:45",
        "put something in my calendar for tuesday at 16:00",
        "create a calendar entry for 08:15 on monday",
        "can you schedule an event at 11:30 on thursday",
        "on sunday at 14:45 add something to my diary",
        "i need an event on my calendar for friday at 17:15",
        "put a new event down for wednesday at 07:30",
        "make an entry in my diary at 12:00 on saturday",
        "schedule something for monday at 19:45",
        "please add a calendar event for 10:15 on tuesday",
        "at 18:30 on thursday put an event in my diary",
        "create an event for sunday at 13:00 please",
        "add something to my schedule for friday at 15:30",
        # Alarms, timers, lights, heating and shopping
        "could you put a wake up alarm on for wednesday",
        "could you wake me up at 06:45",
        "i need a wake up alarm on sunday",
        "set an alarm to ring at 08:00",
        "please set a monday alarm",
        "i'm ready now, start a countdown timer for me",
        "set a countdown timer for me",
        "can you get a timer going",
        "i need you to start a timer please",
        "adjust the brightness of the kitchen lights",
        "set the lights to 63 percent",
        "change the light level in the guest room",
        "can you set the light brightness to 22 percent",
        "set the heating to 19 degrees",
        "please adjust the temperature in the studio",
        "set the thermostat to 23 degrees for me",
        "change the heating setting in the lounge",
        "put green apples on my shopping list",
        "please add 14 of them to my grocery list",
        "add tea bags to the shopping list",
        "put 6 of those on my shopping list",
    )
    for text in incomplete:
        emit("clarify", text)

    other_tasks = (
        # Calendar queries and changes to existing events
        "when is book club on tuesday",
        "what have i got on my calendar for monday",
        "is my class at 14:00 on thursday",
        "check if i'm free on saturday at 11:15",
        "what comes after lunch on wednesday",
        "how long is the design review on friday",
        "show me my sunday schedule",
        "where is the team meeting on monday",
        "who is coming to the workshop on tuesday",
        "read out my calendar for thursday",
        "do i have anything before 09:30 on friday",
        "find the next rehearsal in my diary",
        "what time does football finish on saturday",
        "do choir and dinner overlap on wednesday",
        "count the events in my calendar for sunday",
        "is there a conflict with yoga on monday at 08:00",
        "show the details of the demo on thursday at 15:45",
        "which days do i have swimming in my diary",
        "how much free time do i have on tuesday",
        "is my run still on for sunday at 07:15",
        "cancel practice on thursday at 18:00",
        "remove the code review from my monday schedule",
        "delete the event at 16:15 on friday",
        "take coffee off the calendar for saturday",
        "clear all the events in my diary for wednesday",
        "move tennis on sunday to 15:30",
        "reschedule the project update from tuesday to friday",
        "shift my monday gym session to 06:45",
        "bring the workshop on thursday forward by an hour",
        "postpone dinner on friday until 20:30",
        "rename my saturday class to art class",
        "change the location of book club on tuesday to the library",
        "invite sam to the team meeting on wednesday",
        "send me the notes from the planning event on monday",
        "share my calendar for saturday with alex",
        "export my calendar for thursday",
        "turn off reminders for the demo on friday",
        "decline the invitation to study group on sunday",
        "mark the training event on tuesday as private",
        "shorten the design review on monday by 15 minutes",
        # Other actions outside the available tools
        "cancel my alarm for saturday at 07:45",
        "what time is my alarm on friday",
        "snooze the alarm for 10 minutes",
        "switch off all my alarms for sunday",
        "how long is left on the timer",
        "pause the timer for me",
        "cancel the 25 minute timer",
        "add 3 minutes to my running timer",
        "how bright are the lights in the study",
        "change the kitchen lights to blue",
        "which rooms have lights on",
        "make the garage light flash",
        "what is the current temperature in the loft",
        "show the heating schedule for the dining room",
        "when did the heating come on in the lounge",
        "check if the bedroom thermostat is working",
        "remove 8 pens from my shopping list",
        "how many apples are on my grocery list",
        "read me the shopping list",
        "cross the bread rolls off my list",
    )
    for text in other_tasks:
        emit("unsupported", text)

    for day, time, text in (
        ("sunday", "09:15", "set an alarm for {day} at {time}"),
        ("monday", "05:30", "wake me up at {time} on {day}"),
        ("wednesday", "07:45", "can you set my {day} alarm for {time}"),
        ("friday", "06:00", "on {day} wake me at {time} please"),
        ("thursday", "13:30", "i need an alarm at {time} on {day}"),
        ("tuesday", "08:15", "set a wake up alarm for {time} on {day}"),
        ("saturday", "10:00", "please set an alarm to go off on {day} at {time}"),
        ("friday", "16:45", "make an alarm for {day} {time}"),
        ("sunday", "04:30", "get me up on {day} at {time}"),
        ("monday", "11:15", "set my alarm to ring at {time} on {day}"),
        ("tuesday", "22:00", "could you set a {time} alarm for {day}"),
        ("thursday", "06:45", "i want to be woken up on {day} at {time}"),
    ):
        emit("set_alarm", text, day=day, time=time)

    for minutes, text in (
        (8, "start a timer for {minutes} minutes"),
        (1, "set a {minutes} minute timer please"),
        (32, "can you time {minutes} minutes for me"),
        (75, "give me a timer for {minutes} minutes"),
        (4, "start a {minutes} minute countdown"),
        (16, "set the timer to {minutes} minutes"),
        (120, "i need a {minutes} minute timer"),
        (53, "count down for {minutes} minutes"),
        (240, "get a timer going for {minutes} minutes"),
        (20, "please start a {minutes} minute timer for me"),
        (95, "could you put a timer on for {minutes} minutes"),
        (7, "set a countdown of {minutes} minutes"),
    ):
        emit("set_timer", text, minutes=minutes)

    for room, percent, text in (
        ("office", 45, "set the {room} lights to {percent} percent"),
        ("kitchen", 80, "bring the lights in the {room} up to {percent}%"),
        ("garage", 100, "i want the {room} light at {percent} percent"),
        ("guest room", 12, "dim the {room} lights to {percent}%"),
        ("loft", 39, "adjust the light in the {room} to {percent} percent"),
        ("bathroom", 66, "put the {room} lighting at {percent}% please"),
        ("studio", 92, "turn the {room} lights up to {percent} percent"),
        ("bedroom", 0, "set the brightness in the {room} to {percent}%"),
        ("lounge", 25, "can you lower the lights in the {room} to {percent} percent"),
        ("hall", 57, "in the {room} set the light level to {percent}%"),
        ("study", 73, "change the {room} light brightness to {percent} percent"),
        ("dining room", 50, "please set the lights to {percent}% in the {room}"),
    ):
        emit("set_light", text, room=room, percent=percent)

    for room, degrees, text in (
        ("kitchen", 21, "set the temperature in the {room} to {degrees} degrees"),
        ("bedroom", 17, "turn the {room} heating down to {degrees} degrees"),
        ("studio", 24, "can you warm the {room} to {degrees} degrees"),
        ("hall", 16, "in the {room} set the thermostat to {degrees} degrees"),
        ("loft", 19, "please set the {room} to {degrees} degrees"),
        ("guest room", 20, "put the heat at {degrees} degrees in the {room}"),
        ("lounge", 23, "i want the {room} at {degrees} degrees"),
        ("bathroom", 28, "raise the temperature in the {room} to {degrees} degrees"),
        ("garage", 15, "set the {room} heating to {degrees} degrees please"),
        ("dining room", 22, "make it {degrees} degrees in the {room}"),
        ("office", 18, "adjust the thermostat in the {room} to {degrees} degrees"),
        ("study", 30, "turn the heat up to {degrees} degrees in the {room}"),
    ):
        emit("set_heat", text, room=room, degrees=degrees)

    for item, quantity, text in (
        ("limes", 7, "add {quantity} {item} to my shopping list"),
        ("bread rolls", 12, "put {quantity} {item} on the grocery list"),
        ("pencils", 24, "can you list {quantity} {item} on my shopping list"),
        ("red onions", 3, "please add {quantity} {item} to the grocery list"),
        ("batteries", 16, "i need {quantity} {item}, add them to my shopping list"),
        ("notebooks", 2, "put {quantity} {item} down on my shopping list"),
        ("green apples", 10, "on the shopping list put {quantity} {item}"),
        ("tea bags", 50, "add {quantity} {item} to my grocery list please"),
        ("towels", 4, "could you put {quantity} {item} on my list"),
        ("carrots", 9, "update my shopping list to include {quantity} {item}"),
        ("postcards", 31, "write {quantity} {item} on the shopping list"),
        ("pears", 6, "please put {quantity} {item} on my grocery list"),
    ):
        emit("add_item", text, item=item, quantity=quantity)

    return rows
