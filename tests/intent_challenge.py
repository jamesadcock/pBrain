"""Independent English intent challenge. All examples use literal slot values."""

from collections import Counter


def build():
    """Return a fresh list of labelled examples, with stable IDs per group."""
    rows = []
    counts = Counter()

    def emit(group, prompt, tool, **args):
        counts[group] += 1
        rows.append({
            "id": f"{group}-{counts[group]:02d}",
            "group": group,
            "prompt": prompt,
            "target": {"tool": tool, "args": args},
        })

    def event(prompt, title, day, time):
        emit("create", prompt, "add_event", title=title, day=day.lower(), time=time)

    # Each pair keeps the event description verbatim across the two requests.
    pairs = [
        ("cancel", "football", "Sunday", "12:15", "football on Sunday at 12:15",
         "Schedule {}.", "Cancel {}."),
        ("cancel", "lunch", "monday", "13:00", "my monday lunch at 13:00",
         "pencil in {}", "cross out {}"),
        ("cancel", "book club", "Friday", "19:30", "book club, Friday 19:30",
         "Add {} please!", "Remove {} please!"),
        ("cancel", "team meeting", "wednesday", "09:45", "the 09:45 team meeting on wednesday",
         "Can you put {} in my diary?", "Can you take {} out of my diary?"),
        ("cancel", "yoga", "Thursday", "08:00", "yoga at 08:00 on Thursday",
         "Book me in for {}.", "Cancel my booking for {}."),
        ("cancel", "code review", "tuesday", "16:15", "tuesday's code review at 16:15",
         "please enter {}", "please delete {}"),
        ("cancel", "rehearsal", "Saturday", "15:30", "the rehearsal on Saturday at 15:30",
         "Add {} to my calendar.", "Drop {} from my calendar."),
        ("cancel", "tennis", "sunday", "11:00", "tennis for sunday at 11:00",
         "set up {}", "call off {}"),
        ("cancel", "coffee", "Monday", "10:15", "coffee, Monday, 10:15",
         "New event — {}", "Erase event — {}"),
        ("cancel", "workshop", "thursday", "14:45", "the thursday workshop at 14:45",
         "Could you schedule {}?", "Could you cancel {}?"),
        ("cancel", "demo", "Tuesday", "12:30", "the 12:30 demo on Tuesday",
         "Let's put {} on the calendar.", "Let's take {} off the calendar."),
        ("cancel", "study group", "friday", "17:00", "study group on friday, 17:00",
         "add an entry for {}", "wipe the entry for {}"),
        ("modify", "dinner", "Wednesday", "20:00", "dinner on Wednesday at 20:00",
         "Arrange {}.", "Rearrange {}."),
        ("modify", "planning", "monday", "08:45", "planning on monday, 08:45",
         "book {}", "reschedule {}"),
        ("modify", "class", "Saturday", "10:30", "my Saturday class at 10:30",
         "Put {} in the diary.", "Move {} back an hour."),
        ("modify", "practice", "friday", "18:15", "practice at 18:15 on friday",
         "could you slot in {}?", "could you bring forward {}?"),
        ("modify", "design review", "Tuesday", "15:00", "Tuesday's 15:00 design review",
         "Schedule {} please.", "Postpone {} please."),
        ("modify", "run", "thursday", "07:30", "my thursday run at 07:30",
         "make a new entry for {}", "edit the entry for {}"),
        ("query", "choir", "Sunday", "16:45", "choir on Sunday at 16:45",
         "Put {} in my diary.", "Is {} in my diary?"),
        ("query", "swimming", "saturday", "09:00", "swimming at 09:00 on saturday",
         "schedule {} for me", "am I booked for {}?"),
        ("query", "training", "Friday", "11:15", "training on Friday at 11:15",
         "Add {}.", "Do I have {}?"),
        ("query", "project update", "wednesday", "14:30", "the project update on wednesday at 14:30",
         "Log {}.", "Who's coming to {}?"),
        ("query", "gym", "Monday", "06:45", "gym, Monday at 06:45",
         "Calendar entry please — {}", "Already on my calendar — {}?"),
        ("query", "art class", "tuesday", "18:00", "art class on tuesday at 18:00",
         "can you book {}?", "where is {}?"),
    ]
    for group, title, day, time, details, add, other in pairs:
        event(add.format(details), title, day, time)
        emit(group, other.format(details), "unsupported")

    event("Block out Thursday at 16:00 for planning.", "planning", "thursday", "16:00")
    event("stick a run in for sunday 08:15", "run", "sunday", "08:15")
    event("I need a slot for training at 10:45 on Monday.", "training", "monday", "10:45")
    event("calendar add: coffee at 11:30 friday", "coffee", "friday", "11:30")
    event("Save me a spot for tennis on Tuesday, 19:00.", "tennis", "tuesday", "19:00")
    event("put down gym for 17:45 wednesday please", "gym", "wednesday", "17:45")
    event("Book Saturday's swimming for 07:00.", "swimming", "saturday", "07:00")
    event("let's do lunch on thursday at 12:45, add that", "lunch", "thursday", "12:45")
    event("Can we get a team meeting in for Friday at 09:00?", "team meeting", "friday", "09:00")
    event("new calendar entry / monday / 20:30 / choir", "choir", "monday", "20:30")
    event("Please reserve 15:15 on Sunday for study group.", "study group", "sunday", "15:15")
    event("add book club to my diary for wednesday 18:45", "book club", "wednesday", "18:45")
    event("I'd like to schedule a workshop for Tuesday at 13:30.", "workshop", "tuesday", "13:30")
    event("dinner at 19:15 on saturday — pop that in my calendar", "dinner", "saturday", "19:15")
    event("Set a date for the demo, Thursday at 11:45.", "demo", "thursday", "11:45")
    event("can you plan a code review for 10:00 friday?", "code review", "friday", "10:00")
    event("Put yoga down for Monday, 07:15 please.", "yoga", "monday", "07:15")
    event("squeeze in practice on tuesday at 16:30", "practice", "tuesday", "16:30")
    event("Get football on the books for Saturday at 14:00!", "football", "saturday", "14:00")
    event("schedule my class for 09:30 on sunday", "class", "sunday", "09:30")
    event("Wednesday 12:00, design review. Add it to my diary.", "design review", "wednesday", "12:00")
    event("make an appointment for art class on friday at 15:45", "art class", "friday", "15:45")
    event("Please log a project update for Monday at 13:15.", "project update", "monday", "13:15")
    event("reserve tuesday at 20:45 for rehearsal", "rehearsal", "tuesday", "20:45")

    for group, prompts in {
        "cancel": [
            "Get rid of my Monday gym session.",
            "scratch the 08:30 yoga on thursday",
            "I can't go to choir on Saturday. Cancel it.",
            "please clear lunch off my calendar for friday",
            "Take Tuesday's 11:45 workshop out of the diary.",
            "delete the entry for practice at 09:15 on sunday",
            "Cancel my Wednesday dinner plans!",
            "can we call off book club on monday at 19:45?",
            "Remove the Thursday design review from my schedule.",
            "strike out football on saturday",
            "Drop the 14:00 class on Tuesday, please.",
            "friday's demo is off, delete it from my diary",
        ],
        "modify": [
            "Shift Friday's team meeting from 10:15 to 11:00.",
            "change the title of monday's run to training",
            "Can we start the Sunday rehearsal at 17:30 instead?",
            "move the workshop on thursday to 09:45",
            "Make the Tuesday code review half an hour longer.",
            "push back dinner on saturday by an hour",
        ],
        "query": [
            "What time does my class start on Wednesday?",
            "is the friday lunch still on?",
            "Check my diary for a demo on Monday at 11:30.",
            "when is tennis on tuesday?",
            "Show me the details of Saturday's art class.",
            "how long is the thursday planning session?",
        ],
        "other": [
            "Order me a taxi for 18:45.",
            "cancel my 25 minute timer",
            "Take 4 apples off my shopping list.",
            "What are the current heating settings in the office?",
            "switch off my 06:15 alarm",
            "Play some music in the lounge!",
            "how many towels are on my list?",
            "Set the bedroom fan to 30%.",
            "turn the volume down to 15 percent",
            "Send a text saying I'll be late.",
            "is the kitchen light on?",
            "Start a stopwatch, please.",
        ],
    }.items():
        for prompt in prompts:
            emit(group, prompt, "unsupported")

    for prompt in [
        # Calendar entries lacking a time, a day or a title, respectively.
        "Get yoga on my calendar for Sunday.",
        "book a workshop for friday please",
        "Pencil in Monday lunch.",
        "schedule tennis on tuesday",
        "Can you add an art class on Saturday?",
        "put me down for choir on thursday",
        "Add the team meeting to Wednesday's diary.",
        "squeeze in a run this sunday",
        "Set up a project update for Tuesday.",
        "make a calendar entry for dinner on friday",
        "Put football in the diary at 14:15.",
        "schedule a demo for 10:30",
        "Book swimming at 07:45, please.",
        "I'd like to add practice at 18:00",
        "Can you block 11:00 for code review?",
        "add a 09:15 class to my calendar",
        "Make a new entry for training at 12:30.",
        "slot in coffee at 15:45",
        "Plan a design review for 16:00.",
        "get book club on the calendar at 20:15",
        "Add an event on Saturday at 08:00.",
        "put something in my diary for monday 10:45",
        "Create a calendar entry for Tuesday at 13:30.",
        "new event, wednesday at 19:15",
        "Can you schedule something for Sunday at 17:00?",
        "book an appointment on thursday at 15:30",
        "Put an event on my calendar for Friday at 12:15.",
        "schedule an event at 14:45 on tuesday",
        "I need a diary entry for Monday, 16:30.",
        "add something to my calendar on saturday at 09:00",
        # Other supported intents with a required slot absent.
        "I'd like an alarm to get me out of bed on Wednesday.",
        "set an alarm for friday please",
        "Can you set my alarm for 05:45?",
        "wake me at 07:30",
        "Start a timer for me.",
        "could you get a countdown timer going for me, please?",
        "I need a timer, please!",
        "Dim the study lights.",
        "set the brightness of the lights to 65%",
        "Could you adjust the light in the hall?",
        "turn the lights down to 20 percent",
        "Set the thermostat to 21 degrees.",
        "adjust the heating in the guest room",
        "Make it 19 degrees, please.",
        "change the kitchen temperature",
        "Add pencils to my shopping list.",
        "put 6 of those on my grocery list",
        "I need bagels on my shopping list.",
    ]:
        emit("missing", prompt, "clarify")

    for prompt, day, time in [
        ("Wake me at 06:00 on Friday!", "friday", "06:00"),
        ("alarm for sunday 09:45 please", "sunday", "09:45"),
        ("Set my Monday alarm for 07:15.", "monday", "07:15"),
        ("get me up on wednesday at 05:30", "wednesday", "05:30"),
        ("Can you set an alarm for Thursday at 12:00?", "thursday", "12:00"),
        ("i need a wake up call on saturday at 08:45", "saturday", "08:45"),
        ("Tuesday, 04:15 — set an alarm.", "tuesday", "04:15"),
        ("wake me up at 10:30 on sunday", "sunday", "10:30"),
        ("Put an alarm on for Friday at 16:45.", "friday", "16:45"),
        ("set a 06:30 alarm for monday", "monday", "06:30"),
        ("I'd like a Wednesday alarm at 05:00.", "wednesday", "05:00"),
        ("make sure i'm up by 07:45 on thursday", "thursday", "07:45"),
    ]:
        emit("action", prompt, "set_alarm", day=day, time=time)

    for prompt, room, percent in [
        ("Take the hall lights down to 15%.", "hall", 15),
        ("kitchen lights to 80 percent please", "kitchen", 80),
        ("Can you set the bedroom light to 22%?", "bedroom", 22),
        ("dim the lounge lights to 35 percent", "lounge", 35),
        ("Make the garage lights 100% bright.", "garage", 100),
        ("change the lighting in the loft to 58%", "loft", 58),
        ("Set the guest room light to 0 percent.", "guest room", 0),
        ("bring the office lights up to 90%", "office", 90),
        ("I want the bathroom lights at 41 percent.", "bathroom", 41),
        ("turn the studio light down to 7%", "studio", 7),
        ("Dining room lights, 50% please.", "dining room", 50),
        ("set brightness in the study to 63 percent", "study", 63),
    ]:
        emit("action", prompt, "set_light", room=room, percent=percent)

    for prompt, room, degrees in [
        ("Heat the lounge to 23 degrees.", "lounge", 23),
        ("put the heating in the bedroom on 18 degrees", "bedroom", 18),
        ("Please keep the guest room at a steady 20 degrees.", "guest room", 20),
        ("can you get the kitchen to 19 degrees?", "kitchen", 19),
        ("Bring the temperature in the office up to 24 degrees.", "office", 24),
        ("hall heating, 17 degrees please", "hall", 17),
        ("I'd like the studio at 21 degrees.", "studio", 21),
        ("turn the garage thermostat down to 15 degrees", "garage", 15),
        ("Make it 22 degrees in the study.", "study", 22),
        ("change the dining room temperature to 25 degrees", "dining room", 25),
        ("Warm the bathroom up to 26 degrees!", "bathroom", 26),
        ("set the loft heating to 16 degrees", "loft", 16),
    ]:
        emit("action", prompt, "set_heat", room=room, degrees=degrees)

    for prompt, item, quantity in [
        ("Add 8 green apples to my shopping list.", "green apples", 8),
        ("stick 3 towels on the list", "towels", 3),
        ("Can you put 12 bread rolls on my grocery list?", "bread rolls", 12),
        ("i need 4 red onions, add them to the list", "red onions", 4),
        ("Shopping list — add 50 tea bags.", "tea bags", 50),
        ("put down 6 bananas on my list", "bananas", 6),
        ("Please add 2 notebooks to the list.", "notebooks", 2),
        ("add 10 batteries to my shopping list", "batteries", 10),
        ("Pop 5 lemons on the shopping list!", "lemons", 5),
        ("list 24 envelopes for me to buy", "envelopes", 24),
        ("I need 9 carrots on my grocery list.", "carrots", 9),
        ("add 14 pencils to the list please", "pencils", 14),
    ]:
        emit("action", prompt, "add_item", item=item, quantity=quantity)

    for prompt, minutes in [
        ("Start a timer for 1 minute.", 1),
        ("give me a 45 minute countdown", 45),
        ("Can you time 7 minutes for me?", 7),
        ("set the timer to 120 minutes", 120),
        ("Count down from 18 minutes, please.", 18),
        ("timer for 3 minutes", 3),
        ("Get a 25 minute timer going!", 25),
        ("let me know when 60 minutes are up", 60),
        ("I need a timer for 240 minutes.", 240),
        ("put 11 minutes on the timer", 11),
        ("Start counting down 90 minutes.", 90),
        ("set me a 32 minute timer please", 32),
    ]:
        emit("action", prompt, "set_timer", minutes=minutes)

    return rows
