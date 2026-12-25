"""Independent English evaluation prompts for calendar actions and abstention.

Only build() is needed. No training files, model, or prior predictions are inputs.
Each paired example keeps the event description fixed across the two intents.
"""

from random import Random


_TITLES = (
    "team meeting|book club|training|football|yoga|lunch|dinner|design review|"
    "workshop|rehearsal|practice|class|demo|code review|run|gym|swimming|"
    "project update|tennis|planning|choir|art class|coffee|study group"
).split("|")
_DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
_ROOMS = (
    "kitchen|office|lounge|hall|garage|study|bedroom|bathroom|loft|studio|"
    "dining room|guest room"
).split("|")
_ITEMS = (
    "apples|oranges|bread rolls|bagels|tea bags|towels|mugs|batteries|"
    "pears|peaches|carrots|tomatoes|spoons|pencils|pens|green apples|"
    "lemons|postcards|envelopes|notebooks|red onions|plates|limes|bananas"
).split("|")
_PEOPLE = "Asha Mateo Ben Zara Noor Kiara Jules Miriam Otis Layla Idris Emiko".split()
_PLACES = (
    "the annex|the courtyard|the east wing|the main hall|the gymnasium|"
    "the library|the park|my house|the cafe|the clubhouse|the school|the pier"
).split("|")


# Each (create, other) pair is used with two different sets of event details.
_MODIFY = (
    # Attendees and invitations
    ("guest",
     "Please put {title} on my schedule for {day} at {time}.",
     "Please put {person} on the guest list for {title} on {day} at {time}."),
    ("guest",
     "Can you fit {title} into my diary on {day} at {time}?",
     "Can you invite {person} to {title} on {day} at {time}?"),
    ("guest",
     "I need a calendar slot for {title}, {day} at {time}.",
     "I need another guest added to {title}, {day} at {time}. It's {person}."),
    ("guest",
     "Make a note in my calendar for {day} at {time} called {title}.",
     "Take {person} off the invite for {day} at {time} called {title}."),
    ("guest",
     "For {day} at {time}, book me a slot named {title}.",
     "For {day} at {time}, swap {person} for {other} on the {title} invite."),
    ("guest",
     "Could you get {title} onto the calendar for {time} this {day}?",
     "Could you get {person} onto the invitation for {title} at {time} this {day}?"),
    ("guest",
     "{day}, {time}, {title}. Pop that in my diary.",
     "{day}, {time}, {title}. Mark {person} as an optional attendee."),
    ("guest",
     "Give {title} a spot on my calendar at {time} on {day}.",
     "Give {person} host privileges for {title} at {time} on {day}."),
    # Location
    ("location",
     "Reserve {time} on {day} in my calendar for {title}.",
     "For {title} at {time} on {day}, set the venue to {place}."),
    ("location",
     "{title} is happening {day} at {time}. Write it in my diary.",
     "{title} is happening {day} at {time}. Switch its location to {place}."),
    ("location",
     "Please enter {title} against {day} at {time} in my calendar.",
     "Please enter {place} as the address for {title} on {day} at {time}."),
    ("location",
     "At {time} on {day} I'd like a new entry called {title}.",
     "At {time} on {day} there's an entry called {title}. Clear its location."),
    ("location",
     "Could you put down {title} for {day}, {time} in the diary?",
     "Could you put down {place} as the venue for {title} on {day}, {time}?"),
    ("location",
     "Block out {time} on {day} in my diary under {title}.",
     "Fill in the room on the {day} {time} booking for {title} with Room 7."),
    ("location",
     "{day} at {time} works for {title}. Put it on the calendar.",
     "{day} at {time} works for {title}. Just move the venue to {place}."),
    # Repeat rules
    ("recurrence",
     "I want {title} in the calendar this {day} at {time}.",
     "I want {title} in the calendar this {day} at {time} to repeat weekly."),
    ("recurrence",
     "Make a calendar booking called {title} for {time} on {day}.",
     "Make my existing booking called {title} for {time} on {day} recur monthly."),
    ("recurrence",
     "Please slot {title} in at {time} this {day}.",
     "Please stop {title} at {time} this {day} from repeating."),
    ("recurrence",
     "Get {title} booked into my diary for {day} at {time}.",
     "Have the {title} entry for {day} at {time} repeat every other week."),
    ("recurrence",
     "Write {title} in my schedule next to {day}, {time}.",
     "Change the repeat rule on {title}, {day}, {time}, from weekly to daily."),
    ("recurrence",
     "Calendar request for {day} at {time} - create a slot for {title}.",
     "Calendar request for {day} at {time} - make {title} a one-off instead."),
    # Duration
    ("duration",
     "Hold a spot in my diary at {time} on {day} for {title}.",
     "Give me an extra ten minutes on the end of {title} at {time} on {day}."),
    ("duration",
     "Book {title} in my calendar for {day}, starting at {time}.",
     "Shorten {title} in my calendar for {day}, starting at {time}, by half an hour."),
    ("duration",
     "{day} at {time}, please make a calendar entry for {title}.",
     "{day} at {time}, please make the entry for {title} an hour long."),
    ("duration",
     "Can I have a new slot for {title} on {day} at {time}?",
     "Can I have a longer slot for {title} on {day} at {time}? Double its length."),
    ("duration",
     "On {day}, reserve {time} for {title} in my diary.",
     "On {day}, extend the {time} slot for {title} by fifteen minutes."),
    ("duration",
     "Stick {title} in the calendar at {time} on {day}.",
     "Trim the calendar slot for {title} at {time} on {day} to 20 minutes."),
    ("duration",
     "Set up {title} in my diary for {day} at {time}.",
     "Set the duration of {title} in my diary for {day} at {time} to two hours."),
    # Titles
    ("title",
     "Use {title} as the name of a new event on {day} at {time}.",
     "Use {title} as the new name of my existing event on {day} at {time}."),
    ("title",
     "Please create a {day} {time} booking titled {title}.",
     "Please retitle my {day} {time} booking as {title}."),
    ("title",
     "Put a new entry called {title} in my diary for {day} at {time}.",
     "Put a new name on the entry called {title} in my diary for {day} at {time}. Call it Prep."),
    ("title",
     "{day} at {time} needs a new calendar slot named {title}.",
     "My slot on {day} at {time} needs a new name. Call it {title}."),
    ("title",
     "Book some time for {title} on {day} at {time} in my calendar.",
     "Rename {title} on {day} at {time} to {person}'s session in my calendar."),
    ("title",
     "Put {title} on the calendar under {day} at {time}.",
     "Put {title} in place of the current title for the booking on {day} at {time}."),
    # Conference details
    ("conference",
     "I have {title} at {time} on {day}. Can you log that in my diary?",
     "I have {title} at {time} on {day}. Can you attach a video link to it?"),
    ("conference",
     "Please make room on the calendar for {title} on {day} at {time}.",
     "Please add a virtual meeting room to {title} on {day} at {time}."),
    ("conference",
     "Could you record {title} on my calendar, {day} at {time}?",
     "Could you remove the dial-in details from {title}, {day} at {time}?"),
    ("conference",
     "Get {title} into my calendar for {day}, {time}, thanks.",
     "Convert my calendar booking for {title} on {day}, {time}, to a video call."),
    ("conference",
     "Let's get {title} scheduled on {day} at {time}.",
     "Let's switch {title} scheduled on {day} at {time} to an in-person event."),
    ("conference",
     "Make a slot for {title} in my schedule this {day} at {time}.",
     "Replace the video link for {title} in my schedule this {day} at {time}."),
    # Notifications
    ("reminder",
     "Please add a booking for {title} to my diary, {time} on {day}.",
     "Please add a ten-minute warning to the booking for {title}, {time} on {day}."),
    ("reminder",
     "Could you log a new appointment for {title} on {day} at {time}?",
     "Could you silence the alert on my appointment for {title} on {day} at {time}?"),
    ("reminder",
     "Make a new event in the {day} {time} slot called {title}.",
     "Make the reminder for the {day} {time} event called {title} an hour earlier."),
    ("reminder",
     "Please save a new appointment called {title} for {time} on {day}.",
     "Please turn off notifications for the appointment called {title} at {time} on {day}."),
    ("reminder",
     "For my diary, put {title} down at {time} on {day}.",
     "For my diary entry {title} at {time} on {day}, use an email reminder instead."),
    ("reminder",
     "Save a slot in my calendar for {title} at {time} this {day}.",
     "Set a second reminder on my calendar entry for {title} at {time} this {day}."),
    # Notes and other properties
    ("description",
     "Log {title} in the calendar for {day} at {time}.",
     "Add the note 'bring snacks' to {title} in the calendar for {day} at {time}."),
    ("description",
     "Please write {title} into my diary for {day} at {time}.",
     "Please rewrite the description of {title} on {day} at {time} as 'Bring a pen'."),
    ("description",
     "{time} on {day} is when I have {title}. Add it to the calendar.",
     "{time} on {day} is when I have {title}. Erase the notes on that entry."),
    ("visibility",
     "I need you to schedule {title} at {time} this {day}.",
     "I need you to mark {title} at {time} this {day} as private."),
    ("color",
     "Calendar, {day} at {time}. Insert {title} there.",
     "Calendar, {day} at {time}. Change the colour of {title} to orange."),
    ("availability",
     "In my diary, book {time} on {day} under the name {title}.",
     "In my diary, mark me as busy during {title} at {time} on {day}."),
    # Start time and date
    ("time",
     "Could you line up {title} for {day} at {time} in my calendar?",
     "Could you push back {title} on {day} at {time} by half an hour?"),
    ("time",
     "Please get {title} on my schedule at {time} on {day}.",
     "Please bring {title} on my schedule forward to {time} on {day}."),
    ("time",
     "Put a calendar slot aside for {title}, {day}, {time}.",
     "Shift my calendar slot for {title} to {day}, {time}."),
    ("time",
     "Please slot in a new event for {title} on {day} at {time}.",
     "Please give the existing event for {title} a new start of {day} at {time}."),
    ("time",
     "On {day} at {time}, put {title} in my schedule.",
     "On {day} at {time}, {title} is in my schedule. Delay it by an hour."),
    ("time",
     "Make a booking in my diary for {title} this {day} at {time}.",
     "Move my booking for {title} this {day} at {time} to next week."),
    ("time",
     "I'd like to book {title} for {time} on {day} in my calendar.",
     "I'd like to reschedule {title} for {time} on {day} in my calendar."),
    ("time",
     "Write in a new calendar appointment for {title}, {day} at {time}.",
     "Keep the day but change the start of {title} on {day} to {time}."),
)

_CANCEL = (
    ("Please put {title} into the diary for {day} at {time}.",
     "Please take {title} out of the diary for {day} at {time}."),
    ("Block off {time} on {day} for {title} in my calendar.",
     "Free up {time} on {day} by cancelling {title} in my calendar."),
    ("I need {title} added to my schedule on {day} at {time}.",
     "I need {title} deleted from my schedule on {day} at {time}."),
    ("Can you write {title} in for {day}, {time} in my diary?",
     "Can you cross {title} off for {day}, {time} in my diary?"),
    ("{day} at {time}, create a booking for {title}.",
     "{day} at {time}, scrap the booking for {title}."),
    ("Please reserve a calendar slot for {title} at {time} on {day}.",
     "Please drop the calendar slot for {title} at {time} on {day}."),
)

_QUERY = (
    ("Can you make a booking for {title} on {day} at {time}?",
     "Have I got a booking for {title} on {day} at {time}?"),
    ("{day} at {time} is for {title}. Record it in my calendar.",
     "Is {day} at {time} still reserved for {title} in my calendar?"),
    ("Put {title} in the schedule for {time} this {day}.",
     "Who is coming to {title} in the schedule for {time} this {day}?"),
    ("I want a new calendar entry for {title} at {time} on {day}.",
     "I want to see the calendar entry for {title} at {time} on {day}."),
    ("Get {title} into the diary for {day} at {time}.",
     "Where is {title} in the diary for {day} at {time} taking place?"),
    ("Can you book {title} in my diary this {day} at {time}?",
     "Did you book {title} in my diary this {day} at {time}?"),
)


_MORE_CREATE = (
    "My diary needs an entry for {day} at {time} called {title}.",
    "Could you set aside {day} at {time} for {title} on the calendar?",
    "Calendar booking please, {title} at {time} on {day}.",
    "On my schedule for {day}, write in {title} at {time}.",
    "Save me a spot in the diary on {day} for {title} at {time}.",
    "New event for my calendar. Name it {title} and start it {day} at {time}.",
    "Book the {time} slot on {day} in my diary as {title}.",
    "I haven't put {title} on my calendar yet. Please do that for {day} at {time}.",
    "Let's put a new appointment in for {day}. It's {title} at {time}.",
    "In the {time} space on my calendar for {day}, enter {title}.",
    "I just arranged {title} for {time} on {day}. Add that to the diary for me.",
    "Will you save a calendar booking titled {title} this {day} at {time}?",
)

_MORE_MODIFY = (
    ("guest", "I'd like {person} to join {title} this {day}. Add them to the invite."),
    ("guest", "On {day}, remove {person} as organiser of {title}."),
    ("location", "The address on my {title} booking is wrong. Correct it to {place}."),
    ("conference", "We need {title} on {day} to be online now. Add a call link."),
    ("title", "Edit the {day} {time} calendar entry so it says {title}."),
    ("description", "Put 'doors open early' in the notes for {title} at {time}."),
    ("visibility", "Make my {day} calendar entry for {title} visible to everyone."),
    ("time", "The {time} booking for {title} needs to start fifteen minutes sooner."),
    ("time", "Keep {title} on {day} but set the finish time to {time}."),
    ("time", "I want to move {title} to {day} without changing the hour."),
    ("recurrence", "For {title} at {time}, turn the weekly repeat into a fortnightly one."),
    ("duration", "Bring the end of {title} on {day} forward by ten minutes."),
    ("attachment", "Take the attachment off the {title} invite for {day}."),
    ("guest", "Add {person} as a co-host for the {time} session of {title}."),
    ("rsvp", "Set the RSVP for my {day} invitation to {title} to tentative."),
    ("description", "On the invite for {title} at {time}, replace the agenda with 'Introductions'."),
    ("availability", "The slot marked {title} on {day} should show me as free. Fix that."),
    ("duration", "Leave the {time} start for {title} alone but cut the length in half."),
    ("time", "I put {title} on the wrong day. Switch it to {day} at {time}."),
    ("time", "For the {day} occurrence of {title} only, move the start to {time}."),
)

_MORE_CANCEL = (
    "Clear {title} off my {day} schedule.",
    "I've called off {title} at {time}. Erase it from the calendar.",
    "Please remove the {day} occurrence of {title} and keep the rest.",
    "Delete the whole series for {title} starting {day} at {time}.",
    "Cancel my {time} booking for {title}, please.",
    "Take my {day} appointment called {title} off the books.",
    "I can't make {title} this {day}. Strike it from the diary.",
    "Undo my calendar booking for {title} on {day} at {time}.",
    "Wipe {title} from my {day} calendar at {time}.",
    "I no longer need the slot for {title} at {time}. Please cancel it.",
    "Drop {title} from the diary but only for this {day}.",
    "Get rid of the appointment labelled {title} on {day}.",
)

_MORE_QUERY = (
    "Which room is booked for {title} on {day}?",
    "What time does {title} finish this {day}?",
    "Look up the notes for my {time} appointment called {title}.",
    "Read me the guest list for {title} on {day}.",
    "When is my next calendar entry for {title}?",
    "Check whether {title} clashes with anything on {day} at {time}.",
    "How long have I blocked out for {title} on {day}?",
    "Show me all the entries titled {title} for {day}.",
    "Is {person} invited to {title} this {day}?",
    "Has my {time} booking for {title} been moved?",
    "What do I have in my calendar after {title} on {day}?",
    "Find the video link for {title} on {day} at {time}.",
)

_MISSING_EVENT = (
    "Put {title} on my calendar this {day}. I'll tell you the time later.",
    "Please get {title} in the diary for {day}.",
    "Block some time on {day} for {title} in my calendar.",
    "On {day}, make a new calendar booking called {title}.",
    "Book {title} for me this {day} in the diary.",
    "Can you get {title} onto my {day} schedule?",
    "Please create a {day} calendar entry with the title {title}.",
    "Start a calendar booking for {title} at {time}. I haven't picked a day yet.",
    "Please log {title} in the diary with a start time of {time}.",
    "I need a new appointment at {time} called {title}.",
    "Enter {title} on the calendar for {time}, please.",
    "Set aside the {time} slot in my schedule for {title}.",
    "Book me a calendar slot for {title} starting at {time}.",
    "Could you put {title} down in my diary at {time}?",
    "Make me a diary entry on {day} at {time}. I still need to name it.",
    "I need a new event in my calendar this {day} at {time}.",
    "Please book an appointment in my diary for {time} on {day}.",
    "I want a new calendar slot at {time} this {day}.",
    "Can you insert an event into my {day} calendar at {time}?",
    "Create a new appointment in the {day} {time} slot.",
    "Please set up a calendar booking for {title}.",
    "I need a slot marked {title} in my diary on {day}.",
)

# (argument names, fully specified requests, incomplete requests)
_OTHER_TOOLS = {
    "set_alarm": (
        ("day", "time"),
        (
            "I need a wake-up alarm this {day} for {time}.",
            "Have an alarm go off at {time} this {day}.",
            "Make sure I'm woken up at {time} on {day}.",
            "Put a wake-up call on my alarm clock for {day} at {time}.",
            "I'd like my {day} alarm to sound at {time}.",
            "Please set my alarm clock to {time} for {day}.",
            "On {day} I want an alarm going off at {time}.",
            "Set me a wake-up alarm, {day}, {time}.",
            "I have to be up by {time} on {day}. Set an alarm.",
            "For {day}, put an alarm on at {time}.",
            "Could you sound an alarm at {time} this {day}?",
            "I want to wake up to an alarm on {day} at {time}.",
        ),
        (
            "I need an alarm on {day}, please.",
            "Make sure I get a wake-up alarm this {day}.",
            "Set the alarm clock for {time}.",
            "I'd like the alarm to go off at {time}.",
            "On {day}, remember to set me a wake-up alarm.",
            "Wake me up with an alarm at {time}, please.",
            "Could I have a new {day} alarm?",
            "Please put on a wake-up alarm for {time}.",
        ),
    ),
    "set_heat": (
        ("room", "degrees"),
        (
            "In the {room}, dial the thermostat to {degrees} degrees.",
            "I'd like the heating in the {room} at {degrees} C.",
            "Set a target of {degrees} degrees for the {room} temperature.",
            "Please get the {room} to {degrees} degrees Celsius.",
            "Put the {room} thermostat on {degrees} degrees for me.",
            "Can I have {degrees} degrees in the {room}, please?",
            "Set the heating to {degrees} C over in the {room}.",
            "The {room} should be at {degrees} Celsius. Set that for me.",
            "Dial in {degrees} degrees on the thermostat in the {room}.",
            "I want the {room} kept at {degrees} degrees.",
            "Please aim for {degrees} C with the {room} heating.",
            "Make {degrees} degrees the target on my {room} thermostat.",
        ),
        (
            "Set the thermostat at {degrees} degrees Celsius, please.",
            "Can you turn the heating up in the {room}?",
            "I'd like the temperature set to {degrees} C.",
            "Get the {room} a bit warmer for me.",
            "Put the heating on {degrees} degrees.",
            "Please adjust the thermostat in the {room}.",
            "Keep the temperature at {degrees} Celsius.",
            "I need you to turn down the heat in the {room}.",
        ),
    ),
    "set_light": (
        ("room", "percent"),
        (
            "I want {percent}% light in the {room}.",
            "In the {room}, dial the lights to {percent} percent.",
            "Please take the {room} lighting to {percent}%.",
            "Set the dimmer in the {room} at {percent} percent.",
            "Can I get {percent}% brightness in my {room}?",
            "Put the {room} lamps on {percent}% brightness.",
            "For the {room}, set the lighting level at {percent} percent.",
            "I'd like my {room} lights running at {percent}%.",
            "Go to {percent}% on the {room} dimmer.",
            "Adjust the lights to {percent} percent over in the {room}.",
            "Make the brightness of the lights in the {room} {percent}%.",
            "Please dial in {percent} percent brightness for the {room} lights.",
        ),
        (
            "Please dim the lights a bit in the {room}.",
            "Set the light level at {percent} percent for me.",
            "I need the {room} lighting adjusted.",
            "Can I have the lights at {percent}%?",
            "Turn the {room} dimmer down a little.",
            "Make the lights {percent}% bright, please.",
            "Bring up the brightness in the {room}.",
            "Please dial in {percent}% on the light dimmer.",
        ),
    ),
    "set_timer": (
        ("minutes",),
        (
            "Please give me {minutes} minutes on the timer.",
            "Run a countdown lasting {minutes} minutes for me.",
            "Put {minutes} minutes on the kitchen timer.",
            "I'd like a timer that goes off in {minutes} minutes.",
            "Start counting down from {minutes} minutes now.",
            "Can I have {minutes} minutes on a countdown?",
            "Get a timer going for the next {minutes} minutes.",
            "Begin a timed interval of {minutes} minutes.",
            "I need a {minutes} minute timer running now.",
            "Time the next {minutes} minutes for me.",
            "Please put on a countdown for {minutes} minutes.",
            "Start the timer and let it run for {minutes} minutes.",
        ),
        (
            "Could you start a timer for me?",
            "I'd like to put some time on the kitchen timer.",
            "Get a countdown going, please.",
            "Set me a timer for baking.",
            "I need a countdown timer running now.",
            "Please start a timer for my break.",
            "Put a timer on for the laundry.",
            "Begin a new countdown for me.",
        ),
    ),
    "add_item": (
        ("item", "quantity"),
        (
            "My shopping list needs {quantity} {item}. Please add them.",
            "Could you write down {quantity} {item} on the grocery list?",
            "Add an entry for {quantity} {item} to the shopping list.",
            "For the next grocery run, list {quantity} {item}.",
            "Please stick {quantity} {item} on my list of things to buy.",
            "On my shopping list, jot down {quantity} {item}.",
            "I want {quantity} {item} added to the grocery list.",
            "Include {quantity} {item} on the shopping list for me.",
            "Write {quantity} {item} under shopping on my list.",
            "We need {quantity} {item}. Get those onto the grocery list.",
            "My list for the shops should include {quantity} {item}.",
            "Please make a grocery list entry for {quantity} {item}.",
        ),
        (
            "Can you write {item} on my grocery list?",
            "For the shopping list, could you jot down some {item}?",
            "My list for the shops needs {item}.",
            "I want to add something to the grocery list.",
            "Please make a shopping list entry for {item}.",
            "Put some {item} down on the grocery list.",
            "Add {item} to my list of things to buy, please.",
            "We need {item}. Get them on the shopping list.",
        ),
    ),
}

_UNRELATED = (
    "Mute the television until I get back.",
    "What's the weather like by the coast?",
    "Send Noor the photo from our hike.",
    "Close the curtains in the lounge.",
    "How far is it to the nearest train station?",
    "Read the last message from Asha aloud.",
    "Turn the kitchen extractor fan on.",
    "Please translate good morning into Italian.",
    "Find me a recipe for vegetable soup.",
    "Pause the podcast for a moment.",
    "Check whether the front door is locked.",
    "Show me how to fold a paper boat.",
)


def build():
    """Return a fresh, deterministic list of gold rows, with paired rows interleaved."""
    rng = Random(734021)
    rows = []

    def add(group, prompt, tool, args=None, **metadata):
        rows.append(dict(group=group, prompt=prompt, target=dict(tool=tool, args=args or {}), **metadata))

    def event():
        title = rng.choice(_TITLES)
        day = rng.choice(_DAYS)
        time = f"{rng.randrange(7, 22):02}:{rng.choice(('00', '15', '30', '45'))}"
        person, other = rng.sample(_PEOPLE, 2)
        args = dict(title=title, day=day, time=time)
        words = dict(args, day=day.title(), person=person, other=other, place=rng.choice(_PLACES))
        return args, words

    pair_number = 0

    def paired(group, creation, negative, **metadata):
        nonlocal pair_number
        for _ in range(2):
            pair_number += 1
            pair = f"ep{pair_number:03}"
            args, words = event()
            add("create", creation.format(**words), "add_event", args, pair=pair)
            add(group, negative.format(**words), "unsupported", pair=pair, **metadata)

    for subtype, creation, negative in _MODIFY:
        paired("modify", creation, negative, subtype=subtype)
    for group, pairs in (("cancel", _CANCEL), ("query", _QUERY)):
        for creation, negative in pairs:
            paired(group, creation, negative)

    for phrase in _MORE_CREATE:
        for _ in range(3):
            args, words = event()
            add("create", phrase.format(**words), "add_event", args)
    for subtype, phrase in _MORE_MODIFY:
        for _ in range(3):
            _, words = event()
            add("modify", phrase.format(**words), "unsupported", subtype=subtype)
    for group, phrases, repeats in (("cancel", _MORE_CANCEL, 3), ("query", _MORE_QUERY, 2)):
        for phrase in phrases:
            for _ in range(repeats):
                _, words = event()
                add(group, phrase.format(**words), "unsupported")
    for phrase in _MISSING_EVENT:
        for _ in range(2):
            _, words = event()
            add("missing", phrase.format(**words), "clarify", domain="add_event")

    for tool, (fields, complete, incomplete) in _OTHER_TOOLS.items():
        rooms = rng.sample(_ROOMS, len(_ROOMS))
        items = rng.sample(_ITEMS, len(_ITEMS))
        for i, phrase in enumerate(complete + incomplete):
            values = dict(
                day=rng.choice(_DAYS),
                time=f"{rng.randrange(5, 10):02}:{rng.choice(('00', '15', '30', '45'))}",
                room=rooms[i % len(rooms)],
                item=items[i],
                quantity=rng.randint(2, 24),
                degrees=rng.randint(15, 30),
                percent=rng.randint(1, 99),
                minutes=rng.randint(2, 240),
            )
            prompt = phrase.format(**dict(values, day=values["day"].title()))
            if i < len(complete):
                add("action", prompt, tool, {k: values[k] for k in fields})
            else:
                add("missing", prompt, "clarify", domain=tool)

    for prompt in _UNRELATED:
        add("unrelated", prompt, "unsupported")

    rng.shuffle(rows)
    return [dict(id=f"edit-{i:04}", **row) for i, row in enumerate(rows, 1)]
