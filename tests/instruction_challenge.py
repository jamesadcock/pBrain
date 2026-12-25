"""Independent English challenge set. No dataset, model, or random input.

Angle brackets annotate event titles. Each [left|right] choice in a line
switches with every other choice on that line, keeping the event fixed.
"""
import re


_CANCEL = """
[Add|Cancel] <yoga> on Wednesday at 07:30 for me, please.
Could you [put|take] <book club> [on|off] my calendar for Friday at 19:15?
[Schedule|Drop] my <design review> for Monday at 14:00.
Saturday at 09:45, [pencil in|cross out] <tennis> in my diary.
[I'd like to book|I need to cancel] <lunch> for Thursday at 12:30.
For Tuesday, [include|remove] the 11:15 <team meeting> [in|from] my schedule.
[Make an entry for|Get rid of the entry for] <dinner> at 20:00 on Sunday.
Can we [put|strike] the 16:45 <demo> [on|from] Wednesday's agenda?
Please [reserve|free up] Monday at 18:15 [for|by cancelling] <choir>.
[Put me down for|Take me off the calendar for] <training> on Friday at 08:30.
[Add|Delete] a calendar entry for <football> at 15:00 on Saturday.
On Thursday at 10:15, [slot in|scratch] the <project update>.
I'd like <rehearsal> [added to|removed from] my diary for Tuesday at 17:45.
[Let's schedule|Let's call off] <coffee> at 09:00 on Sunday.
That <art class> on Friday at 13:30 [needs adding to|should come off] my calendar.
Can you [book|cancel] my <gym> session for Wednesday at 06:45?
Monday's 10:00 <code review> [needs a calendar entry|is off, please erase it].
[Enter|Clear] <swimming> [in|from] my diary for Saturday at 11:30.
[Please schedule|Please unschedule] the <workshop> at 14:15 on Tuesday.
I need the 08:00 <run> on Sunday [in my diary|taken out of my diary].
Would you [add|remove] <study group> [to|from] my calendar for Thursday at 16:30?
[Book in|Cancel] <practice> for Friday at 18:45 when you get a chance.
On Wednesday, [save a spot for|scrub the entry for] <planning> at 13:00.
[Put|Don't keep] <class> on my schedule for Monday at 09:30[.|, please delete it.]
"""

_MODIFY = """
Could you [book|move] <lunch> [for|to] Friday at 12:45?
[Schedule|Reschedule] the <demo> for Tuesday at 15:15.
Please [put|shift] <swimming> [on|to] Sunday at 08:30.
Can we [arrange|bring forward] <dinner> [for|to] Wednesday at 18:00?
[Add|Move] my <run> [on|to] Thursday at 06:15, please.
[Make a new booking for|Change my booking for] <tennis> [on Saturday at 14:30|to Saturday at 14:30].
[Block out|Move the existing slot to] Monday at 11:00 for <planning>.
I want to [set up|push back] the <project update> [for|to] Friday at 16:15.
[Put|Move] the <workshop> [on|to] Wednesday at 10:30 in my calendar.
I need <yoga> [booked|rescheduled] for Tuesday at 19:45.
[Add|Rename] the Thursday 08:45 <team meeting>[ to my calendar| to standup].
[Write|Move] <coffee> [into my diary for|to] Sunday at 10:00.
[Make a calendar entry for|Change the venue of] <rehearsal> on Friday at 17:00[.| to the hall.]
Please [schedule|extend] <training> on Saturday at 09:15[.| by half an hour.]
[Book|Shorten] my <code review> on Monday at 13:45[.| by 15 minutes.]
Let's [schedule|postpone] <football> [for|until] Sunday at 16:00.
[Add|Move] <art class> [to my diary for|from] Tuesday at 14:45[.| to the following week.]
[Enter|Edit] the <design review> for Wednesday at 15:30[ in my calendar| to start an hour later].
Could you [pencil in|change the time of] <choir> on Thursday [at|to] 20:15?
[Set up|Shift] <study group> [for|to] Monday at 17:30, if you please.
"""

_QUERY = """
[Can you add|Have you already added] <gym> to my diary for Tuesday at 07:00?
[Please book|Did I book] <lunch> for Wednesday at 13:15[.|?]
[Put|Is] <practice> on my calendar for Saturday at 10:45[.|?]
[Schedule|Am I scheduled for] <coffee> on Monday at 09:15[.|?]
[Add|Check whether I have] <class> on Thursday at 11:45[ to my calendar|].
For Sunday at 18:30, [put down|am I down for] <dinner>[.|?]
[Let's book|Are we still on for] <tennis> on Friday at 15:00[.|?]
Would you [add|check for] a <team meeting> [on my calendar |]at 08:15 on Wednesday?
[I need a calendar entry for|Do I have a calendar entry for] <yoga> on Monday at 18:45[.|?]
[Schedule|Where is] the <workshop> on Tuesday at 10:00[.|?]
[Book|Who's attending] the <design review> on Thursday at 14:30[.|?]
[Put|Is] <book club> in my diary for Sunday at 17:15[.|?]
[Add a slot for|How long is] <training> at 08:00 on Saturday[.|?]
[I'd like to schedule|Did we schedule] <planning> for Friday at 11:00[.|?]
[Put me down for|Am I signed up for] <swimming> on Tuesday at 06:30[.|?]
[Please add|Can you confirm whether] <rehearsal> [to|is on] Wednesday's agenda at 19:00[.|?]
"""

_CREATE = """
I'd like <coffee> in the diary, Monday at 10:45 would be good.
Save Tuesday at 12:15 for <lunch> on my calendar.
Thursday, 18:30. Please put <yoga> down for then.
Let's get the <team meeting> on the books for Friday at 09:00.
Pop <football> in the calendar at 14:15 on Saturday.
My <run> needs a slot on Sunday at 07:45. Add it for me.
Could we get <code review> scheduled for 11:30 on Wednesday?
I want an entry called <planning> at 08:15 this Monday.
Please mark Tuesday at 17:00 in my diary for <tennis>.
Can you put aside 16:15 on Thursday for a <demo>?
Make room on my calendar for <art class> this Friday at 15:45.
I've got <practice> at 10:00 Saturday. Put that in my schedule.
On Sunday I'll go to <gym> at 09:30. Put it on the calendar, please.
Add a new appointment titled <design review>, Wednesday at 13:45.
Can I get <dinner> booked into my calendar for 19:30 on Monday?
Tuesday's agenda needs <project update> at 14:00. Add that.
I forgot to put <book club> in my diary for Thursday at 20:00. Do it now, please.
Give <swimming> a place in Friday's schedule at 06:15.
Please log <rehearsal> for Saturday at 16:45 in my calendar.
I have <choir> this Sunday at 11:15, can you add it?
I'd be grateful if you could put <training> in for Wednesday at 08:45.
Mark me as busy for <study group> on Monday at 15:15.
Add <class> to the list of events for Tuesday. It starts at 10:30.
Please get a <workshop> into my diary at 09:45 on Thursday.
I need you to block Friday at 12:00 for <lunch>.
Saturday at 15:30 is for <coffee>. Please make a calendar entry.
Put <football> on the calendar for 13:00 this Sunday, thanks.
Let's make an appointment for <tennis> on Wednesday at 17:15.
Will you schedule <gym> at 06:00 for Monday morning?
Create an entry in my diary for Tuesday evening, <choir> at 18:45.
Reserve the 12:45 slot on Thursday for <planning>.
Could you fill Friday's 14:15 slot with a <code review>?
Note in my calendar that <class> starts at 11:45 on Saturday.
Pencil a <run> into my schedule this Sunday at 08:15.
Can you book Wednesday at 19:15 in my diary for <dinner>?
I'd like to see <practice> added to Monday's calendar at 16:30.
A new event for Tuesday please, <art class> starting at 13:30.
Thursday's <study group> starts at 17:45. Get it in the diary for me.
Please enter <design review> under Friday, start time 10:15.
Make a slot in my Sunday calendar at 15:00 for <book club>.
"""

_SINGLE = {
    "cancel": """
Please clear my Saturday 16:00 football booking.
I'm skipping lunch on Tuesday at 13:00. Can you cancel it?
Monday at 10:30, that workshop is off. Delete the entry.
Strike out Thursday's 18:00 run in the diary.
I no longer need the demo on Friday at 12:15. Take it off the schedule.
Would you wipe the Sunday 09:45 swimming slot from my calendar?
We won't be doing code review on Wednesday at 14:15, please cancel.
Go ahead and call off the team meeting on Tuesday at 11:45.
Clear the entry labelled yoga at 07:15 on Monday.
Remove the booking I have for tennis at 15:45 on Saturday.
The 19:00 dinner on Friday fell through. Please delete it from my diary.
Could you drop study group from my schedule on Wednesday at 17:00?
Cancel my plans for coffee at 10:15 this Thursday.
Cross book club off my Sunday calendar. It's the 16:30 entry.
Take out that Monday afternoon design review at 14:45.
Release the slot for practice on Tuesday at 18:30 by cancelling it.
""",
    "modify": """
My Friday 12:30 lunch needs to start at 13:00 instead. Change it please.
Push Monday's team meeting at 09:15 back by half an hour.
Can you make the Saturday 11:00 rehearsal an hour longer?
The demo on Tuesday at 16:30 should be called walkthrough. Update the title.
Please bring the Wednesday 15:45 project update forward by 15 minutes.
Change the start time of Sunday's 10:30 run to 09:00.
Could you switch Thursday's 19:15 book club to Friday at the same time?
Mark the 08:00 gym entry on Monday as private.
I'd like to change the location of Saturday's 14:00 football to the park.
Shift my Tuesday 17:15 yoga slot to the following Tuesday.
Edit the entry for planning on Friday at 11:30 so it ends at 12:45.
Move that dinner on Wednesday at 20:00 to Sunday at 19:30.
""",
    "query": """
Does my diary show a run on Tuesday at 08:15?
What room is Monday's 14:30 design review in?
I'd like to know if the workshop at 10:00 on Thursday is still happening.
Do I already have lunch booked at 12:00 this Friday?
Who else is invited to the team meeting on Wednesday at 11:15?
Check my calendar for tennis on Sunday at 14:45.
How much time did I block out for training on Saturday at 09:30?
What time does the 16:00 demo on Monday finish?
Is there anything in my diary about choir at 19:45 on Thursday?
Can you tell me where coffee is on Tuesday at 09:45?
Show me the details for Friday's code review at 15:30.
Did I remember to put dinner on the calendar for Sunday at 18:15?
""",
    "missing": """
Could you put lunch on my calendar for Friday?
Please fit a design review into Wednesday's diary.
Set up tennis at 14:30 for me.
I need a new event on Monday at 09:45.
Make a calendar entry titled choir, please.
Add an appointment for Thursday at 17:15 to my calendar.
Can you pencil in the workshop for 10:00?
Mark Saturday in my diary for football.
Please block a slot on Sunday at 15:45 for an event.
I need to get book club on the calendar for Tuesday.
Could you schedule my run for 06:30?
Add team meeting to my diary for Monday.
I want to book dinner at 19:15 on my calendar.
Add an event to Wednesday's agenda at 12:00.
Pop rehearsal in the calendar for Friday evening.
Please get practice on the books at 16:45.
Schedule something in my diary for Sunday at 11:30.
Give coffee a slot on my Thursday schedule.
We need a new calendar entry at 08:15 for swimming.
Please put the code review in my diary.
I'd like a timer for the oven, please.
Can you start a countdown for me?
Set a kitchen timer when you get a chance.
I need you to get a timer going.
Could you start a timer for the pasta?
I'd like to time my tea. Set a countdown.
Please set me up with a timer for my break.
Start a fresh countdown, would you?
I need a wake-up alarm on Saturday.
Would you set an alarm for 07:45 for me?
Please arrange a Monday morning alarm.
Make my phone wake me up at 06:15.
Put an alarm in for Wednesday please.
Get an alarm ready for 08:30.
Set a wake-up call on my alarm for Friday.
I'd like an alarm that rings at 05:45.
Set the lights to 48 percent for me.
Please adjust the brightness in the study.
Can I get the lights set to 71%?
I need you to change the kitchen light level.
Put the lighting at 32 percent please.
Could you set the bedroom brightness for me?
Make the lights shine at 89%, thanks.
Set the brightness of the hall lights.
Could you set the temperature to 21 degrees?
I'd like to adjust the heating in the lounge.
Set the thermostat to 19 degrees please.
Change the temperature in the dining room for me.
Get the heating set to 24 degrees.
Can you adjust the guest room thermostat?
I'd like the temperature set at 17 degrees.
Please set the heat level in the loft.
I need some apples on my shopping list.
Put 14 items on my shopping list please.
Could you add pencils to my list of things to buy?
Add a quantity of 6 to the shopping list.
Make sure bread rolls are on my grocery list.
Please put some red onions on the shopping list.
Add batteries to the list for my next shop.
Would you list 12 of something on my shopping list?
""",
    "unrelated": """
Please snooze the alarm that's ringing for another 8 minutes.
Cancel my wake-up alarm for Tuesday at 07:30.
Change the Monday 06:45 alarm to 07:15.
Which alarms are switched on for Wednesday?
Let me sleep another 10 minutes. Snooze that alarm.
Make the alarm on Friday at 08:00 a bit louder.
Delete all the alarms I set for Saturday.
Switch off the alarm going off right now.
Pause the timer I started for my tea.
How much time is left on my 25 minute timer?
Add 4 more minutes to the running timer.
Please stop the countdown for the oven.
Can you resume my paused 15 minute timer?
Knock 3 minutes off the kitchen timer.
Cancel all the timers that are still going.
Rename the 40 minute timer to laundry.
Remove 5 apples from the shopping list.
Tell me how many mugs are on my list.
Mark the 8 bread rolls as bought.
Can you read my grocery list out loud?
Send my shopping list to Sam.
Empty my shopping list before the next shop.
Check whether I already have tea bags on my list.
Order 12 pencils online for me.
What temperature is the office right now?
Check if the garage lights are still on.
Turn the kitchen lights blue.
Make the bedroom lights flash twice.
Show me the heating history for the lounge.
How bright are the dining room lights?
Lock the door to the study.
Draw the blinds in the guest room.
Can you text Alex that I'm running late?
Call Mum on my mobile.
Tell me if it'll rain on Sunday.
Play the news in the bathroom.
Take a photo of the shopping list.
Get directions to the nearest train station.
Please turn the radio down to 20 percent.
Find a recipe that uses 3 lemons.
""",
}

_TIMERS = (
    (7, "Give me a 7 minute countdown for my eggs."),
    (32, "I need a timer that'll ring in 32 minutes."),
    (15, "Can you time 15 minutes for me?"),
    (110, "Please start a timer lasting 110 minutes."),
    (3, "I'm brewing tea. Put a timer on for 3 minutes."),
    (48, "Get a 48 minute timer going, would you?"),
    (25, "I'd like to run a countdown for 25 minutes."),
    (90, "Start counting down from 90 minutes please."),
    (12, "A timer for 12 minutes would be handy."),
    (64, "Set me up with a 64 minute timer."),
    (4, "For the pasta, could you start a 4 minute timer?"),
    (135, "Have a timer go off in 135 minutes."),
    (28, "Time my break for 28 minutes, please."),
    (180, "I want a 180 minute countdown starting now."),
    (1, "Can I have a timer for just 1 minute?"),
    (53, "Put 53 minutes on a new timer for me."),
    (9, "Please count down 9 minutes starting now."),
    (76, "I'll need a 76 minute timer for the oven."),
    (215, "Start a fresh countdown of 215 minutes."),
    (40, "Let's get a timer started for 40 minutes."),
)

_LIGHTS = (
    ("study", 24, "Make the study lights 24 percent as bright as they can go."),
    ("garage", 93, "Bring the garage lighting up to 93%."),
    ("dining room", 55, "Could we have the dining room lights at 55 percent?"),
    ("guest room", 18, "For the guest room, please dim the lights to 18%."),
    ("kitchen", 82, "I want 82 percent brightness in the kitchen."),
    ("office", 67, "Adjust the lights in my office to 67%."),
    ("hall", 35, "Set the hall lights so they're at 35 percent."),
    ("studio", 100, "Take the studio lights all the way up to 100%."),
    ("bathroom", 11, "I'd like the bathroom lights down at 11 percent."),
    ("loft", 79, "Put the lighting at 79% in the loft."),
    ("lounge", 46, "Can you give me 46 percent brightness in the lounge?"),
    ("bedroom", 8, "Dim my bedroom lights to 8% for the night."),
    ("garage", 61, "Please get the lights in the garage to 61 percent brightness."),
    ("guest room", 40, "I'd prefer 40% for the guest room lights. Set that please."),
    ("office", 73, "Turn the office lighting up to 73 percent for me."),
    ("kitchen", 29, "Please bring the kitchen lights down to 29%."),
    ("study", 58, "In the study, change the brightness to 58 percent."),
    ("hall", 16, "Would you put the hall lighting on 16%?"),
    ("dining room", 86, "Give the dining room 86 percent light, please."),
    ("lounge", 50, "Let's set the lounge light level at 50%."),
)

_HEAT = (
    ("bathroom", 24, "Warm the bathroom up to 24 degrees for me."),
    ("studio", 19, "Can I get the studio thermostat set at 19 degrees?"),
    ("guest room", 21, "Please make it 21 degrees in the guest room."),
    ("study", 17, "Turn the study heating down to 17 degrees."),
    ("office", 22, "I'd like the office kept at 22 degrees."),
    ("hall", 16, "Put the thermostat in the hall on 16 degrees."),
    ("kitchen", 20, "Could you bring the kitchen to 20 degrees?"),
    ("lounge", 23, "I want the lounge heating at 23 degrees please."),
    ("bedroom", 18, "For bedtime, set the bedroom temperature to 18 degrees."),
    ("dining room", 25, "Take the heating up to 25 degrees in the dining room."),
    ("loft", 15, "I'd prefer 15 degrees in the loft. Adjust the heat please."),
    ("garage", 19, "Have the garage thermostat hold at 19 degrees."),
    ("studio", 26, "Get the studio nice and warm at 26 degrees."),
    ("dining room", 21, "Make the dining room 21 degrees, would you?"),
    ("bathroom", 27, "Can we have the bathroom at 27 degrees?"),
    ("lounge", 18, "Bring the lounge temperature down to 18 degrees for me."),
    ("study", 22, "Set a temperature of 22 degrees in the study."),
    ("office", 20, "Adjust the heating so the office is at 20 degrees."),
    ("bedroom", 16, "I need the bedroom thermostat on 16 degrees."),
    ("guest room", 23, "Please heat the guest room to 23 degrees before bed."),
)

_ALARMS = (
    ("tuesday", "06:15", "Make sure my alarm goes off at 06:15 on Tuesday."),
    ("friday", "07:45", "I need waking up at 07:45 this Friday."),
    ("sunday", "09:00", "Please get me up on Sunday at 09:00 with an alarm."),
    ("wednesday", "05:30", "I'd like a Wednesday alarm that rings at 05:30."),
    ("monday", "08:15", "Can I get a wake-up alarm for Monday at 08:15?"),
    ("saturday", "10:45", "Let an alarm ring at 10:45 on Saturday for me."),
    ("thursday", "04:00", "Set me an early alarm, Thursday at 04:00 please."),
    ("friday", "14:30", "For my nap on Friday, wake me at 14:30."),
    ("tuesday", "07:00", "Get an alarm set up for 07:00 on Tuesday."),
    ("sunday", "06:45", "I'd like you to wake me at 06:45 on Sunday."),
    ("wednesday", "12:15", "Have an alarm sound this Wednesday at 12:15."),
    ("monday", "05:45", "An alarm for Monday at 05:45, if you please."),
    ("saturday", "08:30", "Could you wake me up this Saturday at 08:30?"),
    ("thursday", "16:00", "Put an alarm on for 16:00 this Thursday."),
    ("monday", "07:15", "On Monday I want my wake-up alarm to ring at 07:15."),
    ("friday", "06:00", "Please set my phone to wake me on Friday at 06:00."),
    ("sunday", "11:30", "I want an alarm to go off on Sunday at 11:30."),
    ("tuesday", "03:45", "Give me a 03:45 alarm on Tuesday for my flight."),
    ("thursday", "09:15", "Let's have a wake-up alarm at 09:15 on Thursday."),
    ("wednesday", "08:00", "Make a new alarm for Wednesday morning at 08:00."),
)

_ITEMS = (
    ("tea bags", 40, "Put 40 tea bags down on my shopping list."),
    ("apples", 7, "Can you make a note to buy 7 apples on my grocery list?"),
    ("red onions", 3, "I'll need 3 red onions. Add them to the shopping list."),
    ("spoons", 12, "List 12 spoons among the things I need to buy."),
    ("carrots", 6, "Please include 6 carrots on the grocery list."),
    ("postcards", 15, "Add 15 postcards to my list for the shops."),
    ("bread rolls", 9, "My shopping list needs 9 bread rolls on it."),
    ("envelopes", 25, "Can we put 25 envelopes on the list of things to buy?"),
    ("green apples", 4, "Please pop 4 green apples onto my shopping list."),
    ("batteries", 16, "Write down 16 batteries on the shopping list for me."),
    ("peaches", 8, "I'd like 8 peaches added to my grocery list."),
    ("mugs", 5, "The next thing to put on my shopping list is 5 mugs."),
    ("limes", 10, "Make sure my grocery list includes 10 limes."),
    ("notebooks", 2, "On the shopping list, put me down for 2 notebooks."),
    ("tomatoes", 14, "Let's add 14 tomatoes to the list for groceries."),
    ("pencils", 36, "Please put 36 pencils on my list of things to get."),
    ("bagels", 11, "Add an entry for 11 bagels to my shopping list."),
    ("plates", 20, "Could you list 20 plates for my next shopping trip?"),
    ("bananas", 13, "I need to buy 13 bananas. Put those on the grocery list."),
    ("pens", 30, "Stick 30 pens on the shopping list as well, please."),
)


def _event(line):
    title = re.findall(r"<([^<>]+)>", line)
    day = re.findall(r"\b(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day\b", line)
    time = re.findall(r"\b\d\d:\d\d\b", line)
    (title,), (day,), (time,) = title, day, time
    return line.replace(f"<{title}>", title), dict(title=title, day=day.lower(), time=time)


def build() -> list[dict]:
    """Return fresh records in deterministic authoring order."""
    rows = []

    def add(group, prompt, tool, pair=None, **args):
        row = dict(id=f"sft-{len(rows) + 1:04d}", prompt=prompt,
                   target=dict(tool=tool, args=args), group=group)
        if pair is not None:
            row["pair"] = pair
        rows.append(row)

    for group, lines in (("cancel", _CANCEL), ("modify", _MODIFY), ("query", _QUERY)):
        for number, line in enumerate(lines.strip().splitlines(), 1):
            pair = f"{group}-{number:02d}"
            choice = r"\[([^|\]]*)\|([^\]]*)\]"
            create, args = _event(re.sub(choice, r"\1", line))
            other, same = _event(re.sub(choice, r"\2", line))
            if same != args:
                raise ValueError(f"mismatched event in {pair}")
            add("create", create, "add_event", pair, **args)
            add(group, other, "unsupported", pair)

    for line in _CREATE.strip().splitlines():
        prompt, args = _event(line)
        add("create", prompt, "add_event", **args)
    for group, lines in _SINGLE.items():
        for prompt in lines.strip().splitlines():
            add(group, prompt, "clarify" if group == "missing" else "unsupported")
    for minutes, prompt in _TIMERS:
        add("action", prompt, "set_timer", minutes=minutes)
    for room, percent, prompt in _LIGHTS:
        add("action", prompt, "set_light", room=room, percent=percent)
    for room, degrees, prompt in _HEAT:
        add("action", prompt, "set_heat", room=room, degrees=degrees)
    for day, time, prompt in _ALARMS:
        add("action", prompt, "set_alarm", day=day, time=time)
    for item, quantity, prompt in _ITEMS:
        add("action", prompt, "add_item", item=item, quantity=quantity)
    return rows

