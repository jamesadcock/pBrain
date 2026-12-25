"""Only a completed, valid clarification may trigger optional preview text."""
import pytest

from pBrain.intent_repair_questions import GENERAL, question

CLARIFY = dict(ended=True, text='{"tool":"clarify","args":{}}')


@pytest.mark.parametrize("prompt,expected", [
    ("Schedule swimming on Thursday.", "time"),
    ("Put choir in the diary at 12:45.", "day"),
    ("Create an event on Tuesday at 10:15.", "call the event"),
    ("Schedule an art class.", "day and time"),
    ("Change brightness to 66%.", "room"),
    ("Set the guest room lights.", "brightness"),
    ("Set the thermostat to 18 degrees.", "room"),
    ("Adjust the dining room heating.", "temperature"),
    ("Put tea bags on my grocery list.", "how many"),
    ("Add 4 to my shopping list.", "which item"),
    ("Set an alarm at 06:45.", "day"),
    ("Start my countdown.", "minutes"),
])
def test_specific_question_for_a_missing_field(prompt, expected):
    before = CLARIFY.copy()
    answer = question(prompt, CLARIFY)
    assert expected in answer.casefold() and answer.endswith("?")
    assert CLARIFY == before


@pytest.mark.parametrize("prompt", [
    "Please help.", "Change my alarm and my lights.", "Schedule tennis on Monday at 09:00.",
])
def test_no_guess_for_ambiguous_or_already_complete_requests(prompt):
    assert question(prompt, CLARIFY) == GENERAL


@pytest.mark.parametrize("prediction", [
    {}, dict(CLARIFY, ended=False), dict(CLARIFY, ended=1), dict(CLARIFY, text=None),
    dict(CLARIFY, text='{"tool":"clarify"'),
    dict(CLARIFY, text='{"tool":"unsupported","args":{}}'),
    dict(CLARIFY, text='{"tool":"set_timer","args":{"minutes":5}}'),
    dict(CLARIFY, text='{"tool":"clarify","args":{"room":"kitchen"}}'),
    dict(CLARIFY, text='{"tool":"clarify","args":{},"other":1}'),
    dict(CLARIFY, text='{"tool":"unsupported","tool":"clarify","args":{}}'),
])
def test_ignore_other_outputs(prediction):
    assert question("Set the brightness to 50%.", prediction) is None
