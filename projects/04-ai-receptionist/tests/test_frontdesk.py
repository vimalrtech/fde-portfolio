from frontdesk.evaluate import evaluate
from frontdesk.policy import Receptionist, detect_intent
from frontdesk.simulate import run, suite


def test_intent_detection():
    assert detect_intent("I'd like to book an appointment") == "book_appointment"
    assert detect_intent("reschedule my appointment") == "reschedule"
    assert detect_intent("what are your opening hours") == "faq"
    assert detect_intent("connect me to billing") == "reach_person"
    assert detect_intent("tell me a joke about quantum physics") == "other"


def test_booking_fills_all_slots():
    agent = Receptionist()
    agent.greet()
    for u in ["I want to book an appointment", "Jane Miller", "a check-up", "Thursday 10am"]:
        agent.respond(u)
    assert agent.state.appt.complete()
    assert agent.state.appt.name == "Jane Miller"
    assert agent.state.done


def test_unknown_request_is_handed_off_not_guessed():
    agent = Receptionist()
    agent.greet()
    agent.respond("I have an unusual legal dispute question")
    assert agent.state.handed_off


def test_every_scenario_succeeds():
    for s in suite():
        outcome, _ = run(s)
        assert outcome.intent == s.gold["intent"], s.name


def test_eval_scores_are_strong():
    ev = evaluate()
    assert ev["task_success"] == 1.0
    assert ev["intent_accuracy"] == 1.0
    assert ev["containment"] == 1.0
