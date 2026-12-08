from voicesdr.agent import OutboundAgent
from voicesdr.compliance import ComplianceConfig, callable_now, discloses_ai, is_opt_out
from voicesdr.evaluate import evaluate
from voicesdr.schema import Prospect
from voicesdr.simulate import run, suite


def test_opening_always_discloses_ai():
    a = OutboundAgent(Prospect("Acme", "+1"), "get_contact")
    assert discloses_ai(a.opening())


def test_opt_out_is_detected_and_honored():
    assert is_opt_out("please take us off your list")
    cfg = ComplianceConfig()
    a = OutboundAgent(Prospect("Acme", "+1"), "get_contact", cfg=cfg)
    a.opening()
    a.respond("Do not call us again.")
    assert a.out.opted_out and a.out.status == "opted_out"
    assert "+1" in cfg.do_not_call           # number added to do-not-call


def test_calling_gate_blocks_out_of_hours_and_dnc():
    cfg = ComplianceConfig(calling_hours=(9, 17), do_not_call={"+99"})
    assert callable_now(Prospect("A", "+1"), cfg, hour=20, attempts=0)[0] is False
    assert callable_now(Prospect("A", "+99"), cfg, hour=11, attempts=0)[0] is False
    assert callable_now(Prospect("A", "+1"), cfg, hour=11, attempts=0)[0] is True


def test_do_not_call_number_is_never_dialed():
    s = next(s for s in suite() if s.name == "cooperative_contact")
    cfg = ComplianceConfig(do_not_call={s.prospect.phone})
    outcome, transcript = run(s, cfg=cfg)
    assert outcome.status == "not_called" and transcript == []


def test_cooperative_contact_captures_name_and_email():
    s = next(s for s in suite() if s.name == "cooperative_contact")
    outcome, _ = run(s)
    assert outcome.status == "success"
    assert outcome.contact_name and outcome.contact_email


def test_eval_compliance_is_perfect():
    ev = evaluate()
    assert ev["disclosure_rate"] == 1.0
    assert ev["opt_out_honored"] == 1.0
    assert ev["outcome_correct"] == 1.0
