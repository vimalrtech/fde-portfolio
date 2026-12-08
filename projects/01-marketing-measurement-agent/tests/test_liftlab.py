import numpy as np
import pytest

from liftlab.agent import AnalystAgent, NaiveAgent
from liftlab.evals.metrics import groundedness, score
from liftlab.geolift import analyze_geolift
from liftlab.mmm import fit_mmm
from liftlab.optimize import optimize_budget
from liftlab.simulate import simulate
from liftlab.transforms import geometric_adstock, hill


def test_adstock_carries_over():
    out = geometric_adstock(np.array([1.0, 0, 0]), 0.5)
    assert out.tolist() == [1.0, 0.5, 0.25]


def test_hill_half_saturation():
    assert hill(np.array(2.0), k=2.0, s=1.3) == pytest.approx(0.5)


def test_public_copy_hides_answer_key():
    ds = simulate(0, experiment_channel="video")
    pub = ds.public()
    assert pub.truth == {}
    assert pub.experiment.true_lift == 0.0


@pytest.fixture(scope="module")
def clean():
    return simulate(seed=1)


def test_mmm_recovers_marginal_roi_ranking(clean):
    r = fit_mmm(clean.public(), n_boot=50, refit_transforms=5)
    assert max(r.mroi, key=r.mroi.get) == clean.truth["best_mroi_channel"]
    assert r.r2 > 0.9


def test_geolift_point_estimate_is_close():
    ds = simulate(seed=4, experiment_channel="video")
    res = analyze_geolift(ds.public())
    assert res.ci90[0] <= ds.truth["experiment"]["lift"] <= res.ci90[1]


def test_optimizer_keeps_budget_and_caps():
    params = simulate(0).truth["true_params"]
    cur = {"search": 100.0, "social": 90.0, "video": 120.0, "display": 70.0}
    out = optimize_budget(cur, params, population=100.0, max_change=0.3)
    assert sum(out["allocation"].values()) == pytest.approx(sum(cur.values()), rel=1e-4)
    assert all(abs(v) <= 30.01 for v in out["change_pct"].values())


def test_analyst_beats_naive_on_regret(clean):
    a, s = AnalystAgent(n_boot=50).run(clean.public())
    n, ns = NaiveAgent().run(clean.public())
    assert score(a, s, clean)["budget_regret"] < score(n, ns, clean)["budget_regret"]


def test_collinear_channels_get_low_confidence():
    ds = simulate(seed=300, collinear=("social", "display"))
    ans, _ = AnalystAgent(n_boot=50).run(ds.public())
    assert ans.overall_confidence == "low"
    assert any(f.startswith("collinear:") for f in ans.flags)


def test_groundedness_catches_invented_numbers(clean):
    ans, sess = AnalystAgent(n_boot=30).run(clean.public())
    assert groundedness(ans.answer, sess) == 1.0
    assert groundedness("search returns 9.876 per euro", sess) == 0.0
