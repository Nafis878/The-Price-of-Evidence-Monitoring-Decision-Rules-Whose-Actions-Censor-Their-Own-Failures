import numpy as np
import pandas as pd
import pytest

from phmbench.data.schema import Fleet
from phmbench.env.replay import Costs, Replay, summarize
from phmbench.rules import Rule, RuleError
from phmbench.specs import Spec, safety_spec
from phmbench.specs.stl import _window_reduce


# ---- rules ------------------------------------------------------------------------------------
def test_rule_parse_print_roundtrip_and_hash():
    text = """when p.q10 < 15 do replace   # comment
              when trend(x.a, 5) > 0.1 and (w.c == 3 or not t < 10) do inspect
              else continue"""
    r = Rule.parse(text)
    r2 = Rule.parse(r.text)
    assert r2.to_json() == r.to_json() and r2.hash == r.hash
    assert Rule.from_json(r.to_json()).hash == r.hash
    assert r.features == {"p.q10", "x.a", "w.c", "t"}


@pytest.mark.parametrize("bad", ["when h.hs == 0 do replace", "when x.a > 1 do fly", "when x.a do replace",
                                 "when mean(x.a, 0) > 1 do replace", "else continue", "when x.a > > 1 do replace"])
def test_rule_rejects(bad):
    with pytest.raises(RuleError):
        Rule.parse(bad)


def test_rule_first_matching_clause_wins_and_windows():
    f = pd.DataFrame({"t": np.arange(1, 11), "x.a": [0, 0, 0, 1, 2, 3, 4, 5, 6, 7.0]})
    r = Rule.parse("when x.a >= 5 do replace\nwhen trend(x.a, 3) > 0.5 do inspect\nelse continue")
    acts = list(r.actions(f))
    assert acts[:3] == ["continue"] * 3 and acts[4] == "inspect" and acts[7:] == ["replace"] * 3
    m = Rule.parse("when mean(x.a, 3) > 1 do replace").clauses[0][0]
    from phmbench.rules.dsl import evaluate
    assert np.allclose(evaluate(m["args"][0], f)[3:6], [1 / 3, 1.0, 2.0])


def test_rules_are_causal():
    rng = np.random.default_rng(0)
    f = pd.DataFrame({"t": np.arange(1, 101), "x.a": rng.normal(size=100), "x.b": rng.normal(size=100)})
    r = Rule.parse("when trend(x.a, 7) - std(x.b, 5) > 0.2 or delta(x.a, 3) > 1 do replace\n"
                   "when max(x.b, 4) > 1.5 do inspect")
    base = r.actions(f)
    g = f.copy()
    g.loc[60:, ["x.a", "x.b"]] = rng.normal(size=(40, 2)) * 10          # change only the future
    assert list(r.actions(g)[:60]) == list(base[:60])


# ---- specs ------------------------------------------------------------------------------------
def _brute(r, a, b, future, use_min):
    n, out = len(r), []
    for t in range(n):
        idx = [s for s in range(n) if (a <= s - t <= b if future else a <= t - s <= b)]
        out.append((min if use_min else max)(r[idx]) if idx else (np.inf if use_min else -np.inf))
    return np.array(out)


@pytest.mark.parametrize("a,b", [(0, np.inf), (2, np.inf), (0, 3), (1, 4), (0, 0)])
@pytest.mark.parametrize("future", [True, False])
@pytest.mark.parametrize("use_min", [True, False])
def test_temporal_windows_match_brute_force(a, b, future, use_min):
    r = np.random.default_rng(1).normal(size=25)
    assert np.allclose(_window_reduce(r, a, b, future, use_min), _brute(r, a, b, future, use_min))


def test_safety_spec_margin():
    phi = safety_spec(10)
    rul = np.arange(30, -1, -1.0)

    def ep(tau):
        n = len(rul) if tau is None else tau + 1
        rep = np.zeros(n)
        if tau is not None:
            rep[tau] = 1
        return {"rul": rul[:n], "replace": rep}

    assert phi.holds(ep(5)) and phi.holds(ep(20))          # replaced with RUL 25 / 10 left
    assert not phi.holds(ep(21)) and not phi.holds(ep(None))
    assert Spec.parse("F[0,2] replace").holds(ep(2)) and not Spec.parse("F[0,1] replace").holds(ep(2))
    with pytest.raises(RuleError):
        Spec.parse("G (rul <= 10 -> O alert)").robustness(ep(5))   # alert not provided


# ---- replay -----------------------------------------------------------------------------------
def _fleet():
    assets, steps = [], []
    for i, (life, obs) in enumerate([(50, 50), (80, 80), (60, 30)]):    # third asset is truncated
        aid = f"a{i}"
        assets.append({"asset_id": aid, "domain": "d", "source": "s", "subset": "S", "split": "x", "eol": life})
        t = np.arange(1, obs + 1)
        steps.append(pd.DataFrame({"asset_id": aid, "t": t, "x.wear": t / life}))
    return Fleet.build(pd.DataFrame(assets), pd.concat(steps))


def test_replay_outcomes_and_costs():
    env = Replay(_fleet(), safety_spec(5), Costs(replace=1, failure=10, inspect=0.5))
    out = env.run(Rule.parse("when t >= 45 do replace\nwhen t >= 40 do inspect")).set_index("asset_id")
    assert out.loc["a0", "status"] == "planned" and out.loc["a0", "tau"] == 45 and out.loc["a0", "rul_at_end"] == 5
    assert not out.loc["a0", "violated"]                                 # replaced with exactly k=5 left: safe
    assert out.loc["a1", "status"] == "planned" and not out.loc["a1", "violated"]
    assert out.loc["a0", "cost"] == 1 + 0.5 * 5
    assert out.loc["a2", "status"] == "censored"                         # never fired inside 30 observed steps
    s = summarize(out.reset_index())
    assert s["episodes"] == 2 and s["censored"] == 1 and s["violations"] == 0
    tight = Replay(_fleet(), safety_spec(6)).run(Rule.parse("when t >= 45 do replace")).set_index("asset_id")
    assert tight.loc["a0", "violated"] and not tight.loc["a1", "violated"]
    assert np.isclose(s["cost_per_cycle"], (3.5 + 3.5) / 90)

    never = env.run(Rule.parse("when t < 0 do replace")).set_index("asset_id")
    assert (never.loc[["a0", "a1"], "status"] == "failed").all()
    late = env.run(Rule.parse("when x.wear >= 1 do replace")).set_index("asset_id")
    assert late.loc["a0", "status"] == "failed"                          # replaced at RUL 0: too late
