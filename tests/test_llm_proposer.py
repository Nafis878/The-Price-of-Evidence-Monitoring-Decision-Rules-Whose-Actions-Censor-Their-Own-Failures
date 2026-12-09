from phmbench.certify import certify
from phmbench.env.replay import Replay
from phmbench.propose import LLMProposer, age_grid, parse_rules
from phmbench.specs import safety_spec
from tests.test_predict_propose import _fleet

ANSWER = """Here are rules:
```
when t >= 60 do replace
else continue
---
when mean(x.s, 5) > 0.6 + 5 * w.op do replace
---
when h.hs == 0 do replace
---
when x.s >> 3 do replace
---
when trend(x.s, 10) > 0.01 and t > 50 do replace
when x.s > 5.5 do inspect
else continue
```"""


def test_parse_rules_drops_invalid_and_hidden():
    rules, bad = parse_rules(ANSWER)
    assert len(rules) == 3 and bad == 2


def test_llm_proposer_orders_and_certifies():
    f = _fleet(150, seed=2)
    env = Replay(f, safety_spec(5))
    seen = {}

    def fake_llm(prompt):
        seen["prompt"] = prompt
        return ANSWER

    history = [{"rule_text": "when t >= 70 do replace\nelse continue", "upper_bound": 0.05, "n": 40,
                "issued_step": 0, "revoked_step": 300, "revocation_reason": "claim: violation rate exceeds eps"}]
    prop = LLMProposer(fake_llm, k=4, memory=lambda: history, include=age_grid(n=5))
    cands = prop(env, f.ids[:40])
    assert "x.s" in seen["prompt"] and "revoked after 300 steps" in seen["prompt"] and "G (rul <= 5" in seen["prompt"]
    assert len(cands) == 3 + 5 and prop.log[-1]["invalid"] == 2
    lost = [env.run(r, f.ids[:40])["rul_at_end"].mean() for r in cands]
    assert all(a >= b - 1e-9 for a, b in zip(lost, lost[1:]))           # most conservative first
    assert certify(env, cands, f.ids[40:110], 0.1, 0.1).ok
