"""LLM rule proposer with episodic memory of past certificates.

The language model is any function ``generate(prompt: str) -> str`` (local open-weight model, an
OpenAI-compatible server, or a stub in tests). It never touches the guarantee: its text is parsed by
the rule DSL (invalid rules and rules reading hidden truth are dropped), candidates are ranked
from most to least conservative **on proposal data only**, and the certifier decides.

Prompt contents: domain description, the spec and ε, the features a rule may use with summary
statistics from the proposal assets, the baseline rule families, and the memory: every past
certificate (rule, how long it lived, why it was revoked).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from phmbench.rules.dsl import Rule, RuleError

PROMPT = """You design maintenance decision rules for a fleet of {domain} assets.
A rule is a list of lines `when <condition> do <action>` plus `else continue`; the first matching
line decides. Actions: replace, inspect, continue. Conditions compare features with numbers using
< <= > >= == != and combine with and/or/not. Window functions over the last k steps:
mean(f,k) std(f,k) min(f,k) max(f,k) trend(f,k) delta(f,k). `t` is the asset's age in steps.

Safety requirement (signal temporal logic): {spec}
A rule will only be deployed if, on held-out assets, at most {eps:.0%} of assets violate it
(statistically certified). Among certified rules the one with the lowest cost per operating cycle
is chosen (replacement cost {c_rep}, failure cost {c_fail}, inspection cost {c_insp}), so do not
replace much earlier than necessary.

Features (proposal-data statistics: mean / 5% / 95%, and value in the last 10% of life):
{features}

Past certificates (most recent last):
{memory}

Propose {k} different rules, from most cautious to most aggressive. Output only the rules, each
separated by a line containing exactly `---`.
"""


def feature_table(replay, proposal_ids, max_features: int = 25) -> str:
    rows = []
    frames = [replay.frame(a).assign(_rul=replay._traj[a].rul) for a in proposal_ids]
    df = pd.concat(frames, ignore_index=True)
    late = df[df["_rul"] <= df.groupby(np.zeros(len(df)))["_rul"].transform(lambda r: np.quantile(r, 0.1))]
    cols = [c for c in df.columns if c.startswith(("p.", "x.", "w.")) or c == "t"]
    # put predictor outputs first, then the features that move most towards end of life
    def shift(c):
        sd = df[c].std()
        return abs(late[c].mean() - df[c].mean()) / sd if sd > 0 else 0.0
    cols = sorted(cols, key=lambda c: (not c.startswith("p."), -shift(c)))[:max_features]
    for c in cols:
        v = df[c].dropna()
        if v.empty:
            continue
        rows.append(f"  {c}: {v.mean():.4g} / {v.quantile(0.05):.4g} / {v.quantile(0.95):.4g}; "
                    f"late life {late[c].mean():.4g}")
    return "\n".join(rows)


def memory_text(history: list[dict], max_items: int = 8) -> str:
    if not history:
        return "  (none yet)"
    out = []
    for h in history[-max_items:]:
        life = ("still active" if h.get("revoked_step") is None
                else f"revoked after {h['revoked_step'] - (h.get('issued_step') or 0)} steps: {h.get('revocation_reason', '')}")
        rule = h["rule_text"].replace("\n", " | ")
        out.append(f"  - {rule}  [bound {h['upper_bound']:.3f} on n={h['n']}; {life}]")
    return "\n".join(out)


def parse_rules(text: str) -> tuple[list[Rule], int]:
    """Rules found in an LLM answer and the number of blocks that failed to parse."""
    text = re.sub(r"```[a-z]*", "", text)
    rules, bad = [], 0
    for block in re.split(r"^\s*-{3,}\s*$", text, flags=re.M):
        lines = [l.strip() for l in block.strip().splitlines() if l.strip().startswith(("when", "else"))]
        if not lines:
            continue
        try:
            rules.append(Rule.parse("\n".join(lines)))
        except RuleError:
            bad += 1
    return rules, bad


def conservativeness(replay, rules: list[Rule], proposal_ids) -> list[float]:
    """Mean true RUL left at the end of the episode on proposal assets (higher = more cautious)."""
    out = []
    for r in rules:
        try:
            res = replay.run(r, proposal_ids)
        except Exception:
            out.append(-np.inf)
            continue
        out.append(float(res["rul_at_end"].fillna(-1).mean()))
    return out


class LLMProposer:
    """``LLMProposer(generate)(replay, proposal_ids) -> list[Rule]`` (most conservative first)."""

    def __init__(self, generate, k: int = 8, domain: str = "turbofan engine", memory=None, include=None, eps: float = 0.1,
                 rounds: int = 1):
        self.generate, self.k, self.domain, self.rounds, self.eps = generate, k, domain, rounds, eps
        self.memory = memory                      # callable -> list[dict] (e.g. CertificateStore.history)
        self.include = include                    # optional baseline proposer whose rules are added
        self.log: list[dict] = []

    def prompt(self, replay, proposal_ids) -> str:
        c = replay.costs
        return PROMPT.format(domain=self.domain, spec=replay.spec.text, eps=self.eps,
                             c_rep=c.replace, c_fail=c.failure, c_insp=c.inspect,
                             features=feature_table(replay, proposal_ids),
                             memory=memory_text(self.memory() if self.memory else []), k=self.k)

    def __call__(self, replay, proposal_ids) -> list[Rule]:
        rules, bad = [], 0
        for _ in range(self.rounds):
            text = self.generate(self.prompt(replay, proposal_ids))
            got, b = parse_rules(text)
            rules += got
            bad += b
        if self.include is not None:
            rules += self.include(replay, proposal_ids)
        uniq = list({r.hash: r for r in rules}.values())
        score = conservativeness(replay, uniq, proposal_ids)
        order = sorted(range(len(uniq)), key=lambda i: -score[i])
        self.log.append({"parsed": len(got) if self.rounds else 0, "invalid": bad, "unique": len(uniq)})
        return [uniq[i] for i in order]


def hf_generator(model_id: str = "Qwen/Qwen2.5-7B-Instruct", max_new_tokens: int = 900, temperature: float = 0.7,
                 load_in_4bit: bool = True, seed: int = 0):
    """Local open-weight model via transformers (Colab/Kaggle T4: 7B in 4-bit). Imported lazily."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_id)
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16) if load_in_4bit else None
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", quantization_config=q)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def generate(prompt: str) -> str:
        torch.manual_seed(int(gen.seed() % 2**31))
        msgs = [{"role": "user", "content": prompt}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=0.95)
        return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    return generate


def openai_compatible_generator(base_url: str, model: str, api_key: str = "none", temperature: float = 0.7):
    """Any OpenAI-compatible endpoint (vLLM, Ollama, llama.cpp server). Imported lazily."""
    import json
    import urllib.request

    def generate(prompt: str) -> str:
        body = json.dumps({"model": model, "temperature": temperature,
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", body,
                                     {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]
    return generate
