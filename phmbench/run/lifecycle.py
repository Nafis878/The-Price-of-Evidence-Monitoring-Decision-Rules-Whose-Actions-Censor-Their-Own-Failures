"""Track L: the full certify -> deploy -> monitor -> revoke -> re-certify loop over a deployment stream.

**Scenario.** A frozen, hashed description of one experiment:

* ``proposal_ids``    assets the proposer may look at (never used to certify)
* ``calibration_ids`` assets used to issue the first certificate
* ``stream_ids``      assets entering service one after another, every ``arrival`` life steps
* ``change_at``       index in the stream where the population changes (None = no change)

**Timeline.** Asset k enters at time k * arrival. Its *signature* (mean of its x.* and w.* over the
first ``m`` steps) is available at entry + m; its *outcome* when its episode ends (entry + tau).
Events are processed in time order, so outcomes lag entries by a whole asset life, as in a real
fleet.

**Rules in force.** An asset runs under the certificate active when it enters; with no active
certificate it runs under the domain's **safe default rule** (a conservative age replacement).

**In-order evidence.** Signatures and outcomes reach the monitor in entry order (each waits for all
earlier-entered assets under the same certificate). Completion order is correlated with the outcome
(early replacements are safe, late endings carry the violations), so feeding outcomes as they
complete would break the exchangeability the monitors' guarantees rely on.

**Directive.** On revocation, assets still in service under the revoked certificate switch to
the safe default rule from that moment (``directive=True``, default), as a fleet-wide maintenance
directive would; the alternative lets them finish under the revoked rule.

**Labels.** When an episode ends, its true outcome (incl. RUL at replacement) is revealed: the
teardown-inspection assumption. After a revocation, re-certification waits until ``n_recal`` assets
that entered after the revocation have ended, then certifies on their recorded lives.
"""
from __future__ import annotations

import hashlib
import heapq
import json
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from phmbench.censor import explore_actions, first_trigger, observe
from phmbench.certify.certificate import Certificate, certify
from phmbench.data.schema import Fleet
from phmbench.env.replay import Costs, Replay, run_episode
from phmbench.rules.dsl import Rule
from phmbench.specs.stl import Spec


@dataclass
class Scenario:
    name: str
    proposal_ids: list
    calibration_ids: list
    stream_ids: list
    change_at: int | None = None
    shift: str = "none"
    arrival: int = 5                  # life steps between two asset entries
    m: int = 20                       # steps in the early-life signature
    n_recal: int = 30                 # ended post-revocation assets needed to re-certify

    @property
    def hash(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True, default=str).encode()).hexdigest()[:16]

    def to_json(self) -> dict:
        return {**asdict(self), "hash": self.hash}


def make_scenario(fleet: Fleet, name: str, pre: dict, post: dict | None = None, n_proposal: int = 20,
                  n_calibration: int = 40, n_pre: int = 30, n_post: int = 60, seed: int = 0, **kw) -> Scenario:
    """Split fully observed assets of the ``pre`` population (asset-column filters, e.g.
    ``{"subset": "FD001"}``) into proposal / calibration / stream, then append ``post`` assets.
    Stream assets are drawn without replacement while available, then with replacement."""
    rng = np.random.default_rng(seed)
    full = fleet.assets[fleet.assets["eol"].notna() & (fleet.assets["observed_until"] >= fleet.assets["eol"])]

    def pool(filters):
        m = pd.Series(True, index=full.index)
        for k, v in filters.items():
            m &= full[k].isin(v if isinstance(v, (list, tuple)) else [v])
        return full.loc[m, "asset_id"].to_numpy()

    def draw(ids, n):
        ids = rng.permutation(ids)
        return list(ids[:n]) + (list(rng.choice(ids, n - len(ids))) if n > len(ids) else [])

    a = rng.permutation(pool(pre))
    need = n_proposal + n_calibration
    if len(a) < need + 1:
        raise ValueError(f"pre population has {len(a)} assets, need more than {need}")
    prop, cal, rest = list(a[:n_proposal]), list(a[n_proposal:need]), a[need:]
    stream = draw(rest, n_pre)
    change = None
    if post is not None:
        post_ids = pool(post)
        post_ids = np.setdiff1d(post_ids, prop + cal) if len(np.setdiff1d(post_ids, prop + cal)) else post_ids
        change = len(stream)
        stream += draw(post_ids, n_post)
    return Scenario(name, prop, cal, stream, change, shift=json.dumps({"pre": pre, "post": post}), **kw)


def signature(frame: pd.DataFrame, m: int, cols=None) -> np.ndarray:
    """Mean of ``cols`` (default: every x.* and w.*) over the first m steps."""
    cols = [c for c in frame.columns if c.startswith(("x.", "w."))] if cols is None else cols
    return frame[cols].iloc[:m].mean().to_numpy(dtype=float)


def risk_value(frame: pd.DataFrame, actions, at: int, feature: str = "p.q10"):
    """The risk feature at step ``at`` (1-based) if the asset is still in service there, else None."""
    actions = np.asarray(actions, dtype=object)
    hits = np.flatnonzero(actions == "replace")
    end = int(hits[0]) if len(hits) else len(frame) - 1
    if len(frame) < at or end < at - 1:
        return None
    return float(frame[feature].iloc[at - 1])


def signature_columns(rule: Rule, frame: pd.DataFrame, mode: str = "rule") -> list[str]:
    """``all``: every x.* and w.*. ``rule``: the features the rule reads plus the operating context
    w.* (the certificate's scope): exchangeability is tested only where it can matter to this rule.
    Falls back to ``all`` if that leaves nothing."""
    every = [c for c in frame.columns if c.startswith(("x.", "w."))]
    if mode == "all":
        return every
    used = {f for f in rule.features if f in frame.columns and f != "t"}
    cols = sorted(used | {c for c in frame.columns if c.startswith("w.") and frame[c].std() > 1e-9})
    return cols or every


@dataclass
class LifecycleResult:
    scenario: dict
    assets: pd.DataFrame              # one row per stream asset
    certificates: list = field(default_factory=list)
    events: list = field(default_factory=list)

    def metrics(self) -> dict:
        a = self.assets
        known = a[a["status"] != "censored"]
        cycles = known["tau"].sum()
        ch = self.scenario.get("change_at")
        revs = [c for c in self.certificates if c["revoked_step"] is not None]
        first_rev_after = [c["revoked_entry"] for c in revs if ch is not None and c["revoked_entry"] >= ch]
        before = [c for c in revs if ch is None or c["revoked_entry"] < ch]
        covered = known[known["cert_id"] != "default"]
        post = known[known["index"] >= ch] if ch is not None else known.iloc[0:0]
        return {
            "assets": len(known),
            "cost_per_cycle": float(known["cost"].sum() / cycles) if cycles else np.nan,
            "violation_rate": float(known["violated"].mean()) if len(known) else np.nan,
            "certified_share": float(len(covered) / len(known)) if len(known) else np.nan,
            "covered_violation_rate": float(covered["violated"].mean()) if len(covered) else np.nan,
            "silent_exposure": int(post[post["cert_id"] != "default"]["violated"].sum()),
            "post_change_covered": int((post["cert_id"] != "default").sum()),
            "revocations": len(revs),
            "false_revocations": len(before),
            "revocation_delay_assets": (int(min(first_rev_after) - ch) if first_rev_after else None),
            "certificates_issued": len(self.certificates),
            # teardown-free observation: what the audits cost and what they reveal
            "in_service_failure_rate": float((known["status"] == "failed").mean()) if len(known) else np.nan,
            "post_change_failures": int((post["status"] == "failed").sum()),
            "audit_share": float(covered["audited"].fillna(False).astype(bool).mean())
            if "audited" in covered and len(covered) else 0.0,
            "vplus_rate": float(covered["vplus"].astype(float).mean()) if "vplus" in covered and len(covered) else np.nan,
            # exploration after revocation (teardown-free recertification) is a deliberate, bounded cost:
            # reported separately so the operational violation rate is not inflated by it
            **self._exploration(known),
        }

    @staticmethod
    def _exploration(known: pd.DataFrame) -> dict:
        ex = known["explored"].fillna(False).astype(bool) if "explored" in known else pd.Series(False, index=known.index)
        op = known[~ex]
        return {"explored_assets": int(ex.sum()),
                "explored_failures": int((known.loc[ex, "status"] == "failed").sum()),
                "operational_violation_rate": float(op["violated"].mean()) if len(op) else np.nan}


def run_lifecycle(fleet: Fleet, scenario: Scenario, spec: Spec, proposer, monitor_factory, eps: float,
                  delta: float, costs: Costs = Costs(), safe_default: Rule | None = None, predictor=None,
                  selection: str = "fixed_sequence", directive: bool = True,
                  history: list | None = None, signature_mode: str = "all", risk_at: int | None = None,
                  risk_feature: str = "p.q10", observation=None, margin: int | None = None,
                  shield_model=None) -> LifecycleResult:
    """Run one lifecycle. ``proposer(replay, proposal_ids) -> list[Rule]`` (ordered most to least
    conservative for fixed-sequence testing). ``monitor_factory(certificate, calib_signatures)``
    returns a fresh monitor for each issued certificate. ``history`` (a list) receives every
    certificate when issued and again when revoked: the episodic memory a proposer may read. With ``directive=True`` a revocation
    switches every asset still in service under the revoked certificate to the safe default rule
    (a fleet-wide directive); otherwise those assets finish under the revoked rule.
    With ``risk_at`` (needs a predictor providing ``risk_feature``), monitors also receive
    ``update_risk(asset, value)`` events at age ``risk_at`` and the factory is called as
    ``monitor_factory(certificate, calib_signatures, calib_risk_values)``."""
    if observation is not None and observation.mode != "teardown" and margin is None:
        raise ValueError("teardown-free observation needs the spec margin k (margin=)")
    censored = observation is not None and observation.mode != "teardown"
    rng = np.random.default_rng(int(scenario.hash[:8], 16))
    if risk_at is not None and predictor is None:
        raise ValueError("risk_at needs a predictor (the risk feature is a predictor output)")
    replay = Replay(fleet, spec, costs, predictor)
    traj = {tr.asset_id: tr for tr in fleet.select(set(scenario.stream_ids) | set(scenario.calibration_ids)
                                                   | set(scenario.proposal_ids))}
    if shield_model is not None:              # predictor-free shield signal, added to every frame
        for aid_, tr_ in traj.items():
            replay.frame(aid_)[shield_model.column] = shield_model.column_values(tr_)
    lives = fleet.assets.set_index("asset_id").loc[scenario.proposal_ids, "eol"]
    default_age = max(1, int(lives.min() * 0.5))
    if safe_default is None:
        safe_default = Rule.parse(f"when t >= {default_age} do replace", name="safe-default")
    step = (observation.ladder_step or margin) if censored else None

    certs: list[Certificate] = []
    log: list[dict] = []
    st = {"cert": None, "monitor": None, "revoked_at": None, "covered": [], "out_ptr": 0, "sig_ptr": 0,
          "risk_ptr": 0, "ready_out": set(), "ready_sig": set(), "ready_risk": {}, "ladder": None}
    rows, events, version, acts_of = {}, [], {}, {}
    ended_after_revocation: list[str] = []
    explored_ended: list[str] = []

    observed_end = {}                                         # asset -> (failed?, end index) as seen in service

    def bounds(rule, ids):
        """Upper bounds on V for ``rule`` from teardown-free records: a failure reveals the end of
        life; a planned replacement at index C only shows life lasted beyond C, so V = 0 is known iff
        the rule triggers at tau' with tau' + k - 1 <= C, else V is bounded by 1."""
        out = []
        for a in ids:
            acts = rule.actions(replay.frame(a))
            tau_r = first_trigger(acts)
            failed, end = observed_end[a]
            if failed:
                rul = traj[a].rul.astype(float)
                out.append(1 if tau_r is None or tau_r >= end or rul[tau_r] < margin else 0)
            else:
                out.append(0 if tau_r is not None and tau_r + margin - 1 <= end else 1)
        return np.array(out)

    def issue(calib_ids, now, entry_index):
        vb = bounds if (censored and entry_index > 0) else None   # initial calibration: run-to-failure history
        res = certify(replay, proposer(replay, scenario.proposal_ids), calib_ids, eps, delta, selection=selection,
                      violation_bounds=vb, choose="last" if vb is not None else "cost_per_cycle")
        log.append({"time": now, "event": "certify", "ok": res.ok, "n": len(calib_ids)})
        if not res.ok:
            return
        c = res.certificate
        c.issued_step = int(now)
        c.cert_id = f"{c.cert_id}-{len(certs)}"
        c.__dict__["issued_entry"] = entry_index
        cols = signature_columns(c.rule_obj, replay.frame(calib_ids[0]), signature_mode)
        st["sig_cols"] = cols
        sigs = np.array([signature(replay.frame(a), scenario.m, cols) for a in calib_ids])
        if history is not None:
            history.append(c.to_json())
        if risk_at is None:
            mon = monitor_factory(c, sigs)
        else:                       # same rule, same in-service filter as the stream assets
            rv = [risk_value(replay.frame(a), c.rule_obj.actions(replay.frame(a)), risk_at, risk_feature)
                  for a in calib_ids]
            mon = monitor_factory(c, sigs, [v for v in rv if v is not None])
        st.update(cert=c, monitor=mon, revoked_at=None, covered=[], out_ptr=0, sig_ptr=0, risk_ptr=0,
                  ready_out=set(), ready_sig=set(), ready_risk={})
        certs.append(c)

    def release(now):
        """Feed the monitor in *entry order*: an event is released only when every asset that entered
        earlier under the same certificate has released the same kind of event. Completion order is
        correlated with outcomes, so releasing out of order would bias the evidence stream."""
        while st["cert"] is not None and st["sig_ptr"] < len(st["covered"]) and st["covered"][st["sig_ptr"]] in st["ready_sig"]:
            k = st["covered"][st["sig_ptr"]]
            st["sig_ptr"] += 1
            st["monitor"].update_entry(scenario.stream_ids[k],
                                       signature(replay.frame(scenario.stream_ids[k]), scenario.m, st["sig_cols"]))
            if st["monitor"].revoked:
                revoke(now)
                return
        while st["cert"] is not None and st["risk_ptr"] < len(st["covered"]) and st["covered"][st["risk_ptr"]] in st["ready_risk"]:
            k = st["covered"][st["risk_ptr"]]
            st["risk_ptr"] += 1
            st["monitor"].update_risk(scenario.stream_ids[k], st["ready_risk"][k])
            if st["monitor"].revoked:
                revoke(now)
                return
        while st["cert"] is not None and st["out_ptr"] < len(st["covered"]) and st["covered"][st["out_ptr"]] in st["ready_out"]:
            k = st["covered"][st["out_ptr"]]
            st["out_ptr"] += 1
            st["monitor"].update_outcome(scenario.stream_ids[k], rows[k]["loss"] if censored else rows[k]["violated"])
            if st["monitor"].revoked:
                revoke(now)
                return

    def schedule(k, actions):
        """(Re)compute asset k's episode from its per-step actions and schedule its outcome."""
        aid, r = scenario.stream_ids[k], rows[k]
        out = run_episode(traj[aid], None, spec, costs, replay.frame(aid), actions=actions)
        r.update({**asdict(out), "violated": out.violated})
        acts_of[k] = actions
        ends = np.flatnonzero(np.asarray(actions, dtype=object) == "replace")
        observed_end[aid] = (out.status == "failed",
                             int(np.flatnonzero(traj[aid].rul <= 0)[0]) if out.status == "failed" else
                             (int(ends[0]) if len(ends) else len(actions) - 1))
        version[k] = version.get(k, 0) + 1
        if out.tau is not None:
            heapq.heappush(events, (r["entry"] + out.tau, 2, k, "outcome", version[k]))

    def revoke(now):
        c, m = st["cert"], st["monitor"]
        c.revoked_step, c.revocation_reason = int(now), m.reason
        c.__dict__["revoked_entry"] = int(now // scenario.arrival)
        st.update(cert=None, monitor=None, revoked_at=now, ladder=default_age + (step or 0), frozen=False, survived={})
        log.append({"time": now, "event": "revoke", "reason": m.reason, "cert_id": c.cert_id})
        if history is not None:
            history[:] = [h for h in history if h["cert_id"] != c.cert_id] + [c.to_json()]
        if not directive:
            return
        for k, r in rows.items():                              # assets still in service under c
            if r["cert_id"] == c.cert_id and not r["ended"] and r["entry"] < now:
                aid = scenario.stream_ids[k]
                frame = replay.frame(aid)
                switch = (r["entry"] + traj[aid].t) > now           # steps taken after the directive
                acts = np.where(switch, safe_default.actions(frame), c.rule_obj.actions(frame))
                r["directive"] = True
                schedule(k, acts)

    issue(list(scenario.calibration_ids), 0, 0)
    for k in range(len(scenario.stream_ids)):
        heapq.heappush(events, (k * scenario.arrival, 0, k, "entry", 0))
    while events:
        now, _, k, kind, ver = heapq.heappop(events)
        aid = scenario.stream_ids[k]
        if kind == "entry":
            if censored and observation.explore:
                # teardown-free: recertify on a batch of n_recal ended explored assets; batches are
                # disjoint (the pool is cleared after each attempt), so each issued certificate is valid
                if st["cert"] is None and st["revoked_at"] is not None and len(explored_ended) >= scenario.n_recal:
                    issue(explored_ended[:scenario.n_recal], now, k)
                    explored_ended.clear()
            elif st["cert"] is None and st["revoked_at"] is not None and len(ended_after_revocation) >= scenario.n_recal:
                issue(ended_after_revocation[-scenario.n_recal:], now, k)
            c = st["cert"]
            rows[k] = {"index": k, "asset_id": aid, "entry": now, "cert_id": c.cert_id if c else "default",
                       "directive": False, "ended": False}
            acts = (c.rule_obj if c else safe_default).actions(replay.frame(aid))
            if observation is not None and c is not None:
                alarmed = bool(getattr(st["monitor"], "alarmed", False))
                ob = observe(traj[aid].rul.astype(float), replay.frame(aid), acts, margin, observation, rng,
                             p_floor=observation.p_alarm if alarmed else None)
                schedule(k, ob.exec_actions)
                rows[k].update(violated=ob.violated, vplus=ob.vplus, loss=ob.loss, audited=ob.audited,
                               shield_abort=ob.shield_abort, alarmed=alarmed)
            else:
                explore = (censored and c is None and observation.explore and st["revoked_at"] is not None
                           and (observation.explore_frac >= 1 or rng.uniform() < observation.explore_frac))
                if explore:                            # evidence for teardown-free recertification (age ladder)
                    acts = explore_actions(replay.frame(aid), observation, horizon=st["ladder"])
                schedule(k, acts)
                rows[k].update(vplus=rows[k]["violated"], loss=float(rows[k]["violated"]), audited=False,
                               shield_abort=False, explored=bool(explore),
                               horizon=st["ladder"] if explore else None)
            if c is not None:
                st["covered"].append(k)
            heapq.heappush(events, (now + min(scenario.m, len(traj[aid])), 1, k, "signature", 0))
            if risk_at is not None:
                heapq.heappush(events, (now + risk_at, 1, k, "risk", 0))
        elif kind == "signature":
            if st["cert"] is not None and rows[k]["cert_id"] == st["cert"].cert_id:
                st["ready_sig"].add(k)
                release(now)
        elif kind == "risk":
            if st["cert"] is not None and rows[k]["cert_id"] == st["cert"].cert_id:
                st["ready_risk"][k] = risk_value(replay.frame(aid), acts_of[k], risk_at, risk_feature)
                release(now)
        else:  # outcome
            if ver != version[k]:
                continue                                       # superseded by a directive
            r = rows[k]
            r["ended"] = True
            if st["revoked_at"] is not None and r["entry"] >= st["revoked_at"]:
                ended_after_revocation.append(aid)
                if r.get("explored"):
                    explored_ended.append(aid)
                    if r["status"] == "failed":       # freeze the ladder below the observed failure age
                        st["ladder"] = max(default_age, min(st["ladder"], int(r["tau"]) - margin))
                        st["frozen"] = True
                    elif not st.get("frozen") and r.get("horizon") is not None and r["tau"] >= r["horizon"]:
                        h = int(r["horizon"])
                        st.setdefault("survived", {})[h] = st.setdefault("survived", {}).get(h, 0) + 1
                        if h >= st["ladder"] and st["survived"][h] >= observation.ladder_confirm:
                            st["ladder"] = h + step
            if st["cert"] is not None and r["cert_id"] == st["cert"].cert_id:
                st["ready_out"].add(k)
                release(now)

    cert_rows = []
    for c in certs:
        d = c.to_json()
        d["issued_entry"], d["revoked_entry"] = c.__dict__.get("issued_entry"), c.__dict__.get("revoked_entry")
        cert_rows.append(d)
    table = pd.DataFrame([rows[k] for k in sorted(rows)]).drop(columns=["ended"])
    return LifecycleResult(scenario.to_json(), table, cert_rows, log)


def age_grid_proposer(*a, **kw):
    """Kept for backward compatibility: see ``phmbench.propose.age_grid``."""
    from phmbench.propose.baselines import age_grid
    return age_grid(*a, **kw)
