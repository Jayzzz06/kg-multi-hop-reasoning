"""Rule, Bayesian and Dempster-Shafer inference for equipment diagnosis."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose, isfinite, log

FAULTS = ("bearing", "motor", "cooling", "normal")
SENSORS = ("vibration", "temperature", "current")
STATES = ("low", "normal", "high")
PRIORS = {"bearing": 0.25, "motor": 0.20, "cooling": 0.20, "normal": 0.35}
LIKELIHOODS = {
    "bearing": {"vibration": (0.08, 0.22, 0.70), "temperature": (0.12, 0.58, 0.30), "current": (0.12, 0.48, 0.40)},
    "motor": {"vibration": (0.12, 0.38, 0.50), "temperature": (0.08, 0.22, 0.70), "current": (0.08, 0.22, 0.70)},
    "cooling": {"vibration": (0.18, 0.37, 0.45), "temperature": (0.05, 0.15, 0.80), "current": (0.22, 0.58, 0.20)},
    "normal": {"vibration": (0.12, 0.78, 0.10), "temperature": (0.10, 0.82, 0.08), "current": (0.10, 0.82, 0.08)},
}


@dataclass(frozen=True)
class Rule:
    antecedents: frozenset[str]
    consequent: str
    name: str


RULES = (
    Rule(frozenset({"vibration_high", "temperature_normal"}), "bearing_suspect", "bearing pattern"),
    Rule(frozenset({"temperature_high", "current_high"}), "motor_suspect", "motor pattern"),
    Rule(frozenset({"temperature_high", "current_normal"}), "cooling_suspect", "cooling pattern"),
    Rule(frozenset({"temperature_high", "vibration_high"}), "shutdown", "high-temperature safety interlock"),
)
PRIOR_ORDER = {fault: index for index, fault in enumerate(FAULTS)}


def validate_observation(observation: dict[str, str]) -> None:
    if not isinstance(observation, dict):
        raise TypeError("observation must be a dictionary")
    unknown_sensors = set(observation) - set(SENSORS)
    if unknown_sensors:
        raise ValueError(f"unknown sensor(s): {sorted(unknown_sensors)}")
    invalid_states = {sensor: state for sensor, state in observation.items() if state not in STATES}
    if invalid_states:
        raise ValueError(f"invalid sensor state(s): {invalid_states}")


_RULE_INDEX_CACHE: dict[int, tuple[tuple[Rule, ...], dict[str, tuple[int, ...]]]] = {}


def _index_rules(rules: tuple[Rule, ...]) -> dict[str, tuple[int, ...]]:
    cached = _RULE_INDEX_CACHE.get(id(rules))
    if cached is not None and cached[0] is rules:
        return cached[1]
    index: dict[str, list[int]] = {}
    for idx, rule in enumerate(rules):
        for antecedent in rule.antecedents:
            index.setdefault(antecedent, []).append(idx)
    result = {fact: tuple(indices) for fact, indices in index.items()}
    if len(_RULE_INDEX_CACHE) >= 32:
        _RULE_INDEX_CACHE.pop(next(iter(_RULE_INDEX_CACHE)))
    _RULE_INDEX_CACHE[id(rules)] = (rules, result)
    return result


def observation_facts(observation: dict[str, str]) -> set[str]:
    validate_observation(observation)
    return {f"{sensor}_{state}" for sensor, state in observation.items()}


def forward_chain(observation: dict[str, str], indexed: bool = True,
                  rules: tuple[Rule, ...] = RULES) -> tuple[set[str], list[str], int]:
    """Return the least fixed point, firing trace, and antecedent/rule checks."""
    facts = observation_facts(observation)
    trace: list[str] = []
    checks = 0
    initial_facts = set(facts)
    for rule in rules:
        if not rule.antecedents and rule.consequent not in facts:
            facts.add(rule.consequent)
            trace.append(rule.name)
    if not indexed:
        changed = True
        while changed:
            changed = False
            for rule in rules:
                checks += 1
                if rule.consequent not in facts and rule.antecedents <= facts:
                    facts.add(rule.consequent)
                    trace.append(rule.name)
                    changed = True
        return facts, trace, checks

    by_fact = _index_rules(rules)
    remaining = [len(rule.antecedents) for rule in rules]
    fired: set[int] = set()
    agenda = list(facts - initial_facts)
    agenda.extend(initial_facts)
    while agenda:
        fact = agenda.pop()
        for idx in by_fact.get(fact, ()):
            if idx in fired:
                continue
            checks += 1
            remaining[idx] -= 1
            if remaining[idx] == 0:
                fired.add(idx)
                rule = rules[idx]
                if rule.consequent not in facts:
                    facts.add(rule.consequent)
                    agenda.append(rule.consequent)
                    trace.append(rule.name)
    return facts, trace, checks


def rule_predict(observation: dict[str, str], rules: tuple[Rule, ...] = RULES) -> str:
    """Return one rule conclusion or 'unknown' when rules do not decide uniquely."""
    facts, _, _ = forward_chain(observation, rules=rules)
    conclusions = [fault for fault in FAULTS if f"{fault}_suspect" in facts]
    return conclusions[0] if len(conclusions) == 1 else "unknown"


def bayes_posterior(observation: dict[str, str]) -> dict[str, float]:
    validate_observation(observation)
    scores = {fault: PRIORS[fault] for fault in FAULTS}
    for sensor, state in observation.items():
        state_idx = STATES.index(state)
        for fault in FAULTS:
            scores[fault] *= LIKELIHOODS[fault][sensor][state_idx]
    total = sum(scores.values())
    if total <= 0.0:
        raise ArithmeticError("all Bayesian class likelihoods are zero")
    return {fault: score / total for fault, score in scores.items()}


def bayes_predict(observation: dict[str, str]) -> str:
    posterior = bayes_posterior(observation)
    return max(FAULTS, key=posterior.__getitem__)


def _sensor_bba(sensor: str, state: str, reliability: float) -> dict[frozenset[str], float]:
    candidates = sorted(FAULTS, key=lambda c: LIKELIHOODS[c][sensor][STATES.index(state)], reverse=True)
    return {frozenset({candidates[0]}): reliability, frozenset(FAULTS): 1.0 - reliability}


def combine_bba(left: dict[frozenset[str], float], right: dict[frozenset[str], float],
                rule: str = "dempster") -> tuple[dict[frozenset[str], float], float]:
    """Combine two BPAs with Dempster normalization or Yager conflict transfer."""
    if rule not in {"dempster", "yager"}:
        raise ValueError("rule must be 'dempster' or 'yager'")
    for bba in (left, right):
        if not bba or any(not subset or mass < 0.0 for subset, mass in bba.items()):
            raise ValueError("a BPA needs non-empty focal sets and non-negative masses")
        if not isclose(sum(bba.values()), 1.0, abs_tol=1e-9):
            raise ValueError("BPA masses must sum to 1")
    raw: dict[frozenset[str], float] = {}
    conflict = 0.0
    for a, ma in left.items():
        for b, mb in right.items():
            intersection = a & b
            mass = ma * mb
            if intersection:
                raw[intersection] = raw.get(intersection, 0.0) + mass
            else:
                conflict += mass
    frame = frozenset(FAULTS)
    if rule == "yager":
        raw[frame] = raw.get(frame, 0.0) + conflict
        return raw, conflict
    if conflict >= 1.0 - 1e-12:
        return {frame: 1.0}, conflict
    combined = {subset: mass / (1.0 - conflict) for subset, mass in raw.items()}
    total = sum(combined.values())
    if not isclose(total, 1.0, abs_tol=1e-9):
        raise ArithmeticError("combined BPA is not normalized")
    return combined, conflict


def ds_masses(observation: dict[str, str], reliability: float = 0.68,
              combination: str = "dempster") -> tuple[dict[frozenset[str], float], float]:
    validate_observation(observation)
    if not 0.0 <= reliability <= 1.0:
        raise ValueError("reliability must be in [0, 1]")
    masses: dict[frozenset[str], float] = {frozenset(FAULTS): 1.0}
    pair_conflicts = []
    for sensor, state in observation.items():
        masses, conflict = combine_bba(masses, _sensor_bba(sensor, state, reliability), combination)
        pair_conflicts.append(conflict)
    return masses, max(pair_conflicts, default=0.0)


def ds_predict(observation: dict[str, str], reliability: float = 0.68,
               combination: str = "dempster") -> str:
    masses, _ = ds_masses(observation, reliability, combination)
    singleton = {fault: masses.get(frozenset({fault}), 0.0) for fault in FAULTS}
    if not any(singleton.values()):
        return "unknown"
    return max(FAULTS, key=singleton.__getitem__)


def hybrid_predict(observation: dict[str, str], rule_weight: float = 1.25) -> tuple[str, str, str]:
    """Blend rule support with Bayesian log evidence; keep safety action separate."""
    if not isfinite(rule_weight):
        raise ValueError("rule_weight must be finite")
    facts, trace, _ = forward_chain(observation)
    posterior = bayes_posterior(observation)
    candidates = [fault for fault in FAULTS if f"{fault}_suspect" in facts]
    scores = {fault: log(posterior[fault]) + (rule_weight if fault in candidates else 0.0)
              for fault in FAULTS}
    diagnosis = max(FAULTS, key=scores.__getitem__)
    action = "shutdown" if "shutdown" in facts else "continue"
    return diagnosis, action, "; ".join(trace)


def diagnostic_report(observation: dict[str, str]) -> dict[str, object]:
    facts, trace, checks = forward_chain(observation)
    posterior = bayes_posterior(observation)
    masses, conflict = ds_masses(observation)
    diagnosis, action, _ = hybrid_predict(observation)
    return {"observation": observation, "derived_facts": sorted(facts), "rule_trace": trace,
            "rule_checks": checks, "rule_diagnosis": rule_predict(observation),
            "bayes_posterior": posterior,
            "ds_singleton_masses": {c: masses.get(frozenset({c}), 0.0) for c in FAULTS},
            "ds_max_pair_conflict": conflict, "hybrid_diagnosis": diagnosis,
            "safety_action": action}


if __name__ == "__main__":
    import json
    sample = {"vibration": "high", "temperature": "normal", "current": "normal"}
    print(json.dumps(diagnostic_report(sample), ensure_ascii=False, indent=2))
