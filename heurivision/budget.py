import time

from .provider import charge
from .store import elapsed, transition


class BudgetExceeded(ValueError):
    def __init__(self, message, reason):
        super().__init__(message)
        self.reason = reason


def accounts(state, island=None, loop_id=None):
    """Return durable ledgers for the resources used by one operation."""
    usage = state["usage"]
    scopes = usage.setdefault("scopes", {})
    keys = [("experiment", "run", usage)]
    if island is not None:
        slot = state["islands"][island]
        keys.extend([("island", str(island), slot), ("agent", str(island), slot)])
    if loop_id is not None:
        keys.append(("research_loop", loop_id, {}))
    result = []
    for name, key, initial in keys:
        record = scopes.setdefault(name, {}).setdefault(key, {})
        for field in (
            "tokens",
            "cost",
            "evaluations",
            "internal_experiments",
            "cpu_seconds",
            "cpu_reserved",
            "gpu_seconds",
            "gpu_reserved",
            "seconds",
        ):
            record.setdefault(field, initial.get(field, 0))
        result.append((name, record))
    return result


def adjust(state, island, loop_id, changes):
    ledgers = [record for _, record in accounts(state, island, loop_id)]
    if island is not None:
        ledgers.append(state["islands"][island])
    ledgers.append(state["usage"])
    for ledger in ledgers:
        for field, delta in changes.items():
            ledger[field] = max(0, ledger.get(field, 0) + delta)


def clock_start(state, island, loop_id):
    now = time.time()
    for name, record in accounts(state, island, loop_id):
        if name != "experiment":
            record.setdefault("active_since", now)


def clock_stop(state, island, loop_id):
    now = time.time()
    for name, record in accounts(state, island, loop_id):
        started = record.pop("active_since", None)
        if started is not None:
            record["seconds"] += max(0, now - started)
        if name in {"island", "agent"}:
            state["islands"][island]["seconds"] = record["seconds"]
        if name == "experiment":
            record["seconds"] = elapsed(state)


def remaining_time(state, cfg, island=None, loop_id=None):
    """Use active time across pauses, and enforce the tightest scope deadline."""
    remaining = [(cfg.budget.seconds - elapsed(state), "seconds")]
    now = time.time()
    for name, record in accounts(state, island, loop_id):
        limit = cfg.budget.scopes.get(name)
        if limit is None or limit.seconds is None:
            continue
        spent = elapsed(state) if name == "experiment" else record["seconds"]
        if name != "experiment" and record.get("active_since") is not None:
            spent += max(0, now - record["active_since"])
        remaining.append((limit.seconds - spent, f"{name}_seconds"))
    return min(remaining)


def check_scopes(state, cfg, island, loop_id, changes):
    for name, record in accounts(state, island, loop_id):
        limits = cfg.budget.scopes.get(name)
        if limits is None:
            continue
        for field, delta in changes.items():
            limit = getattr(limits, field, None)
            value = record.get(field, 0) + delta
            if field in {"cpu_seconds", "gpu_seconds"}:
                value += record.get(field.replace("_seconds", "_reserved"), 0)
            if limit is not None and value > limit:
                raise BudgetExceeded(
                    f"{name} {field} budget exhausted", f"{name}_{field}"
                )


def admit(s, db, cfg, slot, hold, cost, loop_id=None, *, request_only=False):
    usage = s["usage"]
    budget = cfg.budget
    used, cap = db.execute("select used,cap from ledger").fetchone()
    loop_id = loop_id or "pending"
    left, time_reason = remaining_time(s, cfg, slot["id"], loop_id)
    tests = {
        time_reason: left <= 0,
        "candidates": not request_only and usage["candidates"] >= budget.candidates,
        "evaluations": not request_only and usage["evaluations"] >= budget.evaluations,
        "tokens": usage["tokens"] + hold > budget.tokens,
        "agent_tokens": slot["tokens"] + hold > budget.agent_tokens,
        "global_tokens": used + hold > cap,
        "cost": usage["cost"] + cost > budget.cost,
    }
    changes = {"tokens": hold, "cost": cost, "evaluations": int(not request_only)}
    try:
        check_scopes(s, cfg, slot["id"], loop_id, changes)
    except BudgetExceeded as exc:
        tests[exc.reason] = True
    reason = next((k for k, v in tests.items() if v), None)
    if reason:
        if request_only:
            raise BudgetExceeded("Provider request budget exhausted", reason)
        if not s["pending"]:
            transition(s, "exhausted", reason)
        return False
    adjust(s, slot["id"], loop_id, changes)
    usage["candidates"] += not request_only
    db.execute("update ledger set used=used+?", (hold,))
    return True


def settle(s, db, slot, job, actual, p):
    delta = actual["tokens"] - job["tokens"]
    cost = charge(p, actual)
    db.execute("update ledger set used=used+?", (delta,))
    usage = s["usage"]
    adjust(s, slot["id"], job["id"], {"tokens": delta, "cost": cost - job["cost"]})
    previous = job.get("settled_usage", {})
    for field in ("input", "output", "cached", "reasoning"):
        usage[field] += actual[field] - previous.get(field, 0)
    job["settled_usage"] = dict(actual)
    job["tokens"] = actual["tokens"]
    job["cost"] = cost
    return cost


def overrun(state, cfg, island, loop_id):
    for field in ("tokens", "cost", "cpu_seconds", "gpu_seconds"):
        limit = getattr(cfg.budget, field)
        if limit is not None and state["usage"].get(field, 0) > limit:
            return field
    for name, record in accounts(state, island, loop_id):
        limits = cfg.budget.scopes.get(name)
        if limits:
            for field, limit in limits.model_dump(exclude_none=True).items():
                if field != "seconds" and record.get(field, 0) > limit:
                    return f"{name}_{field}"
