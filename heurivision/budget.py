from .provider import charge
from .store import elapsed, transition


def admit(s, db, cfg, slot, hold, cost):
    usage = s["usage"]
    budget = cfg.budget
    used, cap = db.execute("select used,cap from ledger").fetchone()
    tests = {
        "seconds": elapsed(s) >= budget.seconds,
        "candidates": usage["candidates"] >= budget.candidates,
        "evaluations": usage["evaluations"] >= budget.evaluations,
        "tokens": usage["tokens"] + hold > budget.tokens,
        "agent_tokens": slot["tokens"] + hold > budget.agent_tokens,
        "global_tokens": used + hold > cap,
        "cost": usage["cost"] + cost > budget.cost,
    }
    reason = next((k for k, v in tests.items() if v), None)
    if reason:
        if not s["pending"]:
            transition(s, "exhausted", reason)
        return False
    usage["tokens"] += hold
    usage["cost"] += cost
    usage["candidates"] += 1
    usage["evaluations"] += 1
    slot["tokens"] += hold
    db.execute("update ledger set used=used+?", (hold,))
    return True


def settle(s, db, slot, job, actual, p):
    delta = actual["tokens"] - job["tokens"]
    cost = charge(p, actual)
    slot["tokens"] += delta
    db.execute("update ledger set used=used+?", (delta,))
    usage = s["usage"]
    usage["tokens"] += delta
    usage["cost"] = max(0, usage["cost"] + cost - job["cost"])
    for field in ("input", "output", "cached", "reasoning"):
        usage[field] += actual[field]
    return cost
