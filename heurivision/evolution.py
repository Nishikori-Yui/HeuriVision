import random


def key(candidate, objectives):
    return tuple(
        candidate["metrics"][name] * (1 if direction == "min" else -1)
        for name, direction in objectives.items()
    )


def front(candidates, objectives):
    scores = {c["id"]: key(c, objectives) for c in candidates}

    def dominated(score):
        return any(
            other != score and all(a <= b for a, b in zip(other, score))
            for other in scores.values()
        )

    return [c["id"] for c in candidates if not dominated(scores[c["id"]])]


def select(state, cfg, island, seed):
    pool = state["islands"][island]["population"]
    if not pool:
        return []
    chosen = pool[:1]
    if cfg.crossover and len(pool) > 1:
        chosen.append(random.Random(seed).choice(pool[1:]))
    return [state["candidates"][i] for i in chosen]


def insert(state, cfg, island, candidate_id):
    slot = state["islands"][island]
    ids = dict.fromkeys(slot["population"] + [candidate_id])
    slot["population"] = sorted(
        ids, key=lambda i: key(state["candidates"][i], cfg.objectives)
    )[: cfg.population]


def advance(state, cfg):
    slots = state["islands"]
    generation = min(s["generation"] for s in slots)
    if generation <= state["generation"]:
        return
    state["generation"] = generation
    if (
        cfg.migration_interval
        and generation % cfg.migration_interval == 0
        and len(slots) > 1
    ):
        elites = [s["population"][:1] for s in slots]
        memories = [s.get("memory", []) for s in slots]
        for i, elite in enumerate(elites):
            if elite:
                insert(state, cfg, (i + 1) % len(slots), elite[0])
            if cfg.research.memory_sharing == "migration":
                destination = (i + 1) % len(slots)
                from .agent import merge_memory

                slots[destination]["memory"] = merge_memory(
                    [memories[destination], memories[i]], cfg.research.memory_capacity
                )
        state["logs"].append(f"Generation {generation}: ring migration")


def reached(state, cfg):
    return bool(cfg.targets) and any(
        all(
            (
                c["metrics"][k] >= v
                if cfg.objectives[k] == "max"
                else c["metrics"][k] <= v
            )
            for k, v in cfg.targets.items()
        )
        for c in state["candidates"].values()
    )
