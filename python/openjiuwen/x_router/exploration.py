"""Adjacent-tier exploration shared by hosts of the B4 bandit."""

from .types import ComplexityLevel


def explore_tier(tier, selected_model, targets, params, epsilon, direction, max_tier, rng):
    """Return (tier, target), or (None, None); preserves the gateway's B4 policy."""
    if params is None or epsilon <= 0.0:
        return None, None
    if tier is None or rng.random() >= epsilon:
        return None, None
    level = ComplexityLevel.parse(tier)
    steps = {"both": (-1, 1), "down": (-1,), "up": (1,)}[direction]
    ceiling = ComplexityLevel.parse(max_tier) if max_tier else None
    candidates = []
    for value in (int(level) + step for step in steps):
        try:
            neighbour = ComplexityLevel(value)
        except ValueError:
            continue
        if ceiling is not None and neighbour > ceiling:
            continue
        capability = params.local_capability
        if capability is not None and neighbour <= capability:
            model = params.local_model
        else:
            model = params.model_for(neighbour)
        if model in targets and model != selected_model:
            candidates.append((neighbour.name, model))
    if not candidates:
        return None, None
    return rng.choice(candidates)
