"""FedAvg aggregation, ML doc §8. Pure list-based averaging (no torch
needed here -- state_dicts arrive as plain JSON nested lists) so it's
simple to unit test independent of the model architecture.
"""


def tree_mean(values: list, weights: list[float] | None = None):
    """Elementwise (weighted) mean across N same-shaped nested lists (a
    state_dict tensor exported as nested lists), recursing until scalars.
    """
    if weights is None:
        weights = [1.0] * len(values)
    if isinstance(values[0], list):
        return [tree_mean([v[i] for v in values], weights) for i in range(len(values[0]))]
    return sum(w * v for w, v in zip(weights, values)) / sum(weights)


def fedavg(state_dicts: list[dict], sample_counts: list[int] | None = None) -> dict:
    """Each agent trains locally and sends only weights (system doc §4.6)
    -- this is the aggregation server's merge step. Weighted by each
    client's training-sample count (standard FedAvg), so a client that has
    seen 200 samples counts more than one that has seen 40. Falls back to
    an unweighted mean when counts are missing.
    """
    if not state_dicts:
        raise ValueError("fedavg requires at least one client state_dict")
    if sample_counts is not None:
        if len(sample_counts) != len(state_dicts):
            raise ValueError("sample_counts must match state_dicts")
        if any(c < 0 for c in sample_counts) or sum(sample_counts) <= 0:
            raise ValueError("sample_counts must be non-negative with a positive total")
    weights = [float(c) for c in sample_counts] if sample_counts is not None else None
    keys = state_dicts[0].keys()
    for sd in state_dicts:
        if sd.keys() != keys:
            raise ValueError("all client state_dicts must share the same architecture/keys")
    return {key: tree_mean([sd[key] for sd in state_dicts], weights) for key in keys}


def parse_export(payload: dict) -> tuple[list[str], list[dict], list[int] | None]:
    """Client export -> (agent_ids, state_dicts, sample_counts). Accepts the
    current {agent: {"state_dict", "samples"}} shape and the older bare
    {agent: state_dict} shape (counts then None -> unweighted)."""
    agents = sorted(payload)
    if agents and all(isinstance(payload[a], dict) and "state_dict" in payload[a] for a in agents):
        return agents, [payload[a]["state_dict"] for a in agents], [int(payload[a].get("samples", 1)) for a in agents]
    return agents, [payload[a] for a in agents], None
