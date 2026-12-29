"""Deterministic, trusted worker fixture."""


def fixture(seed: int):
    return f"# fixture {seed}\ndef predict(x):\n    return x + {seed % 3}\n"
