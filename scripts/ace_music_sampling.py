"""Deterministic ACE variates shared by package defaults and individual requests."""

import numpy as np

CODE_COUNT = 32768
MAX_PLAN_SECONDS = 600
FPS = 25


def _draws(seed, count):
    """Xorshift64 draws in the same order as the original fixed-plan renderer."""
    x = seed or 0x9E3779B97F4A7C15
    for _ in range(count):
        x ^= (x << 13) & ((1 << 64) - 1)
        x ^= x >> 7
        x ^= (x << 17) & ((1 << 64) - 1)
        yield (x >> 40) / (1 << 24)


def draws_for(seed, count):
    return np.fromiter(_draws(seed, count), dtype="<f4", count=count)


def noise_for(seed, frames, width):
    return np.random.default_rng(seed).standard_normal((frames, width)).astype("<f4")


def verification_draws(seed, count):
    """Separate position-indexed uniforms for acceptance and residual sampling."""
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    return rng.random((count, 2), dtype=np.float32).T.copy()
