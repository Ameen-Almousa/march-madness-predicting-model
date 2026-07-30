"""March Madness two-phase bracket prediction and pool optimization.

Phase 1 (prediction): calibrated per-game win probabilities -> Monte Carlo
bracket simulation -> per-round advancement and title odds.

Phase 2 (pool optimization): ownership + pool rules -> field simulation ->
the bracket that maximizes P(finish first), not expected points.
"""

__all__ = [
    "config",
    "names",
    "cbbd_client",
    "data",
    "features",
    "model",
    "analysis",
    "bracket",
    "ownership",
    "pool",
    "render",
]
