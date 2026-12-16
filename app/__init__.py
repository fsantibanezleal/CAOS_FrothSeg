"""DORMANT FastAPI backend (ADR-0057). Present but inactive: most products are static deterministic-replay and
never run this. Activate only on an ADR-0002 trigger. A thin read-only layer over data/derived · never a
re-implementation of the engine."""

# Keep the dormant API package on the same single release source as the active pipeline.
from fslab import __version__

__all__ = ["__version__"]
