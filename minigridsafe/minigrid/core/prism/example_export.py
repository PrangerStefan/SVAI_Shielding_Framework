from __future__ import annotations

from minigrid.core.prism import export_prism


def export_current_env(env) -> str:
    """Return the PRISM text for a live Minigrid environment instance."""
    return export_prism(env)
