"""Canonical naming of experiment artifacts (single source of truth for slugs and Δt labels)."""

from __future__ import annotations

SECONDS_PER_HOUR = 3600


def delta_t_label(delta_t_seconds: int) -> str:
    """Return the short Δt label used in file names: ``0``, ``1h``, ``24h`` or ``<n>s``."""
    if delta_t_seconds == 0:
        return "0"
    if delta_t_seconds % SECONDS_PER_HOUR == 0:
        return f"{delta_t_seconds // SECONDS_PER_HOUR}h"
    return f"{delta_t_seconds}s"


def gnn_run_slug(
    model_type: str,
    delta_t_seconds: int,
    include_payment_format: bool = True,
    run_tag: str = "",
) -> str:
    """Return the artifact slug, e.g. ``m3_no_format_dt1h_eq12``.

    The slug is stable across phases so that result JSON names match ``reports/phase*/``.
    """
    fmt = "" if include_payment_format else "_no_format"
    tag = f"_{run_tag}" if run_tag else ""
    return f"{model_type.lower()}{fmt}_dt{delta_t_label(delta_t_seconds)}{tag}"
