"""Track-level movement checks that do not depend on action-model labels."""

from __future__ import annotations

from math import hypot

LOITER_RADIUS_DIAGONAL_FRACTION = 0.025
TRACK_GAP_RESET_SECONDS = 5.0


def update_stationary_presence(
    state: dict,
    point: tuple[float, float],
    now_s: float,
    frame_diagonal: float,
    threshold_s: float,
) -> dict:
    """Track how long a person stays within a small image area."""
    anchor = state.get("stationary_anchor")
    since = state.get("stationary_since_s")
    last_seen = state.get("stationary_last_seen_s")

    radius = max(8.0, frame_diagonal * LOITER_RADIUS_DIAGONAL_FRACTION)
    reset = (
        anchor is None
        or since is None
        or last_seen is None
        or now_s < since
        or now_s - last_seen > TRACK_GAP_RESET_SECONDS
        or hypot(point[0] - anchor[0], point[1] - anchor[1]) > radius
    )
    if reset:
        state["stationary_anchor"] = point
        state["stationary_since_s"] = now_s
        state["loiter_event_emitted"] = False

    state["stationary_last_seen_s"] = now_s
    dwell_s = max(0.0, now_s - state["stationary_since_s"])
    possible_loitering = dwell_s >= threshold_s
    newly_loitering = possible_loitering and not state["loiter_event_emitted"]
    if newly_loitering:
        state["loiter_event_emitted"] = True

    return {
        "dwell_s": dwell_s,
        "possible_loitering": possible_loitering,
        "newly_loitering": newly_loitering,
    }
