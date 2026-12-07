"""Animal welfare and participant safety review observation classifier."""

from __future__ import annotations

from typing import Optional, Tuple


HIGH_RISK_ANATOMY_REASONS = {
    "bull_horn": "FOUL FOUND: Tamer holding bull horn (disqualification rule)",
    "bull_tail": "FOUL FOUND: Tamer holding or pulling bull tail (disqualification rule)",
    "bull_hind_legs": "FOUL FOUND: Tamer holding bull hind legs (disqualification rule)",
}


def evaluate_safety_observation(
    anatomical_region: Optional[str],
    concurrent_count: int = 1,
    event_type: str = "",
) -> Tuple[bool, Optional[str]]:
    """
    Flag potentially unsafe horn, tail, hind-leg, or high-concurrency crowd observations
    for human review. Never outputs animal-restraint recommendations.
    """
    if anatomical_region in HIGH_RISK_ANATOMY_REASONS:
        return True, HIGH_RISK_ANATOMY_REASONS[anatomical_region]
    if concurrent_count >= 4 and event_type in (
        "possible_anatomical_contact",
        "sustained_apparent_contact",
        "general_bull_contact",
    ):
        return (
            True,
            f"High-concurrency crowding observation ({concurrent_count} simultaneous interactions on bull)",
        )
    return False, None
