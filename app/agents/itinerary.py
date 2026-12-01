import json
from functools import partial
from typing import TYPE_CHECKING

from ..llm import LLM
from ..models import ItineraryPlan, TripState
from ..planning import cluster_by_day, day_capacities
from ..prompts import ITINERARY_PROMPT

if TYPE_CHECKING:
    from .route_finder import RouteFinderAgent


def _check_plan(plan: ItineraryPlan, known_ids: set[str], day_count: int) -> None:
    if [day.day for day in plan.days] != list(range(1, day_count + 1)):
        raise ValueError(f"days must be numbered 1..{day_count}, in order, one entry per input day.")
    ids = [stop.place_id for day in plan.days for stop in day.stops]
    if unknown := set(ids) - known_ids:
        raise ValueError(f"unknown place_ids: {sorted(unknown)}. Use only ids from the input.")
    if len(ids) != len(set(ids)):
        raise ValueError("a place appears more than once.")


class ItineraryAgent:
    name = "itinerary"

    def __init__(self, llm: LLM, route_finder: "RouteFinderAgent | None" = None) -> None:
        self._llm = llm
        self._route_finder = route_finder

    async def run(self, state: TripState) -> None:
        requested_days = state.require_days()
        clusters = cluster_by_day(state.places, day_capacities(requested_days))
        if len(clusters) < requested_days:
            state.warn(f"Only enough well-rated places were found for {len(clusters)} of {requested_days} days.")

        leg_hints_per_day: list[list[dict[str, object]]] = [[] for _ in clusters]
        if self._route_finder is not None and clusters:
            clusters, leg_hints_per_day, _ = await self._route_finder.optimize_clusters(clusters)

        day_entries = []
        for number, (cluster, leg_hints) in enumerate(zip(clusters, leg_hints_per_day, strict=True), start=1):
            entry: dict[str, object] = {
                "day": number,
                "places": [place.model_dump(exclude={"address"}) for place in cluster],
            }
            if leg_hints:
                entry["recommended_leg_travel"] = leg_hints
            day_entries.append(entry)

        payload: dict[str, object] = {
            "days": day_entries,
            "weather": [w.model_dump(mode="json") for w in state.weather],
            **state.request.model_dump(mode="json", include={"interests", "constraints"}),
            "review_issues": state.review_issues,
        }
        if state.review_issues and state.itinerary is not None:
            payload["current_itinerary"] = state.itinerary.model_dump(mode="json")
            payload["fix_instructions"] = state.fix_instructions
        known_ids = {place.id for cluster in clusters for place in cluster}
        state.itinerary = await self._llm.structured(
            ITINERARY_PROMPT,
            json.dumps(payload),
            ItineraryPlan,
            check=partial(_check_plan, known_ids=known_ids, day_count=len(clusters)),
        )


PlannerAgent = ItineraryAgent

