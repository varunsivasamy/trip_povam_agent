import asyncio

from ..models import CritiqueResult, Place, TripState
from ..planning import review_itinerary
from ..ports import RouteProvider


class CriticAgent:
    """Finds problems and suggests fix instructions in a structured format."""

    name = "critic"

    def __init__(self, router: RouteProvider | None = None) -> None:
        self._router = router

    async def _compute_travel_lookup(
        self, state: TripState, places: dict[str, Place]
    ) -> dict[tuple[str, str], int]:
        if self._router is None or not state.itinerary:
            return {}
        pairs: list[tuple[Place, Place]] = []
        seen: set[tuple[str, str]] = set()
        for day in state.itinerary.days:
            prev: Place | None = None
            for stop in day.stops:
                curr = places.get(stop.place_id)
                if curr is None:
                    continue
                if prev is not None and (prev.id, curr.id) not in seen:
                    seen.add((prev.id, curr.id))
                    pairs.append((prev, curr))
                prev = curr
        if not pairs:
            return {}
        durations = await asyncio.gather(
            *(self._router.travel_minutes(a, b) for a, b in pairs),
            return_exceptions=True,
        )
        lookup: dict[tuple[str, str], int] = {}
        for (a, b), dur in zip(pairs, durations, strict=True):
            if isinstance(dur, int):
                lookup[(a.id, b.id)] = dur
        return lookup

    async def run(self, state: TripState) -> CritiqueResult:
        if not state.itinerary:
            critique = CritiqueResult(
                issues=["No itinerary plan found"],
                fix_instructions=["Create an itinerary first"],
            )
            state.review_issues = critique.issues
            state.fix_instructions = critique.fix_instructions
            return critique

        places = {place.id: place for place in state.places}
        travel_lookup = await self._compute_travel_lookup(state, places)
        issues, fix_instructions = review_itinerary(
            state.itinerary,
            places,
            budget_total=state.request.budget_total,
            travel_minutes_lookup=travel_lookup,
        )
        critique = CritiqueResult(issues=issues, fix_instructions=fix_instructions)
        state.review_issues = critique.issues
        state.fix_instructions = critique.fix_instructions
        return critique
