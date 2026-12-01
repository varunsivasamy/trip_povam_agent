"""Consolidated Planning & Validation Agent combining Route-Aware Itinerary Planning, Critic Validation, Live Maps, and Repair Loop."""

import logging

from ..errors import RetryableError
from ..llm import LLM
from ..models import TripState
from ..ports import Geocoder, MapsRouteProvider, RouteProvider
from .critic import CriticAgent
from .itinerary import ItineraryAgent
from .route_finder import RouteFinderAgent

log = logging.getLogger(__name__)


class PlanningValidationAgent:
    """Agent 2: Uses live OSRM maps & RouteFinder to help the Planner build the fastest valid plan,
    validates & repairs against the Critic inside one agent, and outputs live route summaries/map URLs.
    """

    name = "planning_validation"

    def __init__(
        self,
        llm: LLM,
        router: MapsRouteProvider | RouteProvider | None = None,
        geocoder: Geocoder | None = None,
        max_repair_rounds: int = 2,
    ) -> None:
        maps_router = (
            router
            if router is not None and hasattr(router, "find_routes") and hasattr(router, "duration_matrix")
            else None
        )
        self.route_finder: RouteFinderAgent | None = (
            RouteFinderAgent(router=maps_router, geocoder=geocoder) if maps_router is not None else None
        )
        self.itinerary = ItineraryAgent(llm, route_finder=self.route_finder)
        self.critic = CriticAgent(router=router)
        self._max_repair_rounds = max_repair_rounds

    async def run(self, state: TripState) -> None:
        # Step 1: Route-aware initial planning (RouteFinder pre-orders stops & supplies real OSRM road gaps to Planner)
        if not state.itinerary or not state.itinerary.days:
            await self.itinerary.run(state)

        # Step 2: Internal Critic validation & self-repair loop inside this single agent
        round_count = 0
        while round_count <= self._max_repair_rounds:
            await self.critic.run(state)
            if not state.review_issues:
                log.info("Itinerary validated successfully with 0 issues.")
                break

            round_count += 1
            state.review_rounds = round_count

            if round_count <= self._max_repair_rounds:
                log.info(
                    "Critic found %d issues. Running repair round %d/%d.",
                    len(state.review_issues),
                    round_count,
                    self._max_repair_rounds,
                )
                await self.itinerary.run(state)
            else:
                state.warn("Some timing issues remain in the plan: " + " ".join(state.review_issues))
                break

        # Step 3: Populate live maps, fastest origin->dest route, alternatives & OSM links
        if self.route_finder is not None and state.itinerary:
            try:
                await self.route_finder.run(state)
            except RetryableError:
                state.warn("Live route comparison was temporarily unavailable; itinerary timings remain valid.")
