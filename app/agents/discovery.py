"""Consolidated Discovery Agent combining Intake, Geocoding, Hazard/Safety assessment, Weather forecasting, and Places search."""

import asyncio
from collections.abc import Sequence
from datetime import date
import logging

from ..errors import RetryableError
from ..llm import LLM
from ..models import TripState
from ..ports import ForecastProvider, Geocoder, HazardSource, PlacesProvider
from .base import Clock
from .intake import IntakeAgent
from .locate import LocateAgent
from .places import PlacesAgent
from .safety import SafetyAgent
from .weather import WeatherAgent

log = logging.getLogger(__name__)


class DiscoveryAgent:
    """Agent 1: Ingests user input, geocodes destination, assesses real-time hazards & weather, and discovers places."""

    name = "discovery"

    def __init__(
        self,
        llm: LLM,
        geocoder: Geocoder,
        hazard_sources: Sequence[HazardSource],
        weather_provider: ForecastProvider,
        places_provider: PlacesProvider,
        clock: Clock = date.today,
    ) -> None:
        self.intake = IntakeAgent(llm, clock)
        self.locate = LocateAgent(geocoder)
        self.safety = SafetyAgent(hazard_sources, llm)
        self.weather = WeatherAgent(weather_provider, clock)
        self.places = PlacesAgent(places_provider)

    async def run(self, state: TripState) -> None:
        # Step 1: Intake & parsing
        if state.request.destination is None:
            await self.intake.run(state)
            # Human safety guardrail: booking_confirmed can NEVER be set True by initial intake LLM
            state.request.booking_confirmed = False

        # Step 2: Geocoding
        if state.geo is None:
            await self.locate.run(state)

        # Step 3: Safety & Weather in parallel
        tasks = []
        if state.safety is None:
            tasks.append(self.safety.run(state))
        if not state.weather and state.request.start_date is not None:
            tasks.append(self._run_weather_safe(state))

        if tasks:
            await asyncio.gather(*tasks)

        # Step 4: Safety gate check
        if state.blocked_by_safety:
            log.warning("Discovery paused by safety gate: %s", state.safety.level if state.safety else "blocked")
            return

        # Step 5: Places search
        if not state.places:
            await self.places.run(state)
            if not state.places:
                state.warn("No places found for this destination and interests.")

    async def _run_weather_safe(self, state: TripState) -> None:
        try:
            await self.weather.run(state)
        except RetryableError:
            state.warn("Weather forecast was unavailable; proceeding with standard plan.")
