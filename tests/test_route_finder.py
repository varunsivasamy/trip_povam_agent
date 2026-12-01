"""Tests for the Maps Integration & Route Finder Agent."""

from datetime import date

import pytest

from app.adapters import SandboxBookingProvider
from app.agents import (
    ApprovalBookingAgent,
    BookingAgent,
    CriticAgent,
    DiscoveryAgent,
    IntakeAgent,
    ItineraryAgent,
    LocateAgent,
    PlacesAgent,
    PlanningValidationAgent,
    PresenterAgent,
    RouteFinderAgent,
    SafetyAgent,
    WeatherAgent,
)
from app.agents.route_finder import build_osm_directions_url, find_fastest_order
from app.errors import RetryableError
from app.llm import LLM
from app.models import DayPlan, GeoPoint, ItineraryPlan, Place, Stage, Stop, TripRequest, TripState
from app.orchestrator import AgentSet, Orchestrator
from app.prompts import INTAKE_PROMPT, ITINERARY_PROMPT, PRESENTER_PROMPT
from tests.fakes import FakeForecast, FakeGeocoder, FakeHazard, FakePlaces, ScriptedBackend, intake_json, plan_json


class FakeMapsRouter:
    """Deterministic fake MapsRouteProvider returning multiple route options and a duration matrix."""

    def __init__(self, matrix: list[list[float]] | None = None, fail: bool = False) -> None:
        self._matrix = matrix
        self._fail = fail
        self.route_calls: list[tuple[tuple[float, float], ...]] = []

    async def travel_minutes(self, origin: Place, destination: Place) -> int | None:
        return 20

    async def find_routes(self, waypoints, *, profile="driving", alternatives=True, steps=True):
        if self._fail:
            raise RetryableError("osrm down")
        self.route_calls.append(tuple(waypoints))
        return {
            "code": "Ok",
            "routes": [
                # Intentionally put slower route first to test fastest-route sorting
                {
                    "distance": 45200.0,
                    "duration": 3600.0,  # 60 min
                    "legs": [{"summary": "Scenic Hill Road", "steps": []}],
                },
                {
                    "distance": 38400.0,
                    "duration": 2400.0,  # 40 min -> fastest!
                    "legs": [
                        {
                            "summary": "NH85 Express",
                            "steps": [
                                {"maneuver": {"type": "depart", "modifier": "east"}, "name": "NH85", "distance": 12400},
                                {"maneuver": {"type": "turn", "modifier": "left"}, "name": "Tea Estate Rd", "distance": 3100},
                                {"maneuver": {"type": "arrive"}, "name": "", "distance": 0},
                            ],
                        }
                    ],
                },
            ],
        }

    async def duration_matrix(self, waypoints, *, profile="driving"):
        if self._fail:
            raise RetryableError("matrix down")
        return self._matrix


def test_build_osm_directions_url():
    url = build_osm_directions_url([(11.0168, 76.9558), (10.0889, 77.0595)], profile="driving")
    assert url.startswith("https://www.openstreetmap.org/directions?engine=fossgis_osrm_car&route=")
    assert "11.01680" in url and "77.05950" in url

    single = build_osm_directions_url([(10.0889, 77.0595)])
    assert "mlat=10.08890" in single and "mlon=77.05950" in single


def test_find_fastest_order_detects_faster_permutation():
    # Current order 0 -> 1 -> 2 costs 1800 + 300 = 2100s (35 min)
    # Better order 0 -> 2 -> 1 costs 300 + 300 = 600s (10 min), saving 25 min
    matrix = [
        [0.0, 1800.0, 300.0],
        [1800.0, 0.0, 300.0],
        [300.0, 300.0, 0.0],
    ]
    order, saved = find_fastest_order(matrix)
    assert order in ([0, 2, 1], [1, 2, 0])
    assert saved == 25


@pytest.mark.asyncio
async def test_route_finder_selects_fastest_route_and_optimizes_stops():
    # Order 0 -> 1 -> 2 = 30 + 30 = 60 min; order 0 -> 2 -> 1 = 5 + 5 = 10 min (saves 50 min)
    matrix = [
        [0.0, 1800.0, 300.0],
        [1800.0, 0.0, 300.0],
        [300.0, 300.0, 0.0],
    ]
    router = FakeMapsRouter(matrix=matrix)
    geocoder = FakeGeocoder(geo=GeoPoint(name="Coimbatore", country="India", latitude=11.0168, longitude=76.9558))
    agent = RouteFinderAgent(router=router, geocoder=geocoder)

    p0 = Place(id="p0", name="Stop A", rating=4.5, review_count=100, latitude=10.08, longitude=77.05)
    p1 = Place(id="p1", name="Stop B", rating=4.5, review_count=100, latitude=10.20, longitude=77.20)
    p2 = Place(id="p2", name="Stop C", rating=4.5, review_count=100, latitude=10.09, longitude=77.06)

    state = TripState(
        request=TripRequest(origin="Coimbatore", destination="Munnar", start_date=date(2026, 12, 5), duration_days=1),
        geo=GeoPoint(name="Munnar", country="India", latitude=10.0889, longitude=77.0595),
        places=[p0, p1, p2],
        itinerary=ItineraryPlan(
            days=[
                DayPlan(
                    day=1,
                    theme="Munnar Sightseeing",
                    stops=[
                        Stop(place_id="p0", start_time="09:00", duration_minutes=60),
                        Stop(place_id="p1", start_time="11:00", duration_minutes=60),
                        Stop(place_id="p2", start_time="13:00", duration_minutes=60),
                    ],
                )
            ]
        ),
    )

    await agent.run(state)

    assert state.route_plan is not None
    # Fastest route chosen out of the two candidates (40 min vs 60 min)
    assert state.route_plan.origin_to_destination is not None
    assert state.route_plan.origin_to_destination.duration_minutes == 40
    assert state.route_plan.origin_to_destination.road_summary == "NH85 Express"
    assert len(state.route_plan.origin_alternatives) == 2
    assert state.route_plan.origin_live_map_url is not None

    # Day 1 stop order optimized
    day_route = state.route_plan.daily_routes[0]
    assert day_route.optimized_order_applied is True
    assert day_route.time_saved_minutes == 25
    assert state.itinerary.days[0].stops[1].place_id == "p2"
    assert day_route.live_map_url.startswith("https://www.openstreetmap.org/directions")
    assert len(day_route.turn_directions) >= 2


@pytest.mark.asyncio
async def test_orchestrator_runs_route_finder_in_consolidated_loop():
    backend = ScriptedBackend(
        {
            INTAKE_PROMPT: [intake_json(booking_requested=True, booking_confirmed=False)],
            ITINERARY_PROMPT: [plan_json()],
            PRESENTER_PROMPT: ["Complete plan with live routes!"],
        }
    )
    llm = LLM(backend)
    geocoder = FakeGeocoder()
    places = FakePlaces()
    forecast = FakeForecast()
    booking_prov = SandboxBookingProvider()
    router = FakeMapsRouter(matrix=[[0.0, 600.0, 600.0], [600.0, 0.0, 600.0], [600.0, 600.0, 0.0]])
    today = lambda: date(2026, 9, 30)

    planning_validation = PlanningValidationAgent(llm, router=router, geocoder=geocoder)

    orch = Orchestrator(
        AgentSet(
            intake=IntakeAgent(llm, today),
            locate=LocateAgent(geocoder),
            safety=SafetyAgent([FakeHazard()], llm),
            weather=WeatherAgent(forecast, today),
            places=PlacesAgent(places),
            itinerary=ItineraryAgent(llm, route_finder=planning_validation.route_finder),
            critic=CriticAgent(router=router),
            booking=BookingAgent(booking_prov),
            presenter=PresenterAgent(llm),
            discovery=DiscoveryAgent(llm, geocoder, [FakeHazard()], forecast, places, clock=today),
            planning_validation=planning_validation,
            route_finder=planning_validation.route_finder,
            approval_booking=ApprovalBookingAgent(llm, booking_prov),
        )
    )

    state = TripState()
    state.add_user_message("2 days in Munnar from Coimbatore on Oct 5, book it")
    state.stage = Stage.DISCOVERY

    await orch.run(state)

    assert state.stage == Stage.NEEDS_INPUT
    assert state.route_plan is not None
    assert [t.stage for t in state.execution_trace] == [
        Stage.DISCOVERY,
        Stage.PLANNING_VALIDATION,
        Stage.APPROVAL_BOOKING,
    ]
    assert "route_plan" in state.presentation_view()

    state.add_user_message("yes, confirm")
    await orch.run(state)
    assert state.stage == Stage.DONE
    assert len(state.reservations) == 3


@pytest.mark.asyncio
async def test_route_finder_feeds_optimized_order_and_gaps_to_planner():
    """Verify RouteFinder pre-orders clusters & provides real OSRM travel hints to Planner before Critic runs."""
    import json

    captured_payloads = []

    class CapturingBackend(ScriptedBackend):
        async def chat(self, system, user, schema=None):
            if system == ITINERARY_PROMPT:
                captured_payloads.append(json.loads(user))
            return await super().chat(system, user, schema)

    # Order 0 -> 1 -> 2 = 60 min; order 0 -> 2 -> 1 = 10 min (saves 50 min)
    matrix = [
        [0.0, 1800.0, 300.0],
        [1800.0, 0.0, 300.0],
        [300.0, 300.0, 0.0],
    ]
    router = FakeMapsRouter(matrix=matrix)
    backend = CapturingBackend({ITINERARY_PROMPT: [plan_json()]})
    llm = LLM(backend)
    pv = PlanningValidationAgent(llm, router=router, geocoder=FakeGeocoder())

    from tests.fakes import PLACES
    state = TripState(
        request=TripRequest(origin="Coimbatore", destination="Munnar", start_date=date(2026, 10, 5), duration_days=2),
        geo=GeoPoint(name="Munnar", country="India", latitude=10.0, longitude=77.0),
        places=PLACES,
    )
    await pv.run(state)

    assert len(captured_payloads) >= 1
    day1 = captured_payloads[0]["days"][0]
    assert "recommended_leg_travel" in day1
    assert day1["recommended_leg_travel"][0]["recommended_gap_minutes"] >= day1["recommended_leg_travel"][0]["driving_minutes"]
    assert state.route_plan is not None
    assert state.review_issues == []
