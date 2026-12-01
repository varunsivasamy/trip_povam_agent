"""Composition root: the only place that knows which concrete classes are used."""

from datetime import date

import httpx

from .adapters import (
    GdacsEvents,
    GooglePlaces,
    NasaEonetHazards,
    OpenMeteoForecast,
    OpenMeteoGeocoder,
    OpenMeteoSevereWeather,
    OpenStreetMapPlaces,
    OsrmRouteGeocoder,
    OsrmRouteRouter,
    SandboxBookingProvider,
    UsgsEarthquakes,
)
from .agents.approval_booking import ApprovalBookingAgent
from .agents.base import Clock
from .agents.booking import BookingAgent
from .agents.critic import CriticAgent
from .agents.discovery import DiscoveryAgent
from .agents.intake import IntakeAgent
from .agents.itinerary import ItineraryAgent
from .agents.locate import LocateAgent
from .agents.places import PlacesAgent
from .agents.planning_validation import PlanningValidationAgent
from .agents.presenter import PresenterAgent
from .agents.route_finder import RouteFinderAgent
from .agents.safety import SafetyAgent
from .agents.weather import WeatherAgent
from .config import Settings
from .llm import LLM, GeminiBackend, OllamaBackend
from .orchestrator import AgentSet, Orchestrator
from .ports import Geocoder, PlacesProvider, RouteProvider


def _build_llm(settings: Settings, http: httpx.AsyncClient) -> LLM:
    if settings.llm_provider == "gemini" and settings.gemini_api_key:
        return LLM(GeminiBackend(api_key=settings.gemini_api_key, model=settings.gemini_model))
    return LLM(OllamaBackend(http, settings.ollama_url, settings.ollama_model))


def build_orchestrator(settings: Settings, http: httpx.AsyncClient, clock: Clock = date.today) -> Orchestrator:
    llm = _build_llm(settings, http)

    open_meteo_geo = OpenMeteoGeocoder(http)
    geocoder: Geocoder = (
        OsrmRouteGeocoder(http, settings.osrmroute_api_key, settings.osrmroute_base_url, fallback=open_meteo_geo)
        if settings.osrmroute_api_key
        else open_meteo_geo
    )

    places_provider: PlacesProvider = (
        GooglePlaces(http, settings.google_places_key)
        if settings.google_places_key
        else OpenStreetMapPlaces(http)
    )

    router: RouteProvider | None = (
        OsrmRouteRouter(http, settings.osrmroute_api_key, settings.osrmroute_base_url)
        if settings.osrmroute_api_key
        else None
    )

    # Concrete sub-agents
    intake = IntakeAgent(llm, clock)
    locate = LocateAgent(geocoder)
    hazard_sources = [
        UsgsEarthquakes(http),
        GdacsEvents(http),
        NasaEonetHazards(http),
        OpenMeteoSevereWeather(http),
    ]
    safety = SafetyAgent(hazard_sources, llm)
    weather = WeatherAgent(OpenMeteoForecast(http), clock)
    places = PlacesAgent(places_provider)
    route_finder = RouteFinderAgent(router=router, geocoder=geocoder) if router is not None else None
    itinerary = ItineraryAgent(llm, route_finder=route_finder)
    critic = CriticAgent(router=router)
    booking_provider = SandboxBookingProvider()
    booking = BookingAgent(booking_provider)
    presenter = PresenterAgent(llm)

    # 3 Consolidated Agents:
    # 1. DiscoveryAgent: Intake + Locate + Safety + Weather + Places
    discovery = DiscoveryAgent(
        llm=llm,
        geocoder=geocoder,
        hazard_sources=hazard_sources,
        weather_provider=OpenMeteoForecast(http),
        places_provider=places_provider,
        clock=clock,
    )
    # 2. PlanningValidationAgent: RouteFinder (live OSRM maps) + Planner + Critic with self-repair
    planning_validation = PlanningValidationAgent(llm=llm, router=router, geocoder=geocoder)
    # 3. ApprovalBookingAgent: Presenter + Human-in-the-loop gate + Booking
    approval_booking = ApprovalBookingAgent(llm=llm, booking_provider=booking_provider)

    return Orchestrator(
        AgentSet(
            intake=intake,
            locate=locate,
            safety=safety,
            weather=weather,
            places=places,
            itinerary=itinerary,
            critic=critic,
            booking=booking,
            presenter=presenter,
            discovery=discovery,
            planning_validation=planning_validation,
            route_finder=planning_validation.route_finder,
            approval_booking=approval_booking,
        )
    )
