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
from .agents.base import Clock
from .agents.booking import BookingAgent
from .agents.critic import CriticAgent
from .agents.intake import IntakeAgent
from .agents.itinerary import ItineraryAgent
from .agents.locate import LocateAgent
from .agents.places import PlacesAgent
from .agents.presenter import PresenterAgent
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

    return Orchestrator(
        AgentSet(
            intake=IntakeAgent(llm, clock),
            locate=LocateAgent(geocoder),
            safety=SafetyAgent(
                [
                    UsgsEarthquakes(http),
                    GdacsEvents(http),
                    NasaEonetHazards(http),
                    OpenMeteoSevereWeather(http),
                ],
                llm,
            ),
            weather=WeatherAgent(OpenMeteoForecast(http), clock),
            places=PlacesAgent(places_provider),
            itinerary=ItineraryAgent(llm),
            critic=CriticAgent(router=router),
            booking=BookingAgent(SandboxBookingProvider()),
            presenter=PresenterAgent(llm),
        )
    )
