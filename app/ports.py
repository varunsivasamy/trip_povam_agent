"""Interfaces the agents depend on. Adapters implement them; tests fake them."""

from collections.abc import Sequence
from datetime import date
from typing import Any, Protocol

from .models import Alert, BookingItem, DailyWeather, GeoPoint, Place, Reservation


class Geocoder(Protocol):
    async def locate(self, query: str) -> GeoPoint | None: ...


class ForecastProvider(Protocol):
    async def daily(self, geo: GeoPoint, start: date, end: date) -> list[DailyWeather]: ...


class HazardSource(Protocol):
    name: str

    async def fetch(self, geo: GeoPoint) -> list[Alert]: ...


class PlacesProvider(Protocol):
    async def search(self, query: str, geo: GeoPoint) -> list[Place]: ...


class BookingProvider(Protocol):
    async def reserve(self, item: BookingItem) -> Reservation: ...


class RouteProvider(Protocol):
    async def travel_minutes(self, origin: Place, destination: Place) -> int | None: ...


class MapsRouteProvider(RouteProvider, Protocol):
    async def find_routes(
        self,
        waypoints: Sequence[tuple[float, float]],
        *,
        profile: str = "driving",
        alternatives: bool = True,
        steps: bool = True,
    ) -> dict[str, Any] | None: ...

    async def duration_matrix(
        self,
        waypoints: Sequence[tuple[float, float]],
        *,
        profile: str = "driving",
    ) -> list[list[float]] | None: ...
