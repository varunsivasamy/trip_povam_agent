"""Concrete implementations of the ports: free public APIs, OSRMRoute, Google Places, and sandbox booker."""

import asyncio
import time
from datetime import UTC, date, datetime, timedelta
from typing import Any
from uuid import uuid4

import httpx

from .errors import RetryableError
from .http import request_json
from .models import (
    Alert,
    BookingItem,
    DailyWeather,
    GeoPoint,
    Place,
    Reservation,
    Severity,
)
from .planning import TRAVEL_OVERHEAD_MINUTES, haversine_km
from .ports import Geocoder

_WMO_CODES = [
    (0, "clear"), (3, "partly cloudy to overcast"), (48, "fog"), (57, "drizzle"), (67, "rain"),
    (77, "snow"), (82, "rain showers"), (86, "snow showers"), (99, "thunderstorms"),
]


def describe_weather_code(code: int | None) -> str:
    if code is None:
        return "unknown"
    return next((text for limit, text in _WMO_CODES if code <= limit), "unknown")


def _parse_datetime(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


class OpenMeteoGeocoder:
    _URL = "https://geocoding-api.open-meteo.com/v1/search"

    def __init__(self, http: httpx.AsyncClient) -> None:
        self._http = http

    async def locate(self, query: str) -> GeoPoint | None:
        name = query.split(",")[0].strip()  # the API matches place names, not "City, Country"
        data = await request_json(self._http, "GET", self._URL, params={"name": name, "count": 1, "language": "en"})
        results = data.get("results") or []
        if not results:
            return None
        found = results[0]
        return GeoPoint(
            name=found["name"], country=found.get("country", ""),
            latitude=found["latitude"], longitude=found["longitude"],
        )


class OsrmRouteGeocoder:
    """Real-time forward geocoder backed by OSRMRoute (`/api/1/geocode`), with optional fallback."""

    def __init__(
        self,
        http: httpx.AsyncClient,
        api_key: str,
        base_url: str = "https://osrmroute.com",
        fallback: Geocoder | None = None,
    ) -> None:
        self._http = http
        self._url = f"{base_url.rstrip('/')}/api/1/geocode"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._fallback = fallback

    async def locate(self, query: str) -> GeoPoint | None:
        try:
            data = await request_json(
                self._http,
                "GET",
                self._url,
                params={"q": query.strip(), "lang": "en"},
                headers=self._headers,
            )
            hits = data.get("hits") or []
            if hits:
                preferred = next(
                    (h for h in hits if h.get("type") in ("city", "town", "village") and "point" in h),
                    hits[0],
                )
                point = preferred.get("point") or {}
                if "lat" in point and "lng" in point:
                    raw_name = str(preferred.get("city") or preferred.get("name") or query).split(",")[0].strip()
                    return GeoPoint(
                        name=raw_name or query,
                        country=str(preferred.get("country") or ""),
                        latitude=float(point["lat"]),
                        longitude=float(point["lng"]),
                    )
        except RetryableError:
            if self._fallback is None:
                raise
        if self._fallback is not None:
            return await self._fallback.locate(query)
        return None


class OsrmRouteRouter:
    """Real-time road routing via OSRMRoute (`/api/v1/osrm/route/v1/driving/...`)."""

    def __init__(
        self,
        http: httpx.AsyncClient,
        api_key: str,
        base_url: str = "https://osrmroute.com",
    ) -> None:
        self._http = http
        self._base = f"{base_url.rstrip('/')}/api/v1/osrm/route/v1/driving"
        self._headers = {"Authorization": f"Bearer {api_key}"}

    async def travel_minutes(self, origin: Place, destination: Place) -> int | None:
        coords = f"{origin.longitude},{origin.latitude};{destination.longitude},{destination.latitude}"
        try:
            data = await request_json(
                self._http,
                "GET",
                f"{self._base}/{coords}",
                params={"overview": "false"},
                headers=self._headers,
                timeout=10.0,
            )
        except RetryableError:
            return None
        routes = data.get("routes") or []
        if not routes or "duration" not in routes[0]:
            return None
        driving_min = round(float(routes[0]["duration"]) / 60.0)
        return max(1, driving_min) + TRAVEL_OVERHEAD_MINUTES


class OpenMeteoForecast:
    _URL = "https://api.open-meteo.com/v1/forecast"
    _DAILY = "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,wind_speed_10m_max"

    def __init__(self, http: httpx.AsyncClient) -> None:
        self._http = http

    async def daily(self, geo: GeoPoint, start: date, end: date) -> list[DailyWeather]:
        params = {
            "latitude": geo.latitude, "longitude": geo.longitude, "daily": self._DAILY,
            "start_date": start.isoformat(), "end_date": end.isoformat(), "timezone": "auto",
        }
        daily = (await request_json(self._http, "GET", self._URL, params=params))["daily"]
        return [
            DailyWeather(
                date=daily["time"][i],
                summary=describe_weather_code(daily["weather_code"][i]),
                temp_min=daily["temperature_2m_min"][i],
                temp_max=daily["temperature_2m_max"][i],
                precip_probability=daily["precipitation_probability_max"][i],
                wind_max_kmh=daily["wind_speed_10m_max"][i],
            )
            for i in range(len(daily["time"]))
        ]


class UsgsEarthquakes:
    name = "USGS"
    _URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
    _RADIUS_KM = 300
    _LOOKBACK_DAYS = 14
    _MIN_MAGNITUDE = 5

    def __init__(self, http: httpx.AsyncClient) -> None:
        self._http = http

    async def fetch(self, geo: GeoPoint) -> list[Alert]:
        since = datetime.now(UTC) - timedelta(days=self._LOOKBACK_DAYS)
        params = {
            "format": "geojson", "latitude": geo.latitude, "longitude": geo.longitude,
            "maxradiuskm": self._RADIUS_KM, "minmagnitude": self._MIN_MAGNITUDE,
            "starttime": since.date().isoformat(),
        }
        data = await request_json(self._http, "GET", self._URL, params=params, timeout=10.0)
        return [self._to_alert(feature["properties"]) for feature in data.get("features", [])]

    @staticmethod
    def _to_alert(props: dict[str, Any]) -> Alert:
        magnitude = props["mag"]
        severity: Severity = "red" if magnitude >= 7 else "orange" if magnitude >= 6 else "green"
        return Alert(
            kind="earthquake", severity=severity, source="USGS",
            description=f"M{magnitude} earthquake, {props.get('place', 'nearby')}",
            issued_at=datetime.fromtimestamp(props["time"] / 1000, UTC), url=props.get("url"),
        )


class GdacsEvents:
    """Cyclones, floods, volcanoes and wildfires from GDACS (GeoJSON event list, no API key)."""

    name = "GDACS"
    _URL = "https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH"
    _RADIUS_KM = 500
    _LOOKBACK_DAYS = 7
    _KINDS = {"TC": "tropical cyclone", "FL": "flood", "VO": "volcano", "WF": "wildfire"}

    def __init__(self, http: httpx.AsyncClient) -> None:
        self._http = http

    async def fetch(self, geo: GeoPoint) -> list[Alert]:
        today = datetime.now(UTC).date()
        params = {
            "eventlist": ";".join(self._KINDS),
            "fromdate": (today - timedelta(days=self._LOOKBACK_DAYS)).isoformat(),
            "todate": today.isoformat(),
        }
        data = await request_json(self._http, "GET", self._URL, params=params, timeout=10.0)
        alerts = (self._to_alert(feature, geo) for feature in data.get("features", []))
        return [alert for alert in alerts if alert is not None]

    def _to_alert(self, feature: dict[str, Any], geo: GeoPoint) -> Alert | None:
        props, geometry = feature.get("properties", {}), feature.get("geometry", {})
        level = str(props.get("alertlevel", "")).lower()
        if geometry.get("type") != "Point" or level not in ("green", "orange", "red"):
            return None
        lon, lat = geometry["coordinates"][:2]
        if haversine_km(geo.latitude, geo.longitude, lat, lon) > self._RADIUS_KM:
            return None
        kind = self._KINDS.get(props.get("eventtype"), "hazard")
        return Alert(
            kind=kind, severity=level, source="GDACS",  # type: ignore[arg-type]
            description=f"{level.title()} alert {kind}: {props.get('name') or props.get('description', '')}".strip(),
            issued_at=_parse_datetime(props.get("fromdate")), url=(props.get("url") or {}).get("report"),
        )


class GooglePlaces:
    _URL = "https://places.googleapis.com/v1/places:searchText"
    _FIELDS = "places.id,places.displayName,places.rating,places.userRatingCount,places.location,places.formattedAddress"
    _BIAS_RADIUS_M = 30000.0

    def __init__(self, http: httpx.AsyncClient, api_key: str) -> None:
        self._http = http
        self._headers = {"X-Goog-Api-Key": api_key, "X-Goog-FieldMask": self._FIELDS}

    async def search(self, query: str, geo: GeoPoint) -> list[Place]:
        body = {
            "textQuery": query,
            "maxResultCount": 20,
            "locationBias": {
                "circle": {"center": {"latitude": geo.latitude, "longitude": geo.longitude}, "radius": self._BIAS_RADIUS_M}
            },
        }
        data = await request_json(self._http, "POST", self._URL, json=body, headers=self._headers)
        return [
            Place(
                id=raw["id"], name=raw["displayName"]["text"], rating=raw["rating"],
                review_count=raw.get("userRatingCount", 0),
                latitude=raw["location"]["latitude"], longitude=raw["location"]["longitude"],
                address=raw.get("formattedAddress", ""),
            )
            for raw in data.get("places", [])
            if "rating" in raw
        ]


class OpenStreetMapPlaces:
    """Real-time POI search using OpenStreetMap Nominatim (bounded around destination coordinates)."""

    _URL = "https://nominatim.openstreetmap.org/search"
    _HEADERS = {"User-Agent": "TripPlannerAgent/1.0 (local-dev)", "Accept": "application/json"}
    _EXCLUDED_CLASSES = {"highway", "landuse", "boundary", "place", "railway"}
    _GENERIC_NAMES = {"attraction", "restaurant", "cafe", "tea", "park", "park area", "museum", "viewpoint", "parking"}
    _BOX_DELTA = 0.25

    def __init__(self, http: httpx.AsyncClient, min_interval_s: float = 1.05) -> None:
        self._http = http
        self._min_interval_s = min_interval_s
        self._lock = asyncio.Lock()
        self._last_call = 0.0

    async def search(self, query: str, geo: GeoPoint) -> list[Place]:
        terms = self._expand_terms(query)
        viewbox = (
            f"{geo.longitude - self._BOX_DELTA},{geo.latitude + self._BOX_DELTA},"
            f"{geo.longitude + self._BOX_DELTA},{geo.latitude - self._BOX_DELTA}"
        )
        found: dict[str, Place] = {}
        for term in terms:
            raw_items = await self._query_nominatim(term, viewbox)
            for item in raw_items:
                place = self._to_place(item)
                if place is not None and place.id not in found:
                    found[place.id] = place
        return sorted(found.values(), key=lambda p: p.rating, reverse=True)

    @staticmethod
    def _expand_terms(query: str) -> list[str]:
        lower = query.lower().strip()
        if lower.startswith("top attractions in "):
            return ["viewpoint", "museum", "attraction", "park"]
        if lower.startswith("best local restaurants in "):
            return ["restaurant"]
        topic = lower.split(" in ", 1)[0].strip()
        if " " in topic:
            return [topic, topic.split()[0]]
        return [topic]

    async def _query_nominatim(self, term: str, viewbox: str) -> list[dict[str, Any]]:
        params = {
            "q": term,
            "format": "json",
            "limit": 8,
            "viewbox": viewbox,
            "bounded": 1,
        }
        async with self._lock:
            elapsed = time.monotonic() - self._last_call
            if elapsed < self._min_interval_s:
                await asyncio.sleep(self._min_interval_s - elapsed)
            try:
                response = await self._http.get(self._URL, params=params, headers=self._HEADERS)
                response.raise_for_status()
                data = response.json()
            except (httpx.HTTPError, ValueError) as exc:
                raise RetryableError(f"GET {self._URL} failed: {exc}") from exc
            finally:
                self._last_call = time.monotonic()
        return data if isinstance(data, list) else []

    def _to_place(self, item: dict[str, Any]) -> Place | None:
        name = str(item.get("name") or "").strip()
        if not name or name.lower() in self._GENERIC_NAMES:
            return None
        osm_class = str(item.get("class") or "").lower()
        osm_type = str(item.get("type") or "").lower()
        if osm_class in self._EXCLUDED_CLASSES:
            return None
        if osm_class == "building" and osm_type == "yes":
            return None
        if "parking" in name.lower() or osm_type == "parking":
            return None
        importance = float(item.get("importance") or 0.0)
        rating = round(min(4.9, max(4.0, 4.0 + importance)), 1)
        osm_id = item.get("osm_id") or item.get("place_id")
        osm_kind = str(item.get("osm_type") or "osm")
        return Place(
            id=f"osm_{osm_kind}_{osm_id}",
            name=name,
            rating=rating,
            review_count=0,
            latitude=float(item["lat"]),
            longitude=float(item["lon"]),
            address=str(item.get("display_name") or ""),
        )


class SandboxBookingProvider:
    """Testing-phase booker: records the reservation, moves no money. Replace with a real provider later."""

    async def reserve(self, item: BookingItem) -> Reservation:
        return Reservation(item=item, reference=f"SANDBOX-{uuid4().hex[:8].upper()}", status="sandbox-held")
