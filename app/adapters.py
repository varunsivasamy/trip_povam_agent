"""Concrete implementations of the ports: free public APIs, OSRMRoute, Google Places, and sandbox booker."""

import asyncio
from collections.abc import Sequence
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
    """Real-time road routing, route alternatives, and duration matrices via OSRMRoute (`/api/v1/osrm/...`)."""

    def __init__(
        self,
        http: httpx.AsyncClient,
        api_key: str,
        base_url: str = "https://osrmroute.com",
    ) -> None:
        self._http = http
        self._api_root = f"{base_url.rstrip('/')}/api/v1/osrm"
        self._headers = {"Authorization": f"Bearer {api_key}"}

    @staticmethod
    def _encode_coords(waypoints: Sequence[tuple[float, float]]) -> str:
        return ";".join(f"{lon},{lat}" for lat, lon in waypoints)

    async def travel_minutes(self, origin: Place, destination: Place) -> int | None:
        coords = self._encode_coords([(origin.latitude, origin.longitude), (destination.latitude, destination.longitude)])
        try:
            data = await request_json(
                self._http,
                "GET",
                f"{self._api_root}/route/v1/driving/{coords}",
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

    async def find_routes(
        self,
        waypoints: Sequence[tuple[float, float]],
        *,
        profile: str = "driving",
        alternatives: bool = True,
        steps: bool = True,
    ) -> dict[str, Any] | None:
        if len(waypoints) < 2:
            return None
        coords = self._encode_coords(waypoints)
        params = {
            "alternatives": "true" if (alternatives and len(waypoints) == 2) else "false",
            "steps": "true" if steps else "false",
            "overview": "simplified" if len(waypoints) == 2 else "false",
            "geometries": "geojson",
        }
        try:
            resp = await self._http.get(
                f"{self._api_root}/route/v1/{profile}/{coords}",
                params=params,
                headers=self._headers,
                timeout=25.0,
            )
            if resp.status_code == 422:
                return None
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise RetryableError(f"GET route failed: {exc}") from exc
        if data.get("code") != "Ok" or not data.get("routes"):
            return None
        return data

    async def duration_matrix(
        self,
        waypoints: Sequence[tuple[float, float]],
        *,
        profile: str = "driving",
    ) -> list[list[float]] | None:
        if len(waypoints) < 2:
            return None
        coords = self._encode_coords(waypoints)
        try:
            resp = await self._http.get(
                f"{self._api_root}/table/v1/{profile}/{coords}",
                params={"annotations": "duration"},
                headers=self._headers,
                timeout=15.0,
            )
            if resp.status_code == 422:
                return None
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise RetryableError(f"GET table failed: {exc}") from exc
        durations = data.get("durations")
        return durations if isinstance(durations, list) else None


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
    """Cyclones, floods, volcanoes and wildfires from GDACS (GeoJSON event list, no API key).

    Handles 204 No Content (empty window) and both Point and Polygon geometries.
    """

    name = "GDACS"
    _URL = "https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH"
    _RADIUS_KM = 500
    _LOOKBACK_DAYS = 14  # extended to 14 days for more coverage
    _KINDS = {"TC": "tropical cyclone", "FL": "flood", "VO": "volcano", "WF": "wildfire", "EQ": "earthquake"}

    def __init__(self, http: httpx.AsyncClient) -> None:
        self._http = http

    async def fetch(self, geo: GeoPoint) -> list[Alert]:
        today = datetime.now(UTC).date()
        params = {
            "eventlist": ";".join(self._KINDS),
            "fromdate": (today - timedelta(days=self._LOOKBACK_DAYS)).isoformat(),
            "todate": today.isoformat(),
        }
        try:
            resp = await self._http.get(self._URL, params=params, timeout=10.0)
        except httpx.HTTPError as exc:
            raise RetryableError(f"GDACS request failed: {exc}") from exc
        if resp.status_code == 204:
            return []  # empty window — not an error
        try:
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            raise RetryableError(f"GDACS response error: {exc}") from exc
        alerts = (self._to_alert(feature, geo) for feature in data.get("features", []))
        return [alert for alert in alerts if alert is not None]

    def _centroid(self, geometry: dict[str, Any]) -> tuple[float, float] | None:
        """Return (lat, lon) centroid for Point or Polygon geometries."""
        gtype = geometry.get("type")
        coords = geometry.get("coordinates")
        if not coords:
            return None
        if gtype == "Point":
            lon, lat = coords[:2]
            return float(lat), float(lon)
        if gtype == "Polygon":
            ring = coords[0]
            lon = sum(c[0] for c in ring) / len(ring)
            lat = sum(c[1] for c in ring) / len(ring)
            return float(lat), float(lon)
        if gtype == "MultiPolygon":
            ring = coords[0][0]
            lon = sum(c[0] for c in ring) / len(ring)
            lat = sum(c[1] for c in ring) / len(ring)
            return float(lat), float(lon)
        return None

    def _to_alert(self, feature: dict[str, Any], geo: GeoPoint) -> Alert | None:
        props, geometry = feature.get("properties", {}), feature.get("geometry", {})
        level = str(props.get("alertlevel", "")).lower()
        if level not in ("green", "orange", "red"):
            return None
        centroid = self._centroid(geometry)
        if centroid is None:
            return None
        lat, lon = centroid
        if haversine_km(geo.latitude, geo.longitude, lat, lon) > self._RADIUS_KM:
            return None
        kind = self._KINDS.get(props.get("eventtype"), "hazard")
        return Alert(
            kind=kind, severity=level, source="GDACS",  # type: ignore[arg-type]
            description=f"{level.title()} alert {kind}: {props.get('name') or props.get('description', '')}".strip(),
            issued_at=_parse_datetime(props.get("fromdate")), url=(props.get("url") or {}).get("report"),
        )


class NasaEonetHazards:
    """Real-time natural hazards from NASA EONET v3 (wildfires, volcanoes, severe storms, sea/lake ice).

    Free API, no key required. Covers events globally with geometry coordinates.
    """

    name = "NASA-EONET"
    _URL = "https://eonet.gsfc.nasa.gov/api/v3/events"
    _RADIUS_KM = 400
    _LOOKBACK_DAYS = 14
    _CATEGORY_TO_KIND = {
        "wildfires": "wildfire",
        "volcanoes": "volcano",
        "severeStorms": "severe storm",
        "floods": "flood",
        "earthquakes": "earthquake",
        "landslides": "landslide",
        "drought": "drought",
        "dustHaze": "dust/haze",
        "manmade": "manmade hazard",
        "seaLakeIce": "ice hazard",
        "snow": "snow hazard",
        "temperatureExtremes": "extreme temperature",
    }

    def __init__(self, http: httpx.AsyncClient) -> None:
        self._http = http

    async def fetch(self, geo: GeoPoint) -> list[Alert]:
        since = (datetime.now(UTC) - timedelta(days=self._LOOKBACK_DAYS)).date().isoformat()
        params = {"status": "open,closed", "start": since, "limit": 200}
        try:
            resp = await self._http.get(self._URL, params=params, timeout=12.0)
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise RetryableError(f"NASA EONET request failed: {exc}") from exc
        alerts: list[Alert] = []
        for event in data.get("events", []):
            alert = self._to_alert(event, geo)
            if alert is not None:
                alerts.append(alert)
        return alerts

    def _to_alert(self, event: dict[str, Any], geo: GeoPoint) -> Alert | None:
        geometries = event.get("geometry", [])
        if not geometries:
            return None
        # Use the most recent geometry entry
        geom = geometries[-1]
        gtype = geom.get("type")
        coords = geom.get("coordinates")
        if not coords:
            return None
        try:
            if gtype == "Point":
                lon, lat = float(coords[0]), float(coords[1])
            elif gtype == "Polygon":
                ring = coords[0]
                lon = sum(c[0] for c in ring) / len(ring)
                lat = sum(c[1] for c in ring) / len(ring)
            else:
                return None
        except (TypeError, IndexError):
            return None
        if haversine_km(geo.latitude, geo.longitude, lat, lon) > self._RADIUS_KM:
            return None

        cats = event.get("categories", [])
        cat_id = cats[0].get("id", "") if cats else ""
        kind = self._CATEGORY_TO_KIND.get(cat_id, "natural hazard")

        # NASA EONET severity heuristic: "open" active events are more severe
        is_active = event.get("closed") is None
        magnitude = geom.get("magnitudeValue")
        severity: Severity
        if is_active and cat_id in ("wildfires", "severeStorms", "volcanoes"):
            severity = "red"
        elif is_active:
            severity = "orange"
        else:
            severity = "green"

        title = event.get("title", "Natural hazard event")
        mag_str = f" (magnitude {magnitude})" if magnitude else ""
        issued_at = _parse_datetime(geom.get("date"))
        url = event.get("sources", [{}])[0].get("url") if event.get("sources") else None
        return Alert(
            kind=kind, severity=severity, source="NASA-EONET",  # type: ignore[arg-type]
            description=f"{title}{mag_str} — {kind} detected near destination",
            issued_at=issued_at, url=url,
        )


class OpenMeteoSevereWeather:
    """Severe weather alerts derived from Open-Meteo hourly forecasts (high winds, heavy rain, extreme temps).

    Uses the same API as the weather agent but with hourly resolution and much tighter thresholds.
    No API key required.
    """

    name = "Open-Meteo-Severe"
    _URL = "https://api.open-meteo.com/v1/forecast"
    _HOURLY = "wind_speed_10m,precipitation,temperature_2m,weathercode"
    _WIND_RED_KMH = 80.0      # storm / dangerous driving
    _WIND_ORANGE_KMH = 50.0   # strong wind warning
    _PRECIP_RED_MM = 25.0     # extreme rain per hour
    _PRECIP_ORANGE_MM = 10.0  # heavy rain per hour
    _TEMP_HIGH_RED = 42.0     # dangerous heat
    _TEMP_HIGH_ORANGE = 38.0
    _TEMP_LOW_RED = -15.0     # dangerous cold
    _TEMP_LOW_ORANGE = -5.0
    # WMO codes for severe weather: thunderstorms (95-99), heavy snow (75-77), freezing rain (66-67)
    _SEVERE_CODES = {95, 96, 97, 98, 99, 75, 76, 77, 66, 67}
    _LOOKFORWARD_DAYS = 7

    def __init__(self, http: httpx.AsyncClient) -> None:
        self._http = http

    async def fetch(self, geo: GeoPoint) -> list[Alert]:
        params = {
            "latitude": geo.latitude,
            "longitude": geo.longitude,
            "hourly": self._HOURLY,
            "forecast_days": self._LOOKFORWARD_DAYS,
            "timezone": "auto",
        }
        try:
            resp = await self._http.get(self._URL, params=params, timeout=10.0)
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise RetryableError(f"Open-Meteo severe weather request failed: {exc}") from exc

        hourly = data.get("hourly", {})
        times = hourly.get("time", [])
        winds = hourly.get("wind_speed_10m", [])
        precips = hourly.get("precipitation", [])
        temps = hourly.get("temperature_2m", [])
        codes = hourly.get("weathercode", [])

        alerts: list[Alert] = []
        seen: set[str] = set()

        for i, ts in enumerate(times):
            issued = _parse_datetime(ts)

            wind = winds[i] if i < len(winds) else None
            if wind is not None:
                if wind >= self._WIND_RED_KMH and "wind-red" not in seen:
                    alerts.append(Alert(
                        kind="severe wind", severity="red", source="Open-Meteo-Severe",
                        description=f"Dangerous wind speed forecast: {wind:.0f} km/h",
                        issued_at=issued,
                    ))
                    seen.add("wind-red")
                elif wind >= self._WIND_ORANGE_KMH and "wind-orange" not in seen:
                    alerts.append(Alert(
                        kind="strong wind", severity="orange", source="Open-Meteo-Severe",
                        description=f"Strong wind forecast: {wind:.0f} km/h",
                        issued_at=issued,
                    ))
                    seen.add("wind-orange")

            precip = precips[i] if i < len(precips) else None
            if precip is not None:
                if precip >= self._PRECIP_RED_MM and "precip-red" not in seen:
                    alerts.append(Alert(
                        kind="extreme rain", severity="red", source="Open-Meteo-Severe",
                        description=f"Extreme hourly precipitation forecast: {precip:.1f} mm/h",
                        issued_at=issued,
                    ))
                    seen.add("precip-red")
                elif precip >= self._PRECIP_ORANGE_MM and "precip-orange" not in seen:
                    alerts.append(Alert(
                        kind="heavy rain", severity="orange", source="Open-Meteo-Severe",
                        description=f"Heavy hourly precipitation forecast: {precip:.1f} mm/h",
                        issued_at=issued,
                    ))
                    seen.add("precip-orange")

            temp = temps[i] if i < len(temps) else None
            if temp is not None:
                if temp >= self._TEMP_HIGH_RED and "heat-red" not in seen:
                    alerts.append(Alert(
                        kind="extreme heat", severity="red", source="Open-Meteo-Severe",
                        description=f"Dangerous heat forecast: {temp:.1f}°C",
                        issued_at=issued,
                    ))
                    seen.add("heat-red")
                elif temp >= self._TEMP_HIGH_ORANGE and "heat-orange" not in seen:
                    alerts.append(Alert(
                        kind="heat warning", severity="orange", source="Open-Meteo-Severe",
                        description=f"Extreme heat forecast: {temp:.1f}°C",
                        issued_at=issued,
                    ))
                    seen.add("heat-orange")
                elif temp <= self._TEMP_LOW_RED and "cold-red" not in seen:
                    alerts.append(Alert(
                        kind="extreme cold", severity="red", source="Open-Meteo-Severe",
                        description=f"Dangerous cold forecast: {temp:.1f}°C",
                        issued_at=issued,
                    ))
                    seen.add("cold-red")
                elif temp <= self._TEMP_LOW_ORANGE and "cold-orange" not in seen:
                    alerts.append(Alert(
                        kind="cold warning", severity="orange", source="Open-Meteo-Severe",
                        description=f"Severe cold forecast: {temp:.1f}°C",
                        issued_at=issued,
                    ))
                    seen.add("cold-orange")

            code = codes[i] if i < len(codes) else None
            if code is not None and int(code) in self._SEVERE_CODES and "weather-code" not in seen:
                desc = describe_weather_code(int(code))
                alerts.append(Alert(
                    kind="severe weather", severity="orange", source="Open-Meteo-Severe",
                    description=f"Severe weather forecast: {desc}",
                    issued_at=issued,
                ))
                seen.add("weather-code")

        return alerts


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
