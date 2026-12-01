"""Maps Integration & Route Finder Agent: queries live OSRM maps, compares alternatives, and optimizes stop order."""

import itertools
import logging
from collections.abc import Sequence
from typing import Any
from urllib.parse import quote

from ..errors import RetryableError
from ..models import DayPlan, DayRoute, Place, RouteOption, Stop, TripRoutePlan, TripState
from ..planning import (
    CITY_SPEED_KMH,
    LATEST_END_MINUTES,
    TRAVEL_OVERHEAD_MINUTES,
    distance_km,
    format_minutes,
    to_minutes,
)
from ..ports import Geocoder, MapsRouteProvider

log = logging.getLogger(__name__)

_OSM_ENGINES = {
    "driving": "fossgis_osrm_car",
    "walking": "fossgis_osrm_foot",
    "cycling": "fossgis_osrm_bike",
}


def build_osm_directions_url(waypoints: Sequence[tuple[float, float]], profile: str = "driving") -> str:
    """Build a clickable OpenStreetMap live directions URL for the given (lat, lon) waypoints."""
    if not waypoints:
        return ""
    if len(waypoints) == 1:
        lat, lon = waypoints[0]
        return f"https://www.openstreetmap.org/?mlat={lat:.5f}&mlon={lon:.5f}#map=15/{lat:.5f}/{lon:.5f}"
    engine = _OSM_ENGINES.get(profile, "fossgis_osrm_car")
    raw_route = ";".join(f"{lat:.5f},{lon:.5f}" for lat, lon in waypoints)
    return f"https://www.openstreetmap.org/directions?engine={engine}&route={quote(raw_route, safe='')}"


def _format_step(step: dict[str, Any]) -> str | None:
    maneuver = step.get("maneuver") or {}
    m_type = str(maneuver.get("type") or "").replace("_", " ").strip()
    modifier = str(maneuver.get("modifier") or "").strip()
    road = str(step.get("name") or "").strip()
    dist_m = float(step.get("distance") or 0.0)
    if m_type == "arrive":
        return "Arrive at destination"
    if not road and dist_m < 200:
        return None
    action = f"{m_type} {modifier}".strip().capitalize() if m_type else "Continue"
    road_part = f" onto {road}" if road else ""
    dist_part = f" ({dist_m / 1000:.1f} km)" if dist_m >= 500 else f" ({round(dist_m)} m)" if dist_m >= 50 else ""
    return f"{action}{road_part}{dist_part}"


def parse_route_options(routes: list[dict[str, Any]]) -> tuple[list[RouteOption], list[str], list[str]]:
    """Sort candidate OSRM routes by duration ascending and extract options, road summaries, and turns."""
    sorted_routes = sorted(routes, key=lambda r: float(r.get("duration", 0.0)))
    options: list[RouteOption] = []
    fastest_road_summaries: list[str] = []
    fastest_turns: list[str] = []

    for idx, route in enumerate(sorted_routes):
        dist_km = round(float(route.get("distance", 0.0)) / 1000.0, 1)
        dur_min = max(1, round(float(route.get("duration", 0.0)) / 60.0))
        legs = route.get("legs") or []
        leg_roads = [str(leg.get("summary")).strip() for leg in legs if str(leg.get("summary") or "").strip()]
        road_summary = " -> ".join(dict.fromkeys(leg_roads)) if leg_roads else "Local roads"
        label = "Fastest Route" if idx == 0 else f"Alternative {idx}"
        options.append(
            RouteOption(
                label=label,
                distance_km=dist_km,
                duration_minutes=dur_min,
                road_summary=road_summary,
                is_fastest=(idx == 0),
            )
        )
        if idx == 0:
            fastest_road_summaries = leg_roads
            for leg in legs:
                for step in leg.get("steps") or []:
                    formatted = _format_step(step)
                    if formatted and formatted not in fastest_turns:
                        fastest_turns.append(formatted)
                    if len(fastest_turns) >= 8:
                        break
                if len(fastest_turns) >= 8:
                    break

    return options, fastest_road_summaries, fastest_turns


def _path_duration(order: Sequence[int], matrix: list[list[float]]) -> float | None:
    total = 0.0
    for i in range(len(order) - 1):
        val = matrix[order[i]][order[i + 1]]
        if val is None:
            return None
        total += float(val)
    return total


def find_fastest_order(matrix: list[list[float]]) -> tuple[list[int], int]:
    """Find the fastest open-path visit order across stops from an OSRM duration matrix.

    Returns (best_indices, saved_minutes).
    """
    n = len(matrix)
    default_order = list(range(n))
    if n <= 2:
        return default_order, 0

    baseline = _path_duration(default_order, matrix)
    if baseline is None:
        return default_order, 0

    best_order = default_order
    best_sec = baseline

    if n <= 7:
        for perm in itertools.permutations(range(n)):
            dur = _path_duration(perm, matrix)
            if dur is not None and dur < best_sec:
                best_sec = dur
                best_order = list(perm)
    else:
        # Greedy nearest-neighbor from index 0 for unusually long days
        unvisited = set(range(1, n))
        order = [0]
        while unvisited:
            curr = order[-1]
            nxt = min(unvisited, key=lambda j: float(matrix[curr][j] or 1e9))
            order.append(nxt)
            unvisited.remove(nxt)
        dur = _path_duration(order, matrix)
        if dur is not None and dur < best_sec:
            best_sec = dur
            best_order = order

    saved_min = max(0, round((baseline - best_sec) / 60.0))
    return best_order, saved_min


def _try_retime_reordered_day(
    day: DayPlan,
    reordered_stops: list[Stop],
    order: list[int],
    matrix: list[list[float]],
) -> bool:
    """Apply reordered stops with valid sequential start_times if the day still ends before 22:00."""
    if not reordered_stops:
        return False
    cursor = to_minutes(day.stops[0].start_time)
    new_stops: list[Stop] = []
    for pos, stop in enumerate(reordered_stops):
        if pos > 0:
            prev_orig = order[pos - 1]
            curr_orig = order[pos]
            leg_sec = float(matrix[prev_orig][curr_orig] or 0.0)
            travel_min = max(1, round(leg_sec / 60.0)) + TRAVEL_OVERHEAD_MINUTES
            cursor += travel_min
        end_min = cursor + stop.duration_minutes
        if end_min > LATEST_END_MINUTES:
            return False
        new_stops.append(stop.model_copy(update={"start_time": format_minutes(cursor)}))
        cursor = end_min
    day.stops = new_stops
    return True


class RouteFinderAgent:
    """Maps Integration & Route Finder Agent: discovers live fastest routes and optimizes stop order."""

    name = "route_finder"

    def __init__(
        self,
        router: MapsRouteProvider | None,
        geocoder: Geocoder | None = None,
        profile: str = "driving",
    ) -> None:
        self._router = router
        self._geocoder = geocoder
        self._profile = profile

    async def optimize_clusters(
        self, clusters: list[list[Place]]
    ) -> tuple[list[list[Place]], list[list[dict[str, Any]]], int]:
        """Pre-order each day's places using live OSRM road duration matrices so the Planner
        schedules stops along the fastest route and knows exact road travel gaps to satisfy the Critic.
        """
        if self._router is None:
            return clusters, [[] for _ in clusters], 0

        ordered_clusters: list[list[Place]] = []
        leg_hints_per_day: list[list[dict[str, Any]]] = []
        total_saved_min = 0

        for cluster in clusters:
            if len(cluster) < 2:
                ordered_clusters.append(cluster)
                leg_hints_per_day.append([])
                continue

            waypoints = [(p.latitude, p.longitude) for p in cluster]
            try:
                matrix = await self._router.duration_matrix(waypoints, profile=self._profile)
            except RetryableError:
                matrix = None

            if not matrix or len(matrix) != len(cluster):
                # Fallback matrix from road/Haversine estimates when a park/peak coordinate is >2km off-road
                n = len(cluster)
                matrix = [
                    [
                        0.0 if i == j else round((distance_km(cluster[i], cluster[j]) / CITY_SPEED_KMH) * 3600.0, 1)
                        for j in range(n)
                    ]
                    for i in range(n)
                ]

            best_order, saved_min = find_fastest_order(matrix)
            if saved_min < 2:
                best_order = list(range(len(cluster)))
                saved_min = 0
            total_saved_min += saved_min

            reordered = [cluster[idx] for idx in best_order]
            hints: list[dict[str, Any]] = []
            for pos in range(len(reordered) - 1):
                a, b = reordered[pos], reordered[pos + 1]
                leg_sec = float(matrix[best_order[pos]][best_order[pos + 1]] or 0.0)
                driving_min = max(1, round(leg_sec / 60.0))
                hints.append(
                    {
                        "from_id": a.id,
                        "from_name": a.name,
                        "to_id": b.id,
                        "to_name": b.name,
                        "driving_minutes": driving_min,
                        "recommended_gap_minutes": driving_min + TRAVEL_OVERHEAD_MINUTES,
                    }
                )
            ordered_clusters.append(reordered)
            leg_hints_per_day.append(hints)

        return ordered_clusters, leg_hints_per_day, total_saved_min

    async def run(self, state: TripState) -> None:
        if self._router is None:
            return

        origin_best: RouteOption | None = None
        origin_alts: list[RouteOption] = []
        origin_url: str | None = None

        # 1. Origin -> Destination highway/inter-city route comparison
        if state.request.origin and state.geo and self._geocoder is not None:
            try:
                origin_geo = await self._geocoder.locate(state.request.origin)
            except RetryableError:
                origin_geo = None
            if origin_geo is not None:
                waypoints = [
                    (origin_geo.latitude, origin_geo.longitude),
                    (state.geo.latitude, state.geo.longitude),
                ]
                origin_url = build_osm_directions_url(waypoints, self._profile)
                try:
                    route_data = await self._router.find_routes(
                        waypoints, profile=self._profile, alternatives=True, steps=True
                    )
                except RetryableError:
                    route_data = None
                if route_data and route_data.get("routes"):
                    options, _, _ = parse_route_options(route_data["routes"])
                    origin_best = options[0]
                    origin_alts = options

        # 2. Day-by-day intra-destination stop route optimization & live maps
        daily_routes: list[DayRoute] = []
        total_dist_km = 0.0
        total_drive_min = 0
        total_saved_min = 0

        if state.itinerary and state.itinerary.days:
            places_by_id = {p.id: p for p in state.places}
            for day in state.itinerary.days:
                valid = [(stop, places_by_id[stop.place_id]) for stop in day.stops if stop.place_id in places_by_id]
                if not valid:
                    continue

                optimized_applied = False
                saved_min = 0

                if len(valid) >= 2:
                    raw_waypoints = [(place.latitude, place.longitude) for _, place in valid]
                    try:
                        matrix = await self._router.duration_matrix(raw_waypoints, profile=self._profile)
                    except RetryableError:
                        matrix = None

                    if matrix and len(matrix) == len(valid):
                        best_order, candidate_saved = find_fastest_order(matrix)
                        if candidate_saved >= 2 and best_order != list(range(len(valid))):
                            reordered_stops = [valid[idx][0] for idx in best_order]
                            if _try_retime_reordered_day(day, reordered_stops, best_order, matrix):
                                valid = [(stop, places_by_id[stop.place_id]) for stop in day.stops if stop.place_id in places_by_id]
                                optimized_applied = True
                                saved_min = candidate_saved
                                total_saved_min += saved_min
                    else:
                        # Fallback duration matrix when a stop (e.g., wildlife park) is >2km from nearest road
                        fallback_matrix = [
                            [
                                0.0 if i == j else round((distance_km(valid[i][1], valid[j][1]) / CITY_SPEED_KMH) * 3600.0, 1)
                                for j in range(len(valid))
                            ]
                            for i in range(len(valid))
                        ]
                        best_order, candidate_saved = find_fastest_order(fallback_matrix)
                        if candidate_saved >= 2 and best_order != list(range(len(valid))):
                            reordered_stops = [valid[idx][0] for idx in best_order]
                            if _try_retime_reordered_day(day, reordered_stops, best_order, fallback_matrix):
                                valid = [(stop, places_by_id[stop.place_id]) for stop in day.stops if stop.place_id in places_by_id]
                                optimized_applied = True
                                saved_min = candidate_saved
                                total_saved_min += saved_min

                final_waypoints = [(place.latitude, place.longitude) for _, place in valid]
                stop_names = [place.name for _, place in valid]
                live_url = build_osm_directions_url(final_waypoints, self._profile)

                if len(valid) == 1:
                    daily_routes.append(
                        DayRoute(
                            day=day.day,
                            stop_names=stop_names,
                            live_map_url=live_url,
                        )
                    )
                    continue

                try:
                    route_data = await self._router.find_routes(
                        final_waypoints, profile=self._profile, alternatives=True, steps=True
                    )
                except RetryableError:
                    route_data = None
                if route_data and route_data.get("routes"):
                    options, road_summaries, turns = parse_route_options(route_data["routes"])
                    fastest = options[0]
                    total_dist_km = round(total_dist_km + fastest.distance_km, 1)
                    total_drive_min += fastest.duration_minutes
                    daily_routes.append(
                        DayRoute(
                            day=day.day,
                            total_distance_km=fastest.distance_km,
                            total_duration_minutes=fastest.duration_minutes,
                            optimized_order_applied=optimized_applied,
                            time_saved_minutes=saved_min,
                            stop_names=stop_names,
                            road_summaries=road_summaries,
                            turn_directions=turns,
                            alternatives=options,
                            live_map_url=live_url,
                        )
                    )
                else:
                    # Multi-waypoint route returned None (e.g., one stop off-road); query each leg individually
                    leg_dist_km = 0.0
                    leg_dur_min = 0
                    leg_roads: list[str] = []
                    leg_turns: list[str] = []
                    for idx in range(len(valid) - 1):
                        p_a, p_b = valid[idx][1], valid[idx + 1][1]
                        try:
                            leg_data = await self._router.find_routes(
                                [(p_a.latitude, p_a.longitude), (p_b.latitude, p_b.longitude)],
                                profile=self._profile,
                                alternatives=False,
                                steps=True,
                            )
                        except RetryableError:
                            leg_data = None
                        if leg_data and leg_data.get("routes"):
                            opts, r_sums, t_dirs = parse_route_options(leg_data["routes"])
                            leg_dist_km = round(leg_dist_km + opts[0].distance_km, 1)
                            leg_dur_min += opts[0].duration_minutes
                            leg_roads.extend(r_sums)
                            leg_turns.extend(t_dirs[:3])
                        else:
                            est_km = round(distance_km(p_a, p_b), 1)
                            est_min = max(1, round((est_km / CITY_SPEED_KMH) * 60))
                            leg_dist_km = round(leg_dist_km + est_km, 1)
                            leg_dur_min += est_min
                            leg_roads.append(f"{p_a.name} -> {p_b.name} (trail/off-road est.)")

                    total_dist_km = round(total_dist_km + leg_dist_km, 1)
                    total_drive_min += leg_dur_min
                    daily_routes.append(
                        DayRoute(
                            day=day.day,
                            total_distance_km=leg_dist_km,
                            total_duration_minutes=leg_dur_min,
                            optimized_order_applied=optimized_applied,
                            time_saved_minutes=saved_min,
                            stop_names=stop_names,
                            road_summaries=leg_roads,
                            turn_directions=leg_turns[:8],
                            live_map_url=live_url,
                        )
                    )

        parts: list[str] = []
        if origin_best is not None:
            parts.append(
                f"Transit from {state.request.origin} to {state.geo.name if state.geo else state.request.destination}: "
                f"{origin_best.distance_km} km (~{origin_best.duration_minutes} min via {origin_best.road_summary})."
            )
        if daily_routes:
            parts.append(
                f"Local sightseeing across {len(daily_routes)} day(s): "
                f"{total_dist_km} km total driving (~{total_drive_min} min)."
            )
        if total_saved_min > 0:
            parts.append(f"Route optimization saved {total_saved_min} min by reordering stops.")

        state.route_plan = TripRoutePlan(
            provider="OSRMRoute + OpenStreetMap",
            profile=self._profile,
            origin_to_destination=origin_best,
            origin_alternatives=origin_alts,
            origin_live_map_url=origin_url,
            daily_routes=daily_routes,
            total_trip_distance_km=total_dist_km,
            total_trip_driving_minutes=total_drive_min,
            total_time_saved_minutes=total_saved_min,
            summary=" ".join(parts) if parts else "Live route links generated.",
        )


MapsRouteAgent = RouteFinderAgent
