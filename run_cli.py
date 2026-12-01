"""
Trip Planner — Real-Time CLI
=============================
Run:
    python run_cli.py

All external integrations are real-time (zero fake data):
  - Ollama (gemma3:4b)       -> AI reasoning (intake, safety advisor, itinerary, presenter)
  - OSRMRoute                -> real-time geocoding & road routing travel times
  - OpenStreetMap Nominatim  -> real-time attractions & restaurants (or Google Places if configured)
  - OpenMeteo                -> real-time weather forecast (+ geocoding fallback)
  - USGS + GDACS             -> real-time earthquake & natural hazard alerts
  - Sandbox Booking          -> records reservations locally without moving real money
"""

import asyncio
import sys
from datetime import date

import httpx

from app.bootstrap import build_orchestrator
from app.config import Settings
from app.models import Stage, TripState


def show(state: TripState) -> None:
    sep = "=" * 62
    print(f"\n{sep}")
    print(f"  STAGE : {state.stage.upper()}")
    print(sep)

    if state.error:
        print(f"\n❌  ERROR: {state.error}")

    if state.question:
        print(f"\n❓  {state.question}")

    if state.warnings:
        print("\n⚠️   Warnings:")
        for w in state.warnings:
            print(f"    • {w}")

    if state.safety:
        icon = "🔴" if state.safety.level == "high" else "🟡" if state.safety.level == "moderate" else "🟢"
        print(f"\n{icon}  Safety — {state.safety.level.upper()} ({state.safety.recommendation})")
        print(f"    {state.safety.summary}")
        for p in state.safety.precautions:
            print(f"    • {p}")

    if state.geo:
        print(
            f"\n📍  {state.geo.name}, {state.geo.country}  "
            f"({state.geo.latitude:.4f}°, {state.geo.longitude:.4f}°)"
        )

    if state.weather:
        print(f"\n🌤️   Weather ({len(state.weather)} days):")
        for w in state.weather:
            lo = f"{w.temp_min}°C" if w.temp_min is not None else "?"
            hi = f"{w.temp_max}°C" if w.temp_max is not None else "?"
            rain = f"  💧{w.precip_probability}%" if w.precip_probability else ""
            print(f"    {w.date}  {w.summary:20s}  {lo} – {hi}{rain}")

    if state.itinerary:
        place_map = {p.id: p for p in state.places}
        print(f"\n📅  Itinerary — {len(state.itinerary.days)} day(s):")
        for day in state.itinerary.days:
            print(f"\n    ── Day {day.day}: {day.theme} ──")
            for stop in day.stops:
                p = place_map.get(stop.place_id)
                name = p.name if p else stop.place_id
                stars = f" ★{p.rating} ({p.review_count} reviews)" if p else ""
                print(f"    {stop.start_time}  {name}{stars}  [{stop.duration_minutes} min]")
                if stop.note:
                    print(f"               {stop.note}")

    if state.route_plan:
        rp = state.route_plan
        print(f"\n🗺️  Live Maps & Fastest Routes ({rp.provider}):")
        if rp.origin_to_destination:
            o2d = rp.origin_to_destination
            print(
                f"    🚗 Transit ({rp.profile}): {o2d.distance_km} km, ~{o2d.duration_minutes} min "
                f"via {o2d.road_summary} [FASTEST]"
            )
            for alt in rp.origin_alternatives[1:]:
                print(
                    f"       • {alt.label}: {alt.distance_km} km, ~{alt.duration_minutes} min "
                    f"via {alt.road_summary}"
                )
            if rp.origin_live_map_url:
                print(f"       🔗 Live Map: {rp.origin_live_map_url}")
        for dr in rp.daily_routes:
            saved_txt = f"  ⚡ Saved {dr.time_saved_minutes} min via optimized order!" if dr.optimized_order_applied else ""
            roads = ", ".join(dict.fromkeys(dr.road_summaries)) if dr.road_summaries else "Local route"
            print(
                f"    Day {dr.day}: {dr.total_distance_km} km, ~{dr.total_duration_minutes} min "
                f"({roads}){saved_txt}"
            )
            if dr.live_map_url:
                print(f"       🔗 Live Map: {dr.live_map_url}")
        if rp.summary:
            print(f"    Summary: {rp.summary}")

    if state.reservations:
        print(f"\n🎫  Reservations ({len(state.reservations)}):")
        for r in state.reservations:
            print(
                f"    [{r.reference}]  {r.item.kind.upper():10s}  "
                f"{r.item.description}  —  {r.item.travel_date}"
            )

    if state.reply:
        print("\n📝  Summary:\n")
        print(state.reply)

    print(f"\n{sep}\n")


async def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    settings = Settings.from_env()

    llm_desc = (
        f"Gemini ({settings.gemini_model})"
        if settings.llm_provider == "gemini" and settings.gemini_api_key
        else f"Ollama ({settings.ollama_model} @ {settings.ollama_url})"
    )
    places_desc = (
        "Google Places API"
        if settings.google_places_key
        else "OpenStreetMap Nominatim (real-time POIs)"
    )
    geo_desc = (
        "OSRMRoute + Open-Meteo fallback"
        if settings.osrmroute_api_key
        else "Open-Meteo Geocoding"
    )
    route_desc = (
        "OSRMRoute live maps + fastest route finder"
        if settings.osrmroute_api_key
        else "Haversine estimate"
    )

    print("\n🌍  Trip Planner  —  Real-Time Multi-Agent CLI")
    print("─" * 62)
    print(f"  AI Model  : {llm_desc}")
    print(f"  Geocoding : {geo_desc}")
    print(f"  Routing   : {route_desc}")
    print(f"  Places    : {places_desc}")
    print("  Weather   : Open-Meteo (real-time)")
    print("  Safety    : USGS Earthquakes + GDACS (real-time)")
    print("  Booking   : Sandbox (no real payments)")

    async with httpx.AsyncClient(timeout=settings.http_timeout_s) as http:
        orchestrator = build_orchestrator(settings, http, date.today)
        print("─" * 62)
        print("Example requests:")
        print("  Plan a 3-day trip to Munnar from Coimbatore starting 2026-12-05")
        print("  Plan a 2-day trip to Goa from Mumbai starting 2026-12-06, book it")
        print("  Plan a 4-day trip to Paris starting 2026-12-10")
        print("─" * 62)
        print("Commands:  'new' = fresh trip   'quit' = exit\n")

        state: TripState | None = None

        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break

            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit", "q"):
                print("Bye!")
                break
            if user_input.lower() == "new":
                state = None
                print("Starting fresh.\n")
                continue

            if state is None:
                state = TripState()

            print("\n⏳  Running agents...\n")
            state.add_user_message(user_input)
            if state.stage == Stage.INTAKE:
                state.stage = Stage.DISCOVERY

            try:
                state = await orchestrator.run(state)
            except Exception as exc:
                print(f"\n❌  Unexpected error: {exc}")
                import traceback
                traceback.print_exc()
                state = None
                continue

            show(state)

            if state.stage == "done":
                print("✅  Trip complete!  Type a new request or 'new' to start over.\n")
                state = None
            elif state.stage == "failed":
                print("❌  Failed. Type a new request to try again.\n")
                state = None


if __name__ == "__main__":
    asyncio.run(main())
