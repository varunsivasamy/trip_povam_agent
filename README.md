# 🌍 Trip Planner Multi-Agent System

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Pydantic v2](https://img.shields.io/badge/Pydantic-v2.9+-E92063.svg?logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![Tests](https://img.shields.io/badge/tests-40%20passed-brightgreen.svg)]()
[![Architecture](https://img.shields.io/badge/Pattern-3--Agent%20State--Graph%20%7C%20HITL-orange.svg)]()

> **A real-time, stateful multi-agent trip planning engine.** Integrates live disaster & severe-weather feeds, OpenStreetMap POI discovery, OSRMRoute live road routing & fastest-route optimization, deterministic schedule criticism, human-in-the-loop booking confirmation, and local/cloud LLMs.

---

## 📖 Overview

Planning a trip with standard LLM prompts often leads to hallucinations: overlapping schedules, impossible travel times, invented attractions, ignored disasters, or premature bookings.

**Trip Planner** solves this with an orchestrated **3-Agent Consolidated State-Machine Architecture** (with full granular stage backward-compatibility). It separates natural-language reasoning from real-time geospatial/hazard APIs, uses live OSRM road duration matrices to help the Planner satisfy the Critic, presents live clickable OpenStreetMap routes before asking for confirmation, and enforces a mandatory **Human-in-the-Loop (HITL)** gate before any reservation is held.

---

## ✨ Key Features

### 1. 🗺️ Live Maps Integration & Fastest Route Finder (`RouteFinderAgent`)
* **Embedded Inside Planning & Validation**: Runs before and alongside the Planner inside [`PlanningValidationAgent`](app/agents/planning_validation.py) so itineraries satisfy road physics from the start.
* **Stop-Order Optimization**: Queries live **OSRMRoute** road duration matrices (`/api/v1/osrm/table/v1/driving/...`) to find the fastest stop sequence per day and passes exact `recommended_leg_travel` gaps (`driving_minutes + TRAVEL_OVERHEAD_MINUTES`) to the Planner.
* **Route Alternatives & Live Map Links**: Compares origin-to-destination highway alternatives (`alternatives=true`), extracts road summaries and turn-by-turn highlights (`steps=true`), reports minutes saved, and generates clickable **OpenStreetMap live directions URLs** (`openstreetmap.org/directions`).
* **Off-Road Resilience**: Automatically switches to pairwise leg routing (and trail/off-road estimates only for disconnected park/trail points) if a remote POI returns OSRM `422 NoNearbyRoad`.

### 2. 🌋 Multi-Source Real-Time Disaster & Safety Gate (`SafetyAgent`)
* Queries **4 live hazard sources in parallel** (no fake hazard fallbacks):
  - **USGS Earthquakes**: Seismic activity ($M \ge 5.0$ within radius).
  - **GDACS**: Cyclones, floods, volcanoes, and wildfires (with `204` empty-window handling and `Polygon`/`MultiPolygon` centroid support).
  - **NASA EONET v3**: Active global wildfires, severe storms, landslides, volcanoes, and ice hazards within 400 km.
  - **Open-Meteo Severe Weather**: Hourly scans for dangerous winds ($\ge 50\text{ km/h}$), torrential rain ($\ge 10\text{ mm/h}$), extreme heat/cold, and severe WMO codes.
* **Safety Gate**: Automatically halts downstream planning (`Stage.PRESENT` / `Stage.DONE`) when the risk recommendation is `"avoid"`.

### 3. 🛡️ Real-Road Critic & Internal Self-Repair (`CriticAgent`)
* **Zero LLM Self-Grading**: Validates every itinerary deterministically against real **OSRMRoute** driving durations (or Haversine fallback when unconfigured).
* Enforces `22:00` curfew, `600 min` daily busy limit, max stops per day (`4` full days, `2` arrival/departure edge days), zero duplicate places, and budget limits.
* Automatically computes the exact earliest valid start time in `fix_instructions` and triggers up to 2 repair rounds inside `PlanningValidationAgent`.

### 4. 🤝 Present-First Human-in-the-Loop (HITL) Booking (`ApprovalBookingAgent`)
* Generates and displays the **full formatted itinerary, safety report, weather forecast, and live OpenStreetMap links first**, then pauses in `Stage.NEEDS_INPUT`.
* Never commits a reservation until the traveler explicitly approves:
  - **Via CLI / Chat**: *"Yes, confirm"* / *"No, don't book"*.
  - **Via REST API**: `POST /trips/{trip_id}/confirm-booking` with `{"confirm": true}`.
* Uses [`SandboxBookingProvider`](app/adapters.py) by default so no real money is ever moved during testing.

### 5. 📊 Built-In LLM Evaluation Framework
* Automated scoring via `GET /trips/{trip_id}/evaluate`:
  - **Constraint Satisfaction**, **Interest Coverage**, **Safety Adherence**, **Coherence**, and optional **LLM-as-a-Judge** (Accuracy, Coherence, Relevance, Fluency, Safety).

---

## 🏛️ System Architecture

The central [`Orchestrator`](app/orchestrator.py) drives **3 Consolidated Higher-Order Agents** over shared `TripState` memory (while preserving granular stage handlers for step-by-step execution):

```mermaid
flowchart TD
    User([Traveler / CLI / REST API]) <--> Orch[Central Orchestrator Stage Machine]

    subgraph A1 ["1. DiscoveryAgent"]
        Intake[IntakeAgent - LLM] --> Locate[LocateAgent - OSRMRoute / Open-Meteo]
        Locate --> Safety[SafetyAgent - USGS, GDACS, NASA EONET, Open-Meteo Severe]
        Locate --> Weather[WeatherAgent - Open-Meteo Forecast]
        Safety & Weather --> Gate{Safety Gate}
        Gate -- Safe / Moderate --> Places[PlacesAgent - OSM Nominatim / Google Places]
    end

    subgraph A2 ["2. PlanningValidationAgent"]
        RF1[RouteFinder - OSRM Duration Matrix & Fastest Order] --> Planner[ItineraryAgent - LLM]
        Planner --> Critic[CriticAgent - OSRM Real-Road Validator]
        Critic -- Issues Found --> Planner
        Critic -- Validated --> RF2[RouteFinder - Alternatives, Turns & OSM Live Map URLs]
    end

    subgraph A3 ["3. ApprovalBookingAgent"]
        Present[PresenterAgent - Plan + Weather + Safety + Live Maps] --> HITL{Human Approval Gate}
        HITL -- Awaiting Confirmation --> User
        HITL -- Approved --> Booker[BookingAgent - Sandbox Ledger]
    end

    Orch --> A1
    Gate -- High Risk: Avoid --> Present
    A1 --> A2
    A2 --> A3
```

### Consolidated & Specialist Agents

| Consolidated Agent | Internal Specialist Agents | File |
|---|---|---|
| **1. Discovery Agent** | `IntakeAgent`, `LocateAgent`, `SafetyAgent`, `WeatherAgent`, `PlacesAgent` | [`app/agents/discovery.py`](app/agents/discovery.py) |
| **2. Planning & Validation Agent** | `RouteFinderAgent`, `ItineraryAgent`, `CriticAgent` | [`app/agents/planning_validation.py`](app/agents/planning_validation.py) |
| **3. Approval & Booking Agent** | `PresenterAgent`, Human Approval Gate, `BookingAgent` | [`app/agents/approval_booking.py`](app/agents/approval_booking.py) |

> **Real-Time Integrations (Zero Fake Fallbacks)**:
> * **LLM**: Local **Ollama** (`gemma3:4b`) or **Google Gemini** (`gemini-2.0-flash`)
> * **Geocoding & Road Routing / Matrices**: **OSRMRoute** (`osrmroute.com`) + **OpenStreetMap** live map links (+ Open-Meteo geocoding fallback)
> * **Places Discovery**: **OpenStreetMap Nominatim** (bounded real-time POIs) or optional **Google Places API**
> * **Weather**: **Open-Meteo Forecast API**
> * **Disasters & Hazards**: **USGS Earthquakes**, **GDACS**, **NASA EONET v3**, **Open-Meteo Severe Weather**

---

## 📂 Project Structure

```text
trip_planner/
├── app/
│   ├── agents/
│   │   ├── discovery.py           # Agent 1: Intake + Locate + Safety + Weather + Places
│   │   ├── planning_validation.py # Agent 2: RouteFinder + Planner + Critic self-repair loop
│   │   ├── approval_booking.py    # Agent 3: Presenter + Human Approval Gate + Booking
│   │   ├── route_finder.py        # Live OSRM maps, route alternatives, TSP ordering & OSM URLs
│   │   ├── base.py                # Agent & Clock protocols
│   │   ├── intake.py              # Request parsing & date validation
│   │   ├── locate.py              # Geocoding agent
│   │   ├── safety.py              # Multi-source real-time disaster & hazard advisor
│   │   ├── weather.py             # Daily forecast retrieval
│   │   ├── places.py              # Bounded POI search
│   │   ├── scoring.py             # Bayesian place scoring
│   │   ├── itinerary.py           # Route-aware day-by-day schedule builder
│   │   ├── validator.py           # Validation helper
│   │   ├── critic.py              # OSRM-backed arithmetic schedule critic
│   │   ├── repair.py              # Focused itinerary repair helper
│   │   ├── booking.py             # Deterministic reservation ledger
│   │   └── presenter.py           # Grounded Markdown summary generator
│   ├── adapters.py                # Real-time API adapters (OSRMRoute, OSM, Open-Meteo, USGS, GDACS, NASA EONET)
│   ├── bootstrap.py               # Composition root & dependency wiring
│   ├── config.py                  # .env & environment configuration
│   ├── docs.py                    # Travel guidelines & rubric knowledge base
│   ├── errors.py                  # NeedsInput, RetryableError
│   ├── evaluation.py              # Automated metrics & LLM-as-a-Judge
│   ├── http.py                    # Async HTTP JSON helper
│   ├── llm.py                     # Ollama & Gemini backends with structured JSON self-repair
│   ├── main.py                    # FastAPI REST application
│   ├── models.py                  # Pydantic v2 schemas, TripRoutePlan, & TripState
│   ├── orchestrator.py            # State machine & consolidated pipeline runner
│   ├── planning.py                # Haversine, Bayesian scoring, clustering, feasibility rules
│   ├── ports.py                   # Protocol interfaces (Geocoder, MapsRouteProvider, HazardSource, etc.)
│   └── prompts.py                 # Grounded system prompts
├── tests/
│   ├── fakes.py                   # Scripted LLM & service test doubles
│   ├── test_api.py                # FastAPI endpoint tests
│   ├── test_core_parts.py         # Core architecture & stage-machine tests
│   ├── test_docs.py               # DocsProvider tests
│   ├── test_evaluation.py         # Evaluation metric tests
│   ├── test_orchestrator.py       # Orchestrator, safety gate & HITL tests
│   ├── test_planning.py           # Spatial & feasibility tests
│   └── test_route_finder.py       # Fastest route, TSP optimization & 3-agent loop tests
├── run_cli.py                     # Interactive real-time terminal CLI
├── pytest.ini                     # Pytest configuration
├── requirements.txt               # Python dependencies
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites
* **Python 3.12+**
* **[Ollama](https://ollama.ai)** running locally with a 3–4 GB model such as `gemma3:4b` (`ollama pull gemma3:4b`) — or a `GEMINI_API_KEY`
* **OSRMRoute API Key** from [osrmroute.com](https://osrmroute.com) for live road routing, route alternatives, and geocoding

### 1. Installation

```bash
git clone https://github.com/varunsivasamy/trip_povam_agent.git
cd trip_povam_agent

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Environment Configuration

Create a `.env` file in the project root (do not commit `.env` to Git):

```env
# Local LLM (Ollama)
LLM_PROVIDER=ollama
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=gemma3:4b
HTTP_TIMEOUT_S=120

# OSRMRoute (Geocoding + Live Road Routing & Route Finder)
OSRMROUTE_API_KEY=your_osrmroute_api_key
OSRMROUTE_BASE_URL=https://osrmroute.com

# Optional: Google Places API (if omitted, real-time OpenStreetMap Nominatim is used)
# GOOGLE_PLACES_API_KEY=your_google_places_api_key

# Optional: Gemini API (if using LLM_PROVIDER=gemini)
# GEMINI_API_KEY=your_gemini_api_key
```

### 3. Running the Interactive CLI

```bash
python run_cli.py
```

Example prompts:
* `Plan a 3-day trip to Munnar from Coimbatore starting 2026-12-05`
* `Plan a 2-day trip to Goa from Mumbai starting 2026-12-06, book it`

### 4. Running the FastAPI Server

```bash
uvicorn app.main:app --reload --port 8000
```

API Documentation is available at:
* Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)
* ReDoc: [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## 📡 API Reference

### 1. Create a Trip
```http
POST /trips
Content-Type: application/json

{
  "message": "Plan a 2-day trip to Munnar from Coimbatore starting 2026-12-10 with tea garden visits and book it"
}
```

### 2. Follow-Up Message / Chat Confirmation
```http
POST /trips/{trip_id}/messages
Content-Type: application/json

{
  "message": "Yes, please go ahead and confirm the booking"
}
```

### 3. Human-in-the-Loop Booking Confirmation
```http
POST /trips/{trip_id}/confirm-booking
Content-Type: application/json

{
  "confirm": true
}
```

### 4. Fetch Trip State (Includes `route_plan`, `safety`, `weather`, `itinerary`, `reservations`)
```http
GET /trips/{trip_id}
```

### 5. Evaluate Trip Quality
```http
GET /trips/{trip_id}/evaluate
```

---

## 🧪 Testing

Run the full unit and integration test suite:

```bash
python -m pytest tests/ -v --tb=short
```

Output:
```text
======================== 40 passed, 1 warning in 5.43s ========================
```

---

## 📄 License

Distributed under the MIT License. Feel free to fork, customize, and extend!
