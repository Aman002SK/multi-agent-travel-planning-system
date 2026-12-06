# ✈️ Multi-Agent Travel Planner

> **Built with IBM Bob** | Powered by **Groq LLM** | Orchestrated by **LangGraph**

An intelligent travel planning system featuring three specialized AI agents (Flight, Hotel, Car) that collaborate to build a coordinated, budget-aware itinerary. Built with FastAPI, Streamlit, and Python.

---

## ⚠️ Important Disclaimer

**All travel options in this application are SIMULATED MOCK DATA.**

- No real airline, hotel, or car rental APIs are connected.
- No real bookings are made at any point.
- No payments are processed under any circumstances.
- Real booking integrations would require paid third-party APIs (Amadeus, Booking.com, etc.).
- The "simulated booking" feature generates a mock reference number only.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────┐
│              Streamlit UI  (ui/)                │
│         Multi-step wizard: input→review         │
│              →approve→confirm                   │
└──────────────────┬──────────────────────────────┘
                   │ HTTP (direct or via API)
┌──────────────────▼──────────────────────────────┐
│           FastAPI Backend  (api/)               │
│    POST /plan  POST /approve  GET /plan/{id}    │
└──────────────────┬──────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────┐
│       LangGraph StateGraph  (workflow/)         │
│  collect → flight → hotel → car → validate      │
│           → await_approval → simulate_booking   │
└──────┬──────────┬──────────┬────────────────────┘
       │          │          │
┌──────▼──┐  ┌───▼────┐  ┌──▼─────┐
│ Flight  │  │ Hotel  │  │  Car   │
│ Agent   │  │ Agent  │  │ Agent  │
│(agents/)│  │(agents)│  │(agents)│
└──────┬──┘  └───┬────┘  └──┬─────┘
       └──────────┴──────────┘
                   │
       ┌───────────▼───────────┐
       │  Groq LLM via groq SDK│
       │  (core/groq_client.py)│
       │  with retry on 429    │
       └───────────────────────┘
```

### Three Specialized Agents

| Agent | Role | System Prompt Focus |
|-------|------|---------------------|
| ✈️ **Flight Agent** | Finds & recommends flights | Price-to-value, timing, cabin class |
| 🏨 **Hotel Agent** | Finds & recommends hotels | Star rating, amenities, location |
| 🚗 **Car Agent** | Finds & recommends car rentals | Category, group size, features |

Each agent has:
- A **distinct system prompt** encoding its expertise
- Structured **Pydantic input/output schemas**
- Graceful **fallback** when LLM returns malformed output
- Clear `[SIMULATED]` labels on all results

---

## 📁 Project Structure

```
Multi-Agent-Travel-Planner/
├── agents/
│   ├── flight_agent.py      # Flight Booking Agent
│   ├── hotel_agent.py       # Hotel Booking Agent
│   └── car_agent.py         # Car Rental Agent
├── core/
│   ├── config.py            # Env + Groq model validation
│   ├── groq_client.py       # Shared Groq client + retry
│   └── schemas.py           # Pydantic schemas (all)
├── data/
│   ├── flights.json         # 12 mock flight records
│   ├── hotels.json          # 13 mock hotel records
│   └── cars.json            # 14 mock car rental records
├── workflow/
│   ├── graph.py             # LangGraph StateGraph
│   └── validators.py        # Deterministic date/budget checks
├── api/
│   └── main.py              # FastAPI backend
├── ui/
│   └── streamlit_app.py     # Streamlit frontend
├── tests/
│   ├── test_agents.py       # Agent unit tests
│   ├── test_workflow.py     # Workflow + validator tests
│   └── test_api.py          # API integration tests
├── .env.example
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Prerequisites

- Python 3.11+
- A free [Groq API key](https://console.groq.com/) (no credit card required)

### 2. Clone & Install

```bash
git clone https://github.com/your-org/multi-agent-travel-planner.git
cd multi-agent-travel-planner
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment

```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

```env
GROQ_API_KEY=gsk_your_actual_key_here
GROQ_MODEL=llama-3.3-70b-versatile
```

### 4. Run the Streamlit UI (recommended)

```bash
streamlit run ui/streamlit_app.py
```

Open http://localhost:8501 in your browser.

### 5. Run the FastAPI Backend (optional, for API access)

```bash
# From the project root:
python -m uvicorn api.main:app --reload --port 8000
```

API docs: http://localhost:8000/docs

---

## 🤖 LangGraph Workflow

The orchestration uses a `StateGraph` with seven nodes executed sequentially:

```
collect_requirements
        ↓
  run_flight_agent          (invokes FlightAgent → Groq LLM)
        ↓
  run_hotel_agent           (invokes HotelAgent → Groq LLM)
        ↓
  run_car_agent             (invokes CarAgent → Groq LLM, conditional)
        ↓
   validate_plan            (pure Python: dates, timing, budget)
        ↓
  await_approval            (gate: requires explicit user action)
        ↓ (if approved)
 simulate_booking           (generates mock booking reference)
        ↓
       END
```

**No booking is ever simulated without reaching the `await_approval` node and the user explicitly setting `approved=True`.**

---

## 🔑 API Reference

### `GET /health`
Liveness probe.
```json
{ "status": "ok", "model": "llama-3.3-70b-versatile", "api_key_configured": true }
```

### `GET /models`
Lists Groq available models. Requires valid `GROQ_API_KEY`.

### `POST /plan`
Run the planning workflow. Returns a draft itinerary + `plan_id`.

**Request body:** `TravelRequest` schema  
**Response:** `PlanResponse` with `plan_id`, `plan`, `message`

### `POST /approve`
Approve or reject a plan.

**Request body:**
```json
{ "plan_id": "uuid", "approved": true, "user_notes": "optional" }
```

### `GET /plan/{plan_id}`
Retrieve a stored plan by ID.

---

## 🧪 Running Tests

```bash
# From the project root
pytest tests/ -v
```

Tests mock all Groq API calls – no API key needed to run tests.

```
tests/test_agents.py      – 10 tests (Flight, Hotel, Car agents)
tests/test_workflow.py    – 7 tests  (validators + full graph)
tests/test_api.py         – 8 tests  (FastAPI endpoints)
```

---

## 🔧 Configuration

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | *(required)* | Your Groq Cloud API key |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Model to use; validated against Groq API at startup |
| `API_HOST` | `0.0.0.0` | FastAPI bind address |
| `API_PORT` | `8000` | FastAPI port |
| `MAX_RETRIES` | `3` | LLM retry attempts on rate limit / 5xx |
| `RETRY_DELAY_SECONDS` | `2.0` | Base delay between retries (exponential backoff) |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

### Supported Groq Free-Tier Models

| Model ID | Notes |
|---|---|
| `llama-3.3-70b-versatile` | **Recommended default** |
| `llama-3.1-8b-instant` | Faster, lower latency |
| `llama3-8b-8192` | 8K context |
| `llama3-70b-8192` | 70B, 8K context |
| `mixtral-8x7b-32768` | 32K context |
| `gemma2-9b-it` | Google Gemma 2 |

---

## 📊 Mock Data Coverage

| Dataset | Records | Routes/Cities |
|---|---|---|
| Flights | 12 | JFK↔LAX, JFK↔LHR, ORD↔MIA, SFO↔SEA |
| Hotels | 13 | LA, NYC, London, Chicago, Miami, Seattle, SF |
| Cars | 14 | LA, NYC, London, Chicago, Miami, Seattle, SF |

To add more mock data, edit the JSON files in `data/`. The agents use fuzzy city/IATA matching.

---

## 🔒 Security

- API keys are **never hardcoded** anywhere in the source
- All secrets must be in `.env` (which is gitignored)
- No booking is processed without **explicit user approval**
- All mock results carry `[SIMULATED]` labels and disclaimers
- The `.env.example` file contains only placeholder values

---

## 🛠️ Development with IBM Bob

This project was developed using **IBM Bob** as the AI coding assistant:
- Architecture design and project scaffolding
- Pydantic schema design
- LangGraph StateGraph construction
- Agent system prompt engineering
- Error handling and retry logic
- Unit test generation

IBM Bob is used as a **development tool only** and is not a runtime dependency.

---

## 📄 License

MIT – see [LICENSE](LICENSE) for details.

---

## 🤝 Contributing

1. Fork the repo
2. Create a feature branch: `git checkout -b feature/my-improvement`
3. Install dev deps: `pip install -r requirements.txt`
4. Run tests: `pytest tests/ -v`
5. Open a PR with a description of the change

---

*⚠️ Reminder: This is a demonstration project. All travel data is simulated. No real bookings are made.*
