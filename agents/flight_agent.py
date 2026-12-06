"""
agents/flight_agent.py
----------------------
Flight Booking Agent – searches mock flight data and uses the Groq LLM
to reason about the best option for the traveler's requirements.

All results are clearly labelled as SIMULATED mock data.
No real airline API calls are made.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from core.groq_client import chat_with_retry
from core.schemas import (
    CabinClass,
    FlightAgentInput,
    FlightAgentOutput,
    FlightOption,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Mock dataset path
# ---------------------------------------------------------------------------
DATA_FILE = Path(__file__).parent.parent / "data" / "flights.json"

# ---------------------------------------------------------------------------
# System prompt – gives the agent its identity and reasoning framework
# ---------------------------------------------------------------------------
FLIGHT_AGENT_SYSTEM_PROMPT = """You are the Flight Booking Agent for an intelligent travel planning system.
Your sole job is to analyze a list of SIMULATED mock flight options and recommend the single best one
based on the traveler's requirements (price, timing, cabin class, number of travelers).

You MUST:
1. Consider price-to-value ratio.
2. Prefer earlier departure times unless the user explicitly prefers otherwise.
3. Respect the requested cabin class; only suggest an upgrade if it offers substantially better value.
4. Output a brief, professional recommendation explaining your choice in 2-4 sentences.
5. Always remind the user that all options are SIMULATED mock data.
6. Output ONLY valid JSON in the exact schema provided – no markdown fences, no extra text.

Output schema:
{
  "recommended_flight_id": "<flight_id string>",
  "reasoning": "<2-4 sentence explanation>"
}
"""


def _load_mock_flights() -> list[dict]:
    """Load mock flight records from JSON."""
    with open(DATA_FILE, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _match_flights(
    flights: list[dict],
    origin: str,
    destination: str,
    cabin_class: CabinClass,
) -> list[dict]:
    """
    Return flights matching origin → destination and cabin class.
    Uses case-insensitive partial matching so e.g. 'Los Angeles' matches 'LAX'.
    """
    origin_upper = origin.upper().strip()
    dest_upper = destination.upper().strip()
    cabin = cabin_class.value

    matches = []
    for f in flights:
        f_origin = f["origin"].upper()
        f_dest = f["destination"].upper()
        f_cabin = f["cabin_class"]

        # Match origin/destination by IATA code or city name fragment
        origin_ok = (
            f_origin == origin_upper
            or origin_upper in f_origin
            or f_origin in origin_upper
        )
        dest_ok = (
            f_dest == dest_upper
            or dest_upper in f_dest
            or f_dest in dest_upper
        )
        # Upgrade economy→premium_economy→business if requested class not found
        cabin_ok = f_cabin == cabin

        if origin_ok and dest_ok and cabin_ok:
            matches.append(f)

    # Fallback: ignore cabin class if no matches
    if not matches:
        for f in flights:
            f_origin = f["origin"].upper()
            f_dest = f["destination"].upper()
            origin_ok = (
                f_origin == origin_upper
                or origin_upper in f_origin
                or f_origin in origin_upper
            )
            dest_ok = (
                f_dest == dest_upper
                or dest_upper in f_dest
                or f_dest in dest_upper
            )
            if origin_ok and dest_ok:
                matches.append(f)

    return matches


def _build_flight_option(
    record: dict,
    departure_date: str,
    num_travelers: int,
    cabin_class: CabinClass,
) -> FlightOption:
    """Construct a FlightOption from a mock record and request parameters."""
    base_price = record["base_price_usd"]
    total = round(base_price * num_travelers, 2)

    dep_dt = f"{departure_date}T{record['departure_time']}:00"
    arr_time = record["arrival_time"]

    # Simple arrival date logic – add a day if arrival is earlier than departure (overnight)
    dep_hour = int(record["departure_time"].split(":")[0])
    arr_hour = int(arr_time.split(":")[0])
    duration_h = record["duration_minutes"] // 60
    expected_arr_hour = (dep_hour + duration_h) % 24
    overnight = expected_arr_hour < dep_hour and duration_h > 2

    if overnight:
        arr_date = (
            datetime.fromisoformat(departure_date) + timedelta(days=1)
        ).strftime("%Y-%m-%d")
    else:
        arr_date = departure_date

    arr_dt = f"{arr_date}T{arr_time}:00"

    return FlightOption(
        flight_id=record["flight_id"],
        airline=record["airline"],
        flight_number=record["flight_number"],
        origin=record["origin"],
        destination=record["destination"],
        departure_datetime=dep_dt,
        arrival_datetime=arr_dt,
        duration_minutes=record["duration_minutes"],
        cabin_class=CabinClass(record["cabin_class"]),
        price_per_person_usd=base_price,
        total_price_usd=total,
        seats_available=record["seats_available"],
        is_simulated=True,
        disclaimer="[SIMULATED] This is mock data, not real airline availability.",
    )


def run_flight_agent(agent_input: FlightAgentInput) -> FlightAgentOutput:
    """
    Main entry point for the Flight Booking Agent.

    1. Loads mock flight data.
    2. Filters by route and cabin class.
    3. Calls the Groq LLM to reason about the best option.
    4. Returns structured FlightAgentOutput.
    """
    logger.info(
        "[FlightAgent] Searching %s → %s on %s (%s, %d pax)",
        agent_input.origin,
        agent_input.destination,
        agent_input.departure_date,
        agent_input.cabin_class.value,
        agent_input.num_travelers,
    )

    try:
        all_flights = _load_mock_flights()
    except FileNotFoundError:
        return FlightAgentOutput(
            request=agent_input,
            error="Mock flight data file not found.",
        )

    matches = _match_flights(
        all_flights,
        agent_input.origin,
        agent_input.destination,
        agent_input.cabin_class,
    )

    if not matches:
        return FlightAgentOutput(
            request=agent_input,
            options=[],
            reasoning=(
                f"[SIMULATED] No mock flights found for route "
                f"{agent_input.origin} → {agent_input.destination}. "
                "In a real system, live airline APIs would be queried."
            ),
            error=f"No simulated flights found for {agent_input.origin} → {agent_input.destination}.",
        )

    # Limit to max 5 options for the prompt to stay concise
    options = [
        _build_flight_option(
            r, agent_input.departure_date, agent_input.num_travelers, agent_input.cabin_class
        )
        for r in matches[:5]
    ]

    # Build a compact options summary for the LLM
    options_summary = [
        {
            "flight_id": o.flight_id,
            "airline": o.airline,
            "flight_number": o.flight_number,
            "departure": o.departure_datetime,
            "arrival": o.arrival_datetime,
            "duration_minutes": o.duration_minutes,
            "cabin_class": o.cabin_class.value,
            "price_per_person_usd": o.price_per_person_usd,
            "total_price_usd": o.total_price_usd,
            "seats_available": o.seats_available,
        }
        for o in options
    ]

    user_msg = (
        f"Travel request:\n"
        f"- Route: {agent_input.origin} → {agent_input.destination}\n"
        f"- Date: {agent_input.departure_date}\n"
        f"- Travelers: {agent_input.num_travelers}\n"
        f"- Cabin class: {agent_input.cabin_class.value}\n\n"
        f"Available SIMULATED flight options (JSON):\n"
        f"{json.dumps(options_summary, indent=2)}\n\n"
        "Please recommend the best option and return valid JSON only."
    )

    try:
        raw_response = chat_with_retry(
            messages=[
                {"role": "system", "content": FLIGHT_AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.2,
            max_tokens=512,
        )

        # Strip any accidental markdown fences
        clean = re.sub(r"```(?:json)?|```", "", raw_response).strip()
        llm_data = json.loads(clean)
        recommended_id = llm_data.get("recommended_flight_id")
        reasoning = llm_data.get("reasoning", "")

        recommended = next((o for o in options if o.flight_id == recommended_id), options[0])

    except (json.JSONDecodeError, KeyError, Exception) as exc:
        logger.warning("[FlightAgent] LLM parse error: %s. Using first option.", exc)
        recommended = options[0]
        reasoning = (
            "[SIMULATED] LLM recommendation unavailable; defaulting to first option. "
            "All options are mock data."
        )

    return FlightAgentOutput(
        request=agent_input,
        options=options,
        recommended_option=recommended,
        reasoning=reasoning,
    )
