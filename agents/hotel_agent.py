"""
agents/hotel_agent.py
---------------------
Hotel Booking Agent – searches mock hotel data and uses the Groq LLM
to reason about the best accommodation for the traveler's requirements.

All results are clearly labelled as SIMULATED mock data.
No real hotel API calls are made.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import date
from pathlib import Path
from typing import Optional

from core.groq_client import chat_with_retry
from core.schemas import (
    HotelAgentInput,
    HotelAgentOutput,
    HotelOption,
)

logger = logging.getLogger(__name__)

DATA_FILE = Path(__file__).parent.parent / "data" / "hotels.json"

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
HOTEL_AGENT_SYSTEM_PROMPT = """You are the Hotel Booking Agent for an intelligent travel planning system.
Your sole job is to analyze a list of SIMULATED mock hotel options and recommend the single best one
based on the traveler's requirements (location, check-in/out dates, number of rooms, budget sensitivity).

You MUST:
1. Favor hotels with the best star-rating-to-price ratio unless a budget constraint is evident.
2. Prefer hotels with more amenities when prices are comparable.
3. Consider the number of rooms requested.
4. Output a brief, professional recommendation in 2-4 sentences.
5. Always note that all options are SIMULATED mock data.
6. Output ONLY valid JSON in the exact schema – no markdown fences, no extra text.

Output schema:
{
  "recommended_hotel_id": "<hotel_id string>",
  "reasoning": "<2-4 sentence explanation>"
}
"""


def _load_mock_hotels() -> list[dict]:
    with open(DATA_FILE, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _city_matches(city_codes: list[str], query: str) -> bool:
    """Check if a query string matches any city code or name fragment."""
    q = query.upper().strip()
    for code in city_codes:
        if q == code or q in code or code in q:
            return True
    return False


def _nights_between(check_in: str, check_out: str) -> int:
    """Return the number of nights between two ISO date strings."""
    try:
        d1 = date.fromisoformat(check_in)
        d2 = date.fromisoformat(check_out)
        delta = (d2 - d1).days
        return max(1, delta)
    except ValueError:
        return 1


def _build_hotel_option(record: dict, agent_input: HotelAgentInput) -> HotelOption:
    num_nights = _nights_between(agent_input.check_in, agent_input.check_out)
    total = round(record["price_per_night_usd"] * num_nights * agent_input.num_rooms, 2)

    return HotelOption(
        hotel_id=record["hotel_id"],
        name=record["name"],
        city=record["city"],
        star_rating=record["star_rating"],
        address=record["address"],
        check_in=agent_input.check_in,
        check_out=agent_input.check_out,
        num_nights=num_nights,
        num_rooms=agent_input.num_rooms,
        price_per_night_usd=record["price_per_night_usd"],
        total_price_usd=total,
        amenities=record.get("amenities", []),
        is_simulated=True,
        disclaimer="[SIMULATED] This is mock data, not real hotel availability.",
    )


def run_hotel_agent(agent_input: HotelAgentInput) -> HotelAgentOutput:
    """
    Main entry point for the Hotel Booking Agent.

    1. Loads mock hotel data.
    2. Filters by city.
    3. Calls Groq LLM to reason about the best option.
    4. Returns structured HotelAgentOutput.
    """
    logger.info(
        "[HotelAgent] Searching hotels in '%s' from %s to %s (%d rooms, %d guests)",
        agent_input.city,
        agent_input.check_in,
        agent_input.check_out,
        agent_input.num_rooms,
        agent_input.num_travelers,
    )

    try:
        all_hotels = _load_mock_hotels()
    except FileNotFoundError:
        return HotelAgentOutput(request=agent_input, error="Mock hotel data file not found.")

    matches = [
        h for h in all_hotels
        if _city_matches(h.get("city_codes", [h["city"].upper()]), agent_input.city)
    ]

    if not matches:
        return HotelAgentOutput(
            request=agent_input,
            options=[],
            reasoning=(
                f"[SIMULATED] No mock hotels found in '{agent_input.city}'. "
                "In a real system, hotel booking APIs would be queried."
            ),
            error=f"No simulated hotels found in city: {agent_input.city}.",
        )

    options = [_build_hotel_option(h, agent_input) for h in matches[:5]]

    options_summary = [
        {
            "hotel_id": o.hotel_id,
            "name": o.name,
            "city": o.city,
            "star_rating": o.star_rating,
            "check_in": o.check_in,
            "check_out": o.check_out,
            "num_nights": o.num_nights,
            "num_rooms": o.num_rooms,
            "price_per_night_usd": o.price_per_night_usd,
            "total_price_usd": o.total_price_usd,
            "amenities": o.amenities,
        }
        for o in options
    ]

    user_msg = (
        f"Hotel search request:\n"
        f"- City: {agent_input.city}\n"
        f"- Check-in: {agent_input.check_in}\n"
        f"- Check-out: {agent_input.check_out}\n"
        f"- Rooms: {agent_input.num_rooms}\n"
        f"- Travelers: {agent_input.num_travelers}\n\n"
        f"Available SIMULATED hotel options (JSON):\n"
        f"{json.dumps(options_summary, indent=2)}\n\n"
        "Please recommend the best option and return valid JSON only."
    )

    try:
        raw_response = chat_with_retry(
            messages=[
                {"role": "system", "content": HOTEL_AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.2,
            max_tokens=512,
        )
        clean = re.sub(r"```(?:json)?|```", "", raw_response).strip()
        llm_data = json.loads(clean)
        recommended_id = llm_data.get("recommended_hotel_id")
        reasoning = llm_data.get("reasoning", "")

        recommended = next((o for o in options if o.hotel_id == recommended_id), options[0])

    except Exception as exc:
        logger.warning("[HotelAgent] LLM parse error: %s. Using first option.", exc)
        recommended = options[0]
        reasoning = (
            "[SIMULATED] LLM recommendation unavailable; defaulting to first option. "
            "All options are mock data."
        )

    return HotelAgentOutput(
        request=agent_input,
        options=options,
        recommended_option=recommended,
        reasoning=reasoning,
    )
