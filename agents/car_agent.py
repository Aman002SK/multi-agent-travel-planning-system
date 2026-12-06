"""
agents/car_agent.py
-------------------
Car Rental Agent – searches mock car rental data and uses the Groq LLM
to reason about the best vehicle for the traveler's requirements.

All results are clearly labelled as SIMULATED mock data.
No real car rental API calls are made.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import date
from pathlib import Path

from core.groq_client import chat_with_retry
from core.schemas import (
    CarAgentInput,
    CarAgentOutput,
    CarCategory,
    CarOption,
)

logger = logging.getLogger(__name__)

DATA_FILE = Path(__file__).parent.parent / "data" / "cars.json"

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
CAR_AGENT_SYSTEM_PROMPT = """You are the Car Rental Agent for an intelligent travel planning system.
Your sole job is to analyze a list of SIMULATED mock car rental options and recommend the single best one
based on the traveler's requirements (category, group size, trip duration, value for money).

You MUST:
1. Match the requested vehicle category; consider upgrades only when the price difference is minimal.
2. Favor vehicles with more relevant features (GPS, A/C, adequate passenger capacity).
3. Consider group size – suggest a van or SUV for 5+ travelers.
4. Output a brief, professional recommendation in 2-4 sentences.
5. Always note that all options are SIMULATED mock data.
6. Output ONLY valid JSON in the exact schema – no markdown fences, no extra text.

Output schema:
{
  "recommended_car_id": "<car_id string>",
  "reasoning": "<2-4 sentence explanation>"
}
"""


def _load_mock_cars() -> list[dict]:
    with open(DATA_FILE, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _city_matches(city_codes: list[str], query: str) -> bool:
    q = query.upper().strip()
    for code in city_codes:
        if q == code or q in code or code in q:
            return True
    return False


def _rental_days(pickup_date: str, dropoff_date: str) -> int:
    try:
        d1 = date.fromisoformat(pickup_date)
        d2 = date.fromisoformat(dropoff_date)
        delta = (d2 - d1).days
        return max(1, delta)
    except ValueError:
        return 1


def _build_car_option(record: dict, agent_input: CarAgentInput) -> CarOption:
    num_days = _rental_days(agent_input.pickup_date, agent_input.dropoff_date)
    total = round(record["price_per_day_usd"] * num_days, 2)

    return CarOption(
        car_id=record["car_id"],
        provider=record["provider"],
        model=record["model"],
        category=CarCategory(record["category"]),
        pickup_location=record["city"],
        dropoff_location=record["city"],
        pickup_date=agent_input.pickup_date,
        dropoff_date=agent_input.dropoff_date,
        num_days=num_days,
        price_per_day_usd=record["price_per_day_usd"],
        total_price_usd=total,
        features=record.get("features", []),
        is_simulated=True,
        disclaimer="[SIMULATED] This is mock data, not real car rental availability.",
    )


def run_car_agent(agent_input: CarAgentInput) -> CarAgentOutput:
    """
    Main entry point for the Car Rental Agent.

    1. Loads mock car data.
    2. Filters by city and category.
    3. Calls Groq LLM to reason about the best option.
    4. Returns structured CarAgentOutput.
    """
    logger.info(
        "[CarAgent] Searching cars in '%s' from %s to %s (category=%s, %d travelers)",
        agent_input.city,
        agent_input.pickup_date,
        agent_input.dropoff_date,
        agent_input.category.value,
        agent_input.num_travelers,
    )

    try:
        all_cars = _load_mock_cars()
    except FileNotFoundError:
        return CarAgentOutput(request=agent_input, error="Mock car data file not found.")

    # First try exact category match
    city_matches = [
        c for c in all_cars
        if _city_matches(c.get("city_codes", [c["city"].upper()]), agent_input.city)
    ]

    category_matches = [
        c for c in city_matches
        if c["category"] == agent_input.category.value
    ]

    # Fallback: any car in the city if category not available
    final_matches = category_matches if category_matches else city_matches

    if not final_matches:
        return CarAgentOutput(
            request=agent_input,
            options=[],
            reasoning=(
                f"[SIMULATED] No mock cars found in '{agent_input.city}'. "
                "In a real system, rental provider APIs would be queried."
            ),
            error=f"No simulated cars found in city: {agent_input.city}.",
        )

    options = [_build_car_option(c, agent_input) for c in final_matches[:5]]

    options_summary = [
        {
            "car_id": o.car_id,
            "provider": o.provider,
            "model": o.model,
            "category": o.category.value,
            "pickup_date": o.pickup_date,
            "dropoff_date": o.dropoff_date,
            "num_days": o.num_days,
            "price_per_day_usd": o.price_per_day_usd,
            "total_price_usd": o.total_price_usd,
            "features": o.features,
        }
        for o in options
    ]

    user_msg = (
        f"Car rental request:\n"
        f"- City: {agent_input.city}\n"
        f"- Pickup: {agent_input.pickup_date}\n"
        f"- Drop-off: {agent_input.dropoff_date}\n"
        f"- Category: {agent_input.category.value}\n"
        f"- Travelers: {agent_input.num_travelers}\n\n"
        f"Available SIMULATED car options (JSON):\n"
        f"{json.dumps(options_summary, indent=2)}\n\n"
        "Please recommend the best option and return valid JSON only."
    )

    try:
        raw_response = chat_with_retry(
            messages=[
                {"role": "system", "content": CAR_AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.2,
            max_tokens=512,
        )
        clean = re.sub(r"```(?:json)?|```", "", raw_response).strip()
        llm_data = json.loads(clean)
        recommended_id = llm_data.get("recommended_car_id")
        reasoning = llm_data.get("reasoning", "")

        recommended = next((o for o in options if o.car_id == recommended_id), options[0])

    except Exception as exc:
        logger.warning("[CarAgent] LLM parse error: %s. Using first option.", exc)
        recommended = options[0]
        reasoning = (
            "[SIMULATED] LLM recommendation unavailable; defaulting to first option. "
            "All options are mock data."
        )

    return CarAgentOutput(
        request=agent_input,
        options=options,
        recommended_option=recommended,
        reasoning=reasoning,
    )
