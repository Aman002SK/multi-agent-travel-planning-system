"""
tests/test_agents.py
--------------------
Unit tests for the three travel agents.
Uses mocking to avoid real Groq API calls during testing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Ensure project root is on the path when running tests from /tests
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.schemas import (
    CabinClass,
    CarAgentInput,
    CarAgentOutput,
    CarCategory,
    FlightAgentInput,
    FlightAgentOutput,
    HotelAgentInput,
    HotelAgentOutput,
)


# ---------------------------------------------------------------------------
# Fixtures: mock LLM response builders
# ---------------------------------------------------------------------------

def _mock_flight_llm_response(flight_id: str = "FL001") -> str:
    return json.dumps({
        "recommended_flight_id": flight_id,
        "reasoning": f"[SIMULATED] {flight_id} offers the best value. Mock data only.",
    })


def _mock_hotel_llm_response(hotel_id: str = "HT001") -> str:
    return json.dumps({
        "recommended_hotel_id": hotel_id,
        "reasoning": f"[SIMULATED] {hotel_id} has great amenities. Mock data only.",
    })


def _mock_car_llm_response(car_id: str = "CR001") -> str:
    return json.dumps({
        "recommended_car_id": car_id,
        "reasoning": f"[SIMULATED] {car_id} fits the requirements. Mock data only.",
    })


# ===========================================================================
# Flight Agent Tests
# ===========================================================================

class TestFlightAgent:

    def test_basic_jfk_lax(self):
        """Flight agent returns results for JFK→LAX route."""
        from agents.flight_agent import run_flight_agent

        with patch("agents.flight_agent.chat_with_retry", return_value=_mock_flight_llm_response("FL001")):
            result = run_flight_agent(FlightAgentInput(
                origin="JFK",
                destination="LAX",
                departure_date="2026-12-15",
                num_travelers=2,
                cabin_class=CabinClass.ECONOMY,
            ))

        assert isinstance(result, FlightAgentOutput)
        assert len(result.options) > 0
        assert result.recommended_option is not None
        assert result.error is None
        # All options must be labelled simulated
        for opt in result.options:
            assert opt.is_simulated is True
            assert "[SIMULATED]" in opt.disclaimer

    def test_total_price_is_per_person_times_travelers(self):
        """Total price must equal price_per_person × num_travelers."""
        from agents.flight_agent import run_flight_agent

        with patch("agents.flight_agent.chat_with_retry", return_value=_mock_flight_llm_response("FL001")):
            result = run_flight_agent(FlightAgentInput(
                origin="JFK",
                destination="LAX",
                departure_date="2026-12-15",
                num_travelers=3,
                cabin_class=CabinClass.ECONOMY,
            ))

        for opt in result.options:
            expected = round(opt.price_per_person_usd * 3, 2)
            assert abs(opt.total_price_usd - expected) < 0.01, (
                f"Expected {expected} but got {opt.total_price_usd}"
            )

    def test_no_route_returns_error(self):
        """When no route is found, error field is set and options is empty."""
        from agents.flight_agent import run_flight_agent

        result = run_flight_agent(FlightAgentInput(
            origin="XYZ",
            destination="ABC",
            departure_date="2026-12-15",
        ))

        assert result.error is not None
        assert len(result.options) == 0

    def test_fallback_on_llm_parse_error(self):
        """If LLM returns malformed JSON, agent falls back to first option."""
        from agents.flight_agent import run_flight_agent

        with patch("agents.flight_agent.chat_with_retry", return_value="not valid json at all"):
            result = run_flight_agent(FlightAgentInput(
                origin="JFK",
                destination="LAX",
                departure_date="2026-12-15",
                num_travelers=1,
                cabin_class=CabinClass.ECONOMY,
            ))

        assert result.recommended_option is not None
        assert result.recommended_option == result.options[0]


# ===========================================================================
# Hotel Agent Tests
# ===========================================================================

class TestHotelAgent:

    def test_basic_los_angeles(self):
        """Hotel agent returns results for Los Angeles."""
        from agents.hotel_agent import run_hotel_agent

        with patch("agents.hotel_agent.chat_with_retry", return_value=_mock_hotel_llm_response("HT001")):
            result = run_hotel_agent(HotelAgentInput(
                city="LAX",
                check_in="2026-12-15",
                check_out="2026-12-22",
                num_rooms=1,
                num_travelers=2,
            ))

        assert isinstance(result, HotelAgentOutput)
        assert len(result.options) > 0
        assert result.recommended_option is not None
        assert result.error is None
        for opt in result.options:
            assert opt.is_simulated is True

    def test_night_count_calculation(self):
        """Hotel total must equal price_per_night × nights × rooms."""
        from agents.hotel_agent import run_hotel_agent

        with patch("agents.hotel_agent.chat_with_retry", return_value=_mock_hotel_llm_response("HT001")):
            result = run_hotel_agent(HotelAgentInput(
                city="LAX",
                check_in="2026-12-15",
                check_out="2026-12-20",
                num_rooms=2,
                num_travelers=4,
            ))

        for opt in result.options:
            assert opt.num_nights == 5
            expected = round(opt.price_per_night_usd * 5 * 2, 2)
            assert abs(opt.total_price_usd - expected) < 0.01

    def test_no_city_returns_error(self):
        """Hotel agent returns error for unknown city."""
        from agents.hotel_agent import run_hotel_agent

        result = run_hotel_agent(HotelAgentInput(
            city="NOWHEREVILLE",
            check_in="2026-12-15",
            check_out="2026-12-22",
        ))

        assert result.error is not None
        assert len(result.options) == 0

    def test_fallback_on_llm_error(self):
        """Hotel agent falls back to first option on LLM failure."""
        from agents.hotel_agent import run_hotel_agent

        with patch("agents.hotel_agent.chat_with_retry", side_effect=RuntimeError("API down")):
            result = run_hotel_agent(HotelAgentInput(
                city="LAX",
                check_in="2026-12-15",
                check_out="2026-12-20",
            ))

        assert result.recommended_option is not None
        assert result.recommended_option == result.options[0]


# ===========================================================================
# Car Agent Tests
# ===========================================================================

class TestCarAgent:

    def test_basic_los_angeles(self):
        """Car agent returns results for Los Angeles."""
        from agents.car_agent import run_car_agent

        with patch("agents.car_agent.chat_with_retry", return_value=_mock_car_llm_response("CR001")):
            result = run_car_agent(CarAgentInput(
                city="LAX",
                pickup_date="2026-12-15",
                dropoff_date="2026-12-22",
                category=CarCategory.ECONOMY,
                num_travelers=2,
            ))

        assert isinstance(result, CarAgentOutput)
        assert len(result.options) > 0
        assert result.recommended_option is not None
        assert result.error is None
        for opt in result.options:
            assert opt.is_simulated is True

    def test_rental_days_calculation(self):
        """Car total must equal price_per_day × num_days."""
        from agents.car_agent import run_car_agent

        with patch("agents.car_agent.chat_with_retry", return_value=_mock_car_llm_response("CR001")):
            result = run_car_agent(CarAgentInput(
                city="LAX",
                pickup_date="2026-12-15",
                dropoff_date="2026-12-22",
                category=CarCategory.ECONOMY,
            ))

        for opt in result.options:
            assert opt.num_days == 7
            expected = round(opt.price_per_day_usd * 7, 2)
            assert abs(opt.total_price_usd - expected) < 0.01

    def test_no_city_returns_error(self):
        """Car agent returns error for unknown city."""
        from agents.car_agent import run_car_agent

        result = run_car_agent(CarAgentInput(
            city="NOWHERE",
            pickup_date="2026-12-15",
            dropoff_date="2026-12-22",
        ))

        assert result.error is not None
        assert len(result.options) == 0

    def test_category_fallback(self):
        """If requested category not available, falls back to any city match."""
        from agents.car_agent import run_car_agent

        with patch("agents.car_agent.chat_with_retry", return_value=_mock_car_llm_response("CR003")):
            # Request LUXURY; LAX has luxury option CR003
            result = run_car_agent(CarAgentInput(
                city="LAX",
                pickup_date="2026-12-15",
                dropoff_date="2026-12-18",
                category=CarCategory.LUXURY,
            ))

        assert result.recommended_option is not None
