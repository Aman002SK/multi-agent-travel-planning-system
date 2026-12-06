"""
tests/test_workflow.py
----------------------
Unit tests for the LangGraph orchestration and deterministic validators.
Mocks LLM calls to test graph structure and validation logic independently.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch
import json

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.schemas import (
    BookingStatus,
    CabinClass,
    CarCategory,
    TravelRequest,
)


# ---------------------------------------------------------------------------
# Shared mock response helpers
# ---------------------------------------------------------------------------

def _flight_llm() -> str:
    return json.dumps({"recommended_flight_id": "FL001", "reasoning": "[SIMULATED] best pick"})

def _hotel_llm() -> str:
    return json.dumps({"recommended_hotel_id": "HT001", "reasoning": "[SIMULATED] great value"})

def _car_llm() -> str:
    return json.dumps({"recommended_car_id": "CR001", "reasoning": "[SIMULATED] good fit"})


def _base_request(**overrides) -> TravelRequest:
    defaults = dict(
        origin="JFK",
        destination="LAX",
        departure_date="2027-01-15",
        return_date="2027-01-22",
        num_travelers=2,
        cabin_class=CabinClass.ECONOMY,
        num_hotel_rooms=1,
        need_car_rental=True,
        car_category=CarCategory.COMPACT,
        budget_usd=3000.0,
    )
    defaults.update(overrides)
    return TravelRequest(**defaults)


# ===========================================================================
# Validator tests (pure, no LLM)
# ===========================================================================

class TestValidators:

    def test_valid_plan_passes(self):
        from workflow.validators import validate_itinerary
        from core.schemas import FlightAgentOutput, FlightAgentInput, FlightOption

        req = _base_request()
        result = validate_itinerary(req, None, None, None)
        # With no agent outputs the total is zero, still valid
        assert result.is_valid is True
        assert result.total_cost_usd == 0.0

    def test_return_before_departure_fails(self):
        from workflow.validators import validate_itinerary

        req = _base_request(departure_date="2027-01-22", return_date="2027-01-15")
        result = validate_itinerary(req, None, None, None)
        assert result.is_valid is False
        assert any("before departure" in i for i in result.issues)

    def test_budget_over_raises_warning(self):
        from workflow.validators import validate_itinerary
        from core.schemas import (
            FlightAgentOutput, FlightAgentInput, FlightOption,
            HotelAgentOutput, HotelAgentInput, HotelOption,
        )

        # Build a minimal flight output with known cost
        fi = FlightOption(
            flight_id="FL001", airline="Mock Air", flight_number="MA1",
            origin="JFK", destination="LAX",
            departure_datetime="2027-01-15T08:00:00",
            arrival_datetime="2027-01-15T11:30:00",
            duration_minutes=330, cabin_class=CabinClass.ECONOMY,
            price_per_person_usd=500.0, total_price_usd=1000.0, seats_available=5,
        )
        flight_out = FlightAgentOutput(
            request=FlightAgentInput(origin="JFK", destination="LAX", departure_date="2027-01-15"),
            options=[fi], recommended_option=fi,
        )

        hi = HotelOption(
            hotel_id="HT001", name="Mock Hotel", city="Los Angeles", star_rating=4,
            address="123 Mock St", check_in="2027-01-15", check_out="2027-01-22",
            num_nights=7, num_rooms=1, price_per_night_usd=200.0, total_price_usd=1400.0,
        )
        hotel_out = HotelAgentOutput(
            request=HotelAgentInput(city="LAX", check_in="2027-01-15", check_out="2027-01-22"),
            options=[hi], recommended_option=hi,
        )

        req = _base_request(budget_usd=500.0)  # deliberately low
        result = validate_itinerary(req, flight_out, hotel_out, None)

        assert result.within_budget is False
        assert any("exceeds budget" in w for w in result.warnings)

    def test_total_cost_sums_all_agents(self):
        from workflow.validators import validate_itinerary
        from core.schemas import (
            FlightAgentOutput, FlightAgentInput, FlightOption,
            HotelAgentOutput, HotelAgentInput, HotelOption,
            CarAgentOutput, CarAgentInput, CarOption,
        )

        fi = FlightOption(
            flight_id="FL001", airline="X", flight_number="X1",
            origin="JFK", destination="LAX",
            departure_datetime="2027-01-15T08:00:00",
            arrival_datetime="2027-01-15T11:30:00",
            duration_minutes=330, cabin_class=CabinClass.ECONOMY,
            price_per_person_usd=100.0, total_price_usd=200.0, seats_available=5,
        )
        flight_out = FlightAgentOutput(
            request=FlightAgentInput(origin="JFK", destination="LAX", departure_date="2027-01-15"),
            options=[fi], recommended_option=fi,
        )

        hi = HotelOption(
            hotel_id="HT001", name="Mock", city="LAX", star_rating=3,
            address="x", check_in="2027-01-15", check_out="2027-01-22",
            num_nights=7, num_rooms=1, price_per_night_usd=50.0, total_price_usd=350.0,
        )
        hotel_out = HotelAgentOutput(
            request=HotelAgentInput(city="LAX", check_in="2027-01-15", check_out="2027-01-22"),
            options=[hi], recommended_option=hi,
        )

        ci = CarOption(
            car_id="CR001", provider="X", model="Corolla",
            category=CarCategory.ECONOMY,
            pickup_location="LAX", dropoff_location="LAX",
            pickup_date="2027-01-15", dropoff_date="2027-01-22",
            num_days=7, price_per_day_usd=50.0, total_price_usd=350.0,
        )
        car_out = CarAgentOutput(
            request=CarAgentInput(city="LAX", pickup_date="2027-01-15", dropoff_date="2027-01-22"),
            options=[ci], recommended_option=ci,
        )

        req = _base_request(return_date=None)  # one-way, no return cost doubling
        result = validate_itinerary(req, flight_out, hotel_out, car_out)
        # 200 (flight, one-way) + 350 (hotel) + 350 (car) = 900
        assert result.total_cost_usd == 900.0


# ===========================================================================
# Full workflow graph tests (mocked LLM)
# ===========================================================================

class TestWorkflowGraph:

    @patch("agents.car_agent.chat_with_retry", return_value=_car_llm())
    @patch("agents.hotel_agent.chat_with_retry", return_value=_hotel_llm())
    @patch("agents.flight_agent.chat_with_retry", return_value=_flight_llm())
    def test_full_plan_without_approval(self, mock_flight, mock_hotel, mock_car):
        """Planning workflow without approval returns PENDING status."""
        from workflow.graph import run_planning_workflow

        plan = run_planning_workflow(request=_base_request(), approved=False)

        assert plan.status == BookingStatus.PENDING
        assert plan.booking_reference is None
        assert plan.flight is not None
        assert plan.hotel is not None
        assert plan.car is not None
        assert plan.validation is not None
        assert plan.summary != ""
        assert "[SIMULATED]" in plan.disclaimer or "SIMULATED" in plan.summary

    @patch("agents.car_agent.chat_with_retry", return_value=_car_llm())
    @patch("agents.hotel_agent.chat_with_retry", return_value=_hotel_llm())
    @patch("agents.flight_agent.chat_with_retry", return_value=_flight_llm())
    def test_full_plan_with_approval(self, mock_flight, mock_hotel, mock_car):
        """Planning workflow with approval returns SIMULATED status and booking reference."""
        from workflow.graph import run_planning_workflow

        plan = run_planning_workflow(request=_base_request(), approved=True)

        assert plan.status == BookingStatus.SIMULATED
        assert plan.booking_reference is not None
        assert plan.booking_reference.startswith("TRP-")

    @patch("agents.car_agent.chat_with_retry", return_value=_car_llm())
    @patch("agents.hotel_agent.chat_with_retry", return_value=_hotel_llm())
    @patch("agents.flight_agent.chat_with_retry", return_value=_flight_llm())
    def test_no_car_rental_skips_car_agent(self, mock_flight, mock_hotel, mock_car):
        """When need_car_rental=False, car agent is not invoked."""
        from workflow.graph import run_planning_workflow

        plan = run_planning_workflow(
            request=_base_request(need_car_rental=False), approved=False
        )

        # car_agent.chat_with_retry should NOT have been called
        mock_car.assert_not_called()
        assert plan.car is None or plan.car.recommended_option is None

    @patch("agents.car_agent.chat_with_retry", return_value=_car_llm())
    @patch("agents.hotel_agent.chat_with_retry", return_value=_hotel_llm())
    @patch("agents.flight_agent.chat_with_retry", return_value=_flight_llm())
    def test_hotel_dates_default_to_flight_dates(self, mock_flight, mock_hotel, mock_car):
        """Hotel check-in/out defaults to departure/return when not explicitly set."""
        from workflow.graph import run_planning_workflow

        req = TravelRequest(
            origin="JFK", destination="LAX",
            departure_date="2027-01-15",
            return_date="2027-01-22",
            num_travelers=1,
            # hotel_check_in and hotel_check_out intentionally not set
        )

        plan = run_planning_workflow(request=req, approved=False)
        # The hotel request should have been populated with flight dates
        if plan.hotel:
            assert plan.hotel.request.check_in == "2027-01-15"
            assert plan.hotel.request.check_out == "2027-01-22"
