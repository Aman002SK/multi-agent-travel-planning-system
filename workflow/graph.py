"""
workflow/graph.py
-----------------
LangGraph StateGraph orchestration for the multi-agent travel planner.

Graph nodes (executed sequentially):
  1. collect_requirements  – normalises the TravelRequest
  2. run_flight_agent      – invokes FlightAgent
  3. run_hotel_agent       – invokes HotelAgent
  4. run_car_agent         – invokes CarAgent (conditional)
  5. validate_plan         – runs deterministic validators
  6. await_approval        – pauses; external caller sets `approved`
  7. simulate_booking      – issues mock booking references

The graph uses a typed State TypedDict that flows through every node.
"""

from __future__ import annotations

import logging
import uuid
from datetime import date
from typing import Optional, TypedDict

from langgraph.graph import StateGraph, END

from agents.flight_agent import run_flight_agent
from agents.hotel_agent import run_hotel_agent
from agents.car_agent import run_car_agent
from core.schemas import (
    BookingStatus,
    CarAgentInput,
    CarAgentOutput,
    CarCategory,
    FlightAgentInput,
    FlightAgentOutput,
    HotelAgentInput,
    HotelAgentOutput,
    ItineraryPlan,
    TravelRequest,
    ValidationResult,
)
from workflow.validators import validate_itinerary

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------

class TravelState(TypedDict):
    request: TravelRequest
    flight: Optional[FlightAgentOutput]
    hotel: Optional[HotelAgentOutput]
    car: Optional[CarAgentOutput]
    validation: Optional[ValidationResult]
    approved: bool                    # Set by external API call
    booking_reference: Optional[str]
    status: str                       # BookingStatus value
    summary: str
    error: Optional[str]


# ---------------------------------------------------------------------------
# Node implementations
# ---------------------------------------------------------------------------

def node_collect_requirements(state: TravelState) -> TravelState:
    """
    Normalises and fills defaults for the travel request.
    Specifically: fills hotel/car dates from flight dates if not set.
    """
    req = state["request"]
    logger.info("[Orchestrator] Collecting and normalising travel requirements.")

    # Fill hotel dates from flight dates
    hotel_check_in = req.hotel_check_in or req.departure_date
    hotel_check_out = req.hotel_check_out or req.return_date or req.departure_date

    # Fill car dates from flight dates
    car_pickup = req.car_pickup_date or req.departure_date
    car_dropoff = req.car_dropoff_date or req.return_date or req.departure_date

    # Rebuild with filled defaults (Pydantic model is immutable so use model_copy)
    updated_req = req.model_copy(update={
        "hotel_check_in": hotel_check_in,
        "hotel_check_out": hotel_check_out,
        "car_pickup_date": car_pickup,
        "car_dropoff_date": car_dropoff,
    })

    return {**state, "request": updated_req, "status": BookingStatus.PENDING.value}


def node_run_flight_agent(state: TravelState) -> TravelState:
    """Invoke the Flight Booking Agent."""
    req = state["request"]
    logger.info("[Orchestrator] Running Flight Agent.")

    agent_input = FlightAgentInput(
        origin=req.origin,
        destination=req.destination,
        departure_date=req.departure_date,
        return_date=req.return_date,
        num_travelers=req.num_travelers,
        cabin_class=req.cabin_class,
    )

    flight_output = run_flight_agent(agent_input)
    return {**state, "flight": flight_output}


def node_run_hotel_agent(state: TravelState) -> TravelState:
    """Invoke the Hotel Booking Agent."""
    req = state["request"]
    logger.info("[Orchestrator] Running Hotel Agent.")

    # Use destination city for hotel search
    agent_input = HotelAgentInput(
        city=req.destination,
        check_in=req.hotel_check_in or req.departure_date,
        check_out=req.hotel_check_out or (req.return_date or req.departure_date),
        num_rooms=req.num_hotel_rooms,
        num_travelers=req.num_travelers,
    )

    hotel_output = run_hotel_agent(agent_input)
    return {**state, "hotel": hotel_output}


def node_run_car_agent(state: TravelState) -> TravelState:
    """Invoke the Car Rental Agent (only if requested)."""
    req = state["request"]

    if not req.need_car_rental:
        logger.info("[Orchestrator] Car rental not requested – skipping Car Agent.")
        return state

    logger.info("[Orchestrator] Running Car Agent.")

    agent_input = CarAgentInput(
        city=req.destination,
        pickup_date=req.car_pickup_date or req.departure_date,
        dropoff_date=req.car_dropoff_date or (req.return_date or req.departure_date),
        category=req.car_category,
        num_travelers=req.num_travelers,
    )

    car_output = run_car_agent(agent_input)
    return {**state, "car": car_output}


def node_validate_plan(state: TravelState) -> TravelState:
    """Run deterministic validation checks on the combined plan."""
    logger.info("[Orchestrator] Validating itinerary.")

    validation = validate_itinerary(
        request=state["request"],
        flight=state.get("flight"),
        hotel=state.get("hotel"),
        car=state.get("car"),
    )

    # Build a human-readable summary
    flight = state.get("flight")
    hotel = state.get("hotel")
    car = state.get("car")
    req = state["request"]

    parts = [
        f"⚠️  ALL DATA IS SIMULATED MOCK DATA – no real bookings have been made.\n",
        f"Trip: {req.origin} → {req.destination}",
        f"Dates: {req.departure_date}" + (f" → {req.return_date}" if req.return_date else " (one-way)"),
        f"Travelers: {req.num_travelers}",
        "",
    ]

    if flight and flight.recommended_option:
        fo = flight.recommended_option
        parts.append(
            f"✈️  Flight: {fo.airline} {fo.flight_number} | "
            f"{fo.departure_datetime} | ${fo.total_price_usd:,.2f} [SIMULATED]"
        )

    if hotel and hotel.recommended_option:
        ho = hotel.recommended_option
        parts.append(
            f"🏨  Hotel: {ho.name} ({ho.star_rating}★) | "
            f"{ho.num_nights} nights | ${ho.total_price_usd:,.2f} [SIMULATED]"
        )

    if car and car.recommended_option:
        co = car.recommended_option
        parts.append(
            f"🚗  Car: {co.provider} {co.model} ({co.category.value}) | "
            f"{co.num_days} days | ${co.total_price_usd:,.2f} [SIMULATED]"
        )

    parts.append("")
    parts.append(f"💰  Estimated Total: ${validation.total_cost_usd:,.2f} USD [SIMULATED]")

    if req.budget_usd:
        budget_status = "✅ Within budget" if validation.within_budget else "❌ Over budget"
        parts.append(f"    Budget: ${req.budget_usd:,.2f} – {budget_status}")

    if validation.warnings:
        parts.append("\n⚠️  Warnings:")
        for w in validation.warnings:
            parts.append(f"   • {w}")

    if not validation.is_valid:
        parts.append("\n❌  Validation Issues:")
        for issue in validation.issues:
            parts.append(f"   • {issue}")

    summary = "\n".join(parts)

    return {**state, "validation": validation, "summary": summary}


def node_await_approval(state: TravelState) -> TravelState:
    """
    Approval gate node.
    In the graph this node is a pass-through; the actual approval flag
    is set externally by the API /approve endpoint before resuming the graph.
    When this graph is called synchronously (e.g. tests), `approved` is pre-set.
    """
    logger.info(
        "[Orchestrator] Awaiting user approval. Approved=%s", state.get("approved", False)
    )
    return state


def node_simulate_booking(state: TravelState) -> TravelState:
    """
    Simulate booking confirmation.
    This node ONLY runs when the user has explicitly approved.
    It generates mock booking references – no real payments or reservations.
    """
    if not state.get("approved", False):
        logger.info("[Orchestrator] Not approved – booking skipped.")
        return {**state, "status": BookingStatus.CANCELLED.value}

    logger.info("[Orchestrator] Simulating booking (user approved).")

    ref = f"TRP-{uuid.uuid4().hex[:8].upper()}"
    summary_with_ref = (
        state.get("summary", "")
        + f"\n\n📋  Simulated Booking Reference: {ref}"
        + "\n    ⚠️  This is a SIMULATED booking – no real reservation has been made."
    )

    return {
        **state,
        "booking_reference": ref,
        "status": BookingStatus.SIMULATED.value,
        "summary": summary_with_ref,
    }


# ---------------------------------------------------------------------------
# Conditional edge: proceed to booking only if approved
# ---------------------------------------------------------------------------

def _approval_router(state: TravelState) -> str:
    """Route to simulate_booking if approved, otherwise END."""
    if state.get("approved", False):
        return "simulate_booking"
    return END


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def build_travel_graph() -> StateGraph:
    """Construct and compile the LangGraph StateGraph."""
    graph = StateGraph(TravelState)

    # Register nodes
    graph.add_node("collect_requirements", node_collect_requirements)
    graph.add_node("run_flight_agent", node_run_flight_agent)
    graph.add_node("run_hotel_agent", node_run_hotel_agent)
    graph.add_node("run_car_agent", node_run_car_agent)
    graph.add_node("validate_plan", node_validate_plan)
    graph.add_node("await_approval", node_await_approval)
    graph.add_node("simulate_booking", node_simulate_booking)

    # Set entry point
    graph.set_entry_point("collect_requirements")

    # Sequential edges
    graph.add_edge("collect_requirements", "run_flight_agent")
    graph.add_edge("run_flight_agent", "run_hotel_agent")
    graph.add_edge("run_hotel_agent", "run_car_agent")
    graph.add_edge("run_car_agent", "validate_plan")
    graph.add_edge("validate_plan", "await_approval")

    # Conditional edge after approval gate
    graph.add_conditional_edges(
        "await_approval",
        _approval_router,
        {
            "simulate_booking": "simulate_booking",
            END: END,
        },
    )
    graph.add_edge("simulate_booking", END)

    return graph.compile()


def run_planning_workflow(
    request: TravelRequest,
    approved: bool = False,
) -> ItineraryPlan:
    """
    Execute the full travel planning workflow and return an ItineraryPlan.

    Args:
        request:  The user's TravelRequest.
        approved: If True, the simulate_booking node will run after validation.
                  Should only be True when the user has explicitly confirmed.

    Returns:
        ItineraryPlan with all agent outputs, validation, and optional booking ref.
    """
    graph = build_travel_graph()

    initial_state: TravelState = {
        "request": request,
        "flight": None,
        "hotel": None,
        "car": None,
        "validation": None,
        "approved": approved,
        "booking_reference": None,
        "status": BookingStatus.PENDING.value,
        "summary": "",
        "error": None,
    }

    final_state = graph.invoke(initial_state)

    return ItineraryPlan(
        travel_request=final_state["request"],
        flight=final_state.get("flight"),
        hotel=final_state.get("hotel"),
        car=final_state.get("car"),
        validation=final_state.get("validation"),
        status=BookingStatus(final_state.get("status", BookingStatus.PENDING.value)),
        summary=final_state.get("summary", ""),
        booking_reference=final_state.get("booking_reference"),
    )
