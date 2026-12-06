"""
workflow/validators.py
----------------------
Deterministic Python validation functions for dates, timing dependencies,
and budget checks.  No LLM calls – pure logic.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Optional

from core.schemas import (
    BookingStatus,
    FlightAgentOutput,
    HotelAgentOutput,
    CarAgentOutput,
    TravelRequest,
    ValidationResult,
)


def _parse_date(s: Optional[str]) -> Optional[date]:
    if s is None:
        return None
    try:
        return date.fromisoformat(s)
    except ValueError:
        return None


def validate_itinerary(
    request: TravelRequest,
    flight: Optional[FlightAgentOutput],
    hotel: Optional[HotelAgentOutput],
    car: Optional[CarAgentOutput],
) -> ValidationResult:
    """
    Run all deterministic checks:
    - Dates are valid and in the future (or at least not in the past)
    - Hotel check-in/out align with flight dates
    - Car pickup/drop-off align with trip dates
    - Total cost is within budget (if specified)
    - Return date is after departure date
    """
    issues: list[str] = []
    warnings: list[str] = []
    total_cost: float = 0.0
    today = date.today()

    # ---- Parse key dates ----
    dep_date = _parse_date(request.departure_date)
    ret_date = _parse_date(request.return_date)

    # ---- Departure date checks ----
    if dep_date is None:
        issues.append(f"Invalid departure date: '{request.departure_date}'.")
    else:
        if dep_date < today:
            warnings.append(
                f"Departure date {request.departure_date} is in the past. "
                "This is a demo – real bookings require future dates."
            )

    # ---- Return date checks ----
    if ret_date is not None and dep_date is not None:
        if ret_date < dep_date:
            issues.append(
                f"Return date ({request.return_date}) is before departure date "
                f"({request.departure_date})."
            )
        if ret_date == dep_date:
            warnings.append("Return date equals departure date – same-day return.")

    # ---- Flight cost ----
    if flight and flight.recommended_option:
        total_cost += flight.recommended_option.total_price_usd
        # Return flight cost (round-trip)
        if request.return_date:
            total_cost += flight.recommended_option.total_price_usd
            warnings.append(
                "Return flight cost estimated as equal to outbound – "
                "real pricing may differ."
            )
    elif flight and flight.error:
        warnings.append(f"Flight agent issue: {flight.error}")

    # ---- Hotel date alignment ----
    if hotel and hotel.recommended_option:
        total_cost += hotel.recommended_option.total_price_usd
        h_checkin = _parse_date(hotel.recommended_option.check_in)
        h_checkout = _parse_date(hotel.recommended_option.check_out)

        if h_checkin and dep_date and h_checkin < dep_date:
            warnings.append(
                f"Hotel check-in ({hotel.recommended_option.check_in}) is before "
                f"flight departure ({request.departure_date})."
            )
        if h_checkout and ret_date and h_checkout > ret_date:
            warnings.append(
                f"Hotel check-out ({hotel.recommended_option.check_out}) is after "
                f"return date ({request.return_date})."
            )
        if h_checkin and h_checkout and h_checkout <= h_checkin:
            issues.append(
                f"Hotel check-out ({hotel.recommended_option.check_out}) must be "
                f"after check-in ({hotel.recommended_option.check_in})."
            )
    elif hotel and hotel.error:
        warnings.append(f"Hotel agent issue: {hotel.error}")

    # ---- Car rental date alignment ----
    if request.need_car_rental and car and car.recommended_option:
        total_cost += car.recommended_option.total_price_usd
        c_pickup = _parse_date(car.recommended_option.pickup_date)
        c_dropoff = _parse_date(car.recommended_option.dropoff_date)

        if c_pickup and dep_date and c_pickup < dep_date:
            warnings.append(
                f"Car pickup ({car.recommended_option.pickup_date}) is before "
                f"flight departure ({request.departure_date})."
            )
        if c_dropoff and ret_date and c_dropoff > ret_date:
            warnings.append(
                f"Car drop-off ({car.recommended_option.dropoff_date}) is after "
                f"return date ({request.return_date})."
            )
    elif request.need_car_rental and car and car.error:
        warnings.append(f"Car rental agent issue: {car.error}")

    # ---- Budget check ----
    within_budget: Optional[bool] = None
    if request.budget_usd is not None:
        within_budget = total_cost <= request.budget_usd
        if not within_budget:
            warnings.append(
                f"Estimated total cost (${total_cost:,.2f}) exceeds budget "
                f"(${request.budget_usd:,.2f}) by "
                f"${total_cost - request.budget_usd:,.2f}."
            )

    is_valid = len(issues) == 0

    return ValidationResult(
        is_valid=is_valid,
        issues=issues,
        warnings=warnings,
        total_cost_usd=round(total_cost, 2),
        within_budget=within_budget,
    )
