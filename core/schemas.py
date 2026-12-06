"""
core/schemas.py
---------------
Pydantic v2 input/output schemas shared across all agents and the API.
All monetary amounts are in USD. Dates are ISO-8601 strings (YYYY-MM-DD).
"""

from __future__ import annotations

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, field_validator
from datetime import date


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class CabinClass(str, Enum):
    ECONOMY = "economy"
    PREMIUM_ECONOMY = "premium_economy"
    BUSINESS = "business"
    FIRST = "first"


class CarCategory(str, Enum):
    ECONOMY = "economy"
    COMPACT = "compact"
    MIDSIZE = "midsize"
    SUV = "suv"
    LUXURY = "luxury"
    VAN = "van"


class BookingStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    SIMULATED = "simulated"   # Mock booking – NOT a real reservation
    CANCELLED = "cancelled"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Shared travel request (input to the orchestrator)
# ---------------------------------------------------------------------------

class TravelRequest(BaseModel):
    """Top-level user travel requirements collected by the UI."""

    origin: str = Field(..., description="IATA departure city/airport code or city name")
    destination: str = Field(..., description="IATA arrival city/airport code or city name")
    departure_date: str = Field(..., description="Outbound flight date YYYY-MM-DD")
    return_date: Optional[str] = Field(None, description="Return date YYYY-MM-DD (None = one-way)")
    num_travelers: int = Field(1, ge=1, le=20)
    cabin_class: CabinClass = CabinClass.ECONOMY
    hotel_check_in: Optional[str] = Field(None, description="Hotel check-in YYYY-MM-DD (defaults to departure_date)")
    hotel_check_out: Optional[str] = Field(None, description="Hotel check-out YYYY-MM-DD (defaults to return_date)")
    num_hotel_rooms: int = Field(1, ge=1, le=10)
    need_car_rental: bool = True
    car_category: CarCategory = CarCategory.COMPACT
    car_pickup_date: Optional[str] = Field(None, description="Car pickup YYYY-MM-DD (defaults to departure_date)")
    car_dropoff_date: Optional[str] = Field(None, description="Car drop-off YYYY-MM-DD (defaults to return_date)")
    budget_usd: Optional[float] = Field(None, ge=0, description="Total trip budget in USD (optional)")
    special_requests: Optional[str] = None

    @field_validator("departure_date", "return_date", "hotel_check_in",
                     "hotel_check_out", "car_pickup_date", "car_dropoff_date",
                     mode="before")
    @classmethod
    def _validate_date(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        try:
            date.fromisoformat(v)
        except ValueError as exc:
            raise ValueError(f"Invalid date format '{v}': expected YYYY-MM-DD") from exc
        return v


# ---------------------------------------------------------------------------
# Flight agent schemas
# ---------------------------------------------------------------------------

class FlightOption(BaseModel):
    """A single simulated flight option returned by the Flight Agent."""

    flight_id: str
    airline: str
    flight_number: str
    origin: str
    destination: str
    departure_datetime: str    # ISO-8601 datetime string
    arrival_datetime: str
    duration_minutes: int
    cabin_class: CabinClass
    price_per_person_usd: float
    total_price_usd: float
    seats_available: int
    is_simulated: bool = True  # Always True – mock data only
    disclaimer: str = "[SIMULATED] This is mock data, not real availability."


class FlightAgentInput(BaseModel):
    origin: str
    destination: str
    departure_date: str
    return_date: Optional[str] = None
    num_travelers: int = 1
    cabin_class: CabinClass = CabinClass.ECONOMY


class FlightAgentOutput(BaseModel):
    request: FlightAgentInput
    options: list[FlightOption] = Field(default_factory=list)
    recommended_option: Optional[FlightOption] = None
    reasoning: str = ""
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Hotel agent schemas
# ---------------------------------------------------------------------------

class HotelOption(BaseModel):
    """A single simulated hotel option returned by the Hotel Agent."""

    hotel_id: str
    name: str
    city: str
    star_rating: int = Field(ge=1, le=5)
    address: str
    check_in: str
    check_out: str
    num_nights: int
    num_rooms: int
    price_per_night_usd: float
    total_price_usd: float
    amenities: list[str] = Field(default_factory=list)
    is_simulated: bool = True
    disclaimer: str = "[SIMULATED] This is mock data, not real availability."


class HotelAgentInput(BaseModel):
    city: str
    check_in: str
    check_out: str
    num_rooms: int = 1
    num_travelers: int = 1


class HotelAgentOutput(BaseModel):
    request: HotelAgentInput
    options: list[HotelOption] = Field(default_factory=list)
    recommended_option: Optional[HotelOption] = None
    reasoning: str = ""
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Car rental agent schemas
# ---------------------------------------------------------------------------

class CarOption(BaseModel):
    """A single simulated car rental option returned by the Car Agent."""

    car_id: str
    provider: str
    model: str
    category: CarCategory
    pickup_location: str
    dropoff_location: str
    pickup_date: str
    dropoff_date: str
    num_days: int
    price_per_day_usd: float
    total_price_usd: float
    features: list[str] = Field(default_factory=list)
    is_simulated: bool = True
    disclaimer: str = "[SIMULATED] This is mock data, not real availability."


class CarAgentInput(BaseModel):
    city: str
    pickup_date: str
    dropoff_date: str
    category: CarCategory = CarCategory.COMPACT
    num_travelers: int = 1


class CarAgentOutput(BaseModel):
    request: CarAgentInput
    options: list[CarOption] = Field(default_factory=list)
    recommended_option: Optional[CarOption] = None
    reasoning: str = ""
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Orchestrator / itinerary schemas
# ---------------------------------------------------------------------------

class ValidationResult(BaseModel):
    is_valid: bool
    issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    total_cost_usd: float = 0.0
    within_budget: Optional[bool] = None


class ItineraryPlan(BaseModel):
    """Combined itinerary produced by the orchestrator."""

    travel_request: TravelRequest
    flight: Optional[FlightAgentOutput] = None
    hotel: Optional[HotelAgentOutput] = None
    car: Optional[CarAgentOutput] = None
    validation: Optional[ValidationResult] = None
    status: BookingStatus = BookingStatus.PENDING
    summary: str = ""
    booking_reference: Optional[str] = None  # Set only after simulated booking
    disclaimer: str = (
        "⚠️  ALL OPTIONS ARE SIMULATED MOCK DATA. "
        "No real bookings have been made. "
        "No payments will be processed without your explicit approval."
    )


class BookingApproval(BaseModel):
    """User approval/rejection payload sent to the /approve endpoint."""
    plan_id: str
    approved: bool
    user_notes: Optional[str] = None
