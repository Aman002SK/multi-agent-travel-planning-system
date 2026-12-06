"""
api/main.py
-----------
FastAPI backend for the Multi-Agent Travel Planner.

Endpoints:
  GET  /health          – liveness probe
  GET  /models          – list available Groq models (validates API key)
  POST /plan            – run the planning workflow (no booking)
  POST /approve         – approve a plan and trigger simulated booking
  GET  /plan/{plan_id}  – retrieve a stored plan by ID

Plans are held in an in-memory store (dict) for the demo.
In production this would be a database.
"""

from __future__ import annotations

import logging
import uuid
from typing import Optional

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from core.config import get_settings
from core.schemas import (
    BookingApproval,
    BookingStatus,
    ItineraryPlan,
    TravelRequest,
)
from workflow.graph import run_planning_workflow

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Multi-Agent Travel Planner API",
    description=(
        "Intelligent travel planning via three specialised AI agents "
        "(Flight, Hotel, Car) orchestrated with LangGraph and powered by Groq LLM. "
        "⚠️ All travel options are SIMULATED MOCK DATA – no real bookings are made."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# In-memory plan store  {plan_id: ItineraryPlan}
# ---------------------------------------------------------------------------
_plan_store: dict[str, ItineraryPlan] = {}


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    model: str
    api_key_configured: bool


class PlanResponse(BaseModel):
    plan_id: str
    plan: ItineraryPlan
    message: str


class ModelsResponse(BaseModel):
    configured_model: str
    available_models: list[str]
    message: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """Liveness probe – returns current model and API key status."""
    settings = get_settings()
    return HealthResponse(
        status="ok",
        model=settings.groq_model,
        api_key_configured=bool(settings.groq_api_key),
    )


@app.get("/models", response_model=ModelsResponse, tags=["System"])
async def list_models() -> ModelsResponse:
    """
    Fetch the list of models available on Groq and confirm the configured model.
    Requires GROQ_API_KEY to be set.
    """
    settings = get_settings()
    if not settings.groq_api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GROQ_API_KEY is not configured.",
        )

    try:
        import httpx
        resp = httpx.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {settings.groq_api_key}"},
            timeout=10.0,
        )
        if resp.status_code != 200:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Groq API returned HTTP {resp.status_code}.",
            )
        models = [m["id"] for m in resp.json().get("data", [])]
        return ModelsResponse(
            configured_model=settings.groq_model,
            available_models=models,
            message=f"Model '{settings.groq_model}' is "
                    + ("available." if settings.groq_model in models else "NOT available on Groq."),
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Could not reach Groq API: {exc}",
        )


@app.post("/plan", response_model=PlanResponse, tags=["Travel Planning"])
async def create_plan(request: TravelRequest) -> PlanResponse:
    """
    Run the multi-agent planning workflow and return a draft itinerary.

    The plan is stored server-side with a unique plan_id.
    Call POST /approve with the plan_id to confirm and simulate booking.

    ⚠️  All options are SIMULATED MOCK DATA – no real bookings are made here.
    """
    logger.info(
        "POST /plan – %s → %s on %s", request.origin, request.destination, request.departure_date
    )

    settings = get_settings()
    if not settings.groq_api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "GROQ_API_KEY is not configured. "
                "Set it in your .env file or environment and restart the server."
            ),
        )

    try:
        plan = run_planning_workflow(request=request, approved=False)
    except Exception as exc:
        logger.exception("Planning workflow failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Planning workflow failed: {exc}",
        )

    plan_id = str(uuid.uuid4())
    _plan_store[plan_id] = plan

    return PlanResponse(
        plan_id=plan_id,
        plan=plan,
        message=(
            "✅ Draft itinerary created. "
            "Review the plan and call POST /approve to confirm. "
            "⚠️ All options are SIMULATED MOCK DATA."
        ),
    )


@app.post("/approve", response_model=PlanResponse, tags=["Travel Planning"])
async def approve_plan(approval: BookingApproval) -> PlanResponse:
    """
    Approve or reject a previously created plan.

    - If approved=True  → runs the simulate_booking node and returns a mock booking reference.
    - If approved=False → marks the plan as CANCELLED.

    ⚠️  Approval triggers a SIMULATED booking only – no real payment or reservation is made.
    """
    plan = _plan_store.get(approval.plan_id)
    if plan is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Plan '{approval.plan_id}' not found. Create one first via POST /plan.",
        )

    if plan.status in (BookingStatus.SIMULATED, BookingStatus.CANCELLED):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Plan '{approval.plan_id}' has already been {plan.status.value}.",
        )

    logger.info(
        "POST /approve – plan_id=%s approved=%s", approval.plan_id, approval.approved
    )

    try:
        # Re-run the workflow with approved flag set
        updated_plan = run_planning_workflow(
            request=plan.travel_request, approved=approval.approved
        )
    except Exception as exc:
        logger.exception("Booking workflow failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Booking workflow failed: {exc}",
        )

    # Update store
    _plan_store[approval.plan_id] = updated_plan

    if approval.approved:
        msg = (
            f"✅ Simulated booking confirmed. Reference: {updated_plan.booking_reference}. "
            "⚠️ This is a SIMULATED booking – no real reservation has been made."
        )
    else:
        msg = "❌ Plan rejected. No booking was made."

    return PlanResponse(plan_id=approval.plan_id, plan=updated_plan, message=msg)


@app.get("/plan/{plan_id}", response_model=PlanResponse, tags=["Travel Planning"])
async def get_plan(plan_id: str) -> PlanResponse:
    """Retrieve a previously created plan by its ID."""
    plan = _plan_store.get(plan_id)
    if plan is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Plan '{plan_id}' not found.",
        )
    return PlanResponse(
        plan_id=plan_id,
        plan=plan,
        message=f"Plan status: {plan.status.value}",
    )


# ---------------------------------------------------------------------------
# Entry point for direct execution
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
        log_level=settings.log_level.lower(),
    )
