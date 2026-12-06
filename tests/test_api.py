"""
tests/test_api.py
-----------------
Integration tests for the FastAPI backend.
Uses httpx AsyncClient + TestClient to test endpoints without a real Groq key.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent))

# ---------------------------------------------------------------------------
# LLM mock helpers (same as other test files)
# ---------------------------------------------------------------------------
def _flight_llm() -> str:
    return json.dumps({"recommended_flight_id": "FL001", "reasoning": "[SIMULATED] test"})

def _hotel_llm() -> str:
    return json.dumps({"recommended_hotel_id": "HT001", "reasoning": "[SIMULATED] test"})

def _car_llm() -> str:
    return json.dumps({"recommended_car_id": "CR001", "reasoning": "[SIMULATED] test"})

# Valid travel request payload
SAMPLE_TRAVEL_REQUEST = {
    "origin": "JFK",
    "destination": "LAX",
    "departure_date": "2027-03-10",
    "return_date": "2027-03-17",
    "num_travelers": 2,
    "cabin_class": "economy",
    "num_hotel_rooms": 1,
    "need_car_rental": True,
    "car_category": "compact",
    "budget_usd": 5000.0,
}


@pytest.fixture
def client():
    """Create a FastAPI test client with GROQ_API_KEY mocked."""
    with patch.dict("os.environ", {"GROQ_API_KEY": "test-key-for-unit-tests"}):
        # Reset cached settings singleton so the patched env is picked up
        from core.config import get_settings
        get_settings.cache_clear()

        # Patch httpx.get used inside config._validate_model to avoid real HTTP calls
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "data": [{"id": "llama-3.3-70b-versatile"}]
        }
        with patch("core.config.httpx.get", return_value=mock_resp):
            from api.main import app
            yield TestClient(app)

        get_settings.cache_clear()


# ===========================================================================
# /health
# ===========================================================================

class TestHealthEndpoint:

    def test_health_returns_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "model" in data
        assert "api_key_configured" in data


# ===========================================================================
# /plan
# ===========================================================================

class TestPlanEndpoint:

    @patch("api.main.run_planning_workflow")
    def test_create_plan_returns_plan_id(self, mock_workflow, client):
        """POST /plan returns a plan_id and draft plan."""
        from core.schemas import ItineraryPlan, BookingStatus, TravelRequest

        mock_plan = ItineraryPlan(
            travel_request=TravelRequest(**SAMPLE_TRAVEL_REQUEST),
            status=BookingStatus.PENDING,
            summary="[SIMULATED] Test plan summary",
        )
        mock_workflow.return_value = mock_plan

        resp = client.post("/plan", json=SAMPLE_TRAVEL_REQUEST)
        assert resp.status_code == 200
        data = resp.json()
        assert "plan_id" in data
        assert len(data["plan_id"]) > 0
        assert data["plan"]["status"] == "pending"

    def test_invalid_date_returns_422(self, client):
        """Invalid date format returns 422 Unprocessable Entity."""
        bad_request = dict(SAMPLE_TRAVEL_REQUEST, departure_date="not-a-date")
        resp = client.post("/plan", json=bad_request)
        assert resp.status_code == 422

    def test_missing_required_fields_returns_422(self, client):
        """Request missing required fields returns 422."""
        resp = client.post("/plan", json={"origin": "JFK"})
        assert resp.status_code == 422


# ===========================================================================
# /approve
# ===========================================================================

class TestApproveEndpoint:

    @patch("api.main.run_planning_workflow")
    def test_approve_nonexistent_plan_returns_404(self, mock_workflow, client):
        """Approving a non-existent plan returns 404."""
        resp = client.post("/approve", json={
            "plan_id": "does-not-exist",
            "approved": True,
        })
        assert resp.status_code == 404

    @patch("api.main.run_planning_workflow")
    def test_full_approve_flow(self, mock_workflow, client):
        """Create a plan then approve it – should return SIMULATED status."""
        import uuid
        from core.schemas import ItineraryPlan, BookingStatus, TravelRequest

        # Step 1: Create plan
        pending_plan = ItineraryPlan(
            travel_request=TravelRequest(**SAMPLE_TRAVEL_REQUEST),
            status=BookingStatus.PENDING,
            summary="[SIMULATED] pending",
        )
        mock_workflow.return_value = pending_plan
        resp = client.post("/plan", json=SAMPLE_TRAVEL_REQUEST)
        assert resp.status_code == 200
        plan_id = resp.json()["plan_id"]

        # Step 2: Approve
        confirmed_plan = ItineraryPlan(
            travel_request=TravelRequest(**SAMPLE_TRAVEL_REQUEST),
            status=BookingStatus.SIMULATED,
            summary="[SIMULATED] confirmed",
            booking_reference="TRP-TESTREF1",
        )
        mock_workflow.return_value = confirmed_plan
        resp2 = client.post("/approve", json={"plan_id": plan_id, "approved": True})
        assert resp2.status_code == 200
        data2 = resp2.json()
        assert data2["plan"]["status"] == "simulated"


# ===========================================================================
# /plan/{plan_id}
# ===========================================================================

class TestGetPlanEndpoint:

    @patch("api.main.run_planning_workflow")
    def test_get_existing_plan(self, mock_workflow, client):
        """GET /plan/{plan_id} retrieves a stored plan."""
        from core.schemas import ItineraryPlan, BookingStatus, TravelRequest

        mock_plan = ItineraryPlan(
            travel_request=TravelRequest(**SAMPLE_TRAVEL_REQUEST),
            status=BookingStatus.PENDING,
            summary="[SIMULATED] stored plan",
        )
        mock_workflow.return_value = mock_plan
        resp = client.post("/plan", json=SAMPLE_TRAVEL_REQUEST)
        plan_id = resp.json()["plan_id"]

        resp2 = client.get(f"/plan/{plan_id}")
        assert resp2.status_code == 200
        assert resp2.json()["plan_id"] == plan_id

    def test_get_nonexistent_plan_returns_404(self, client):
        resp = client.get("/plan/nonexistent-id-123")
        assert resp.status_code == 404
