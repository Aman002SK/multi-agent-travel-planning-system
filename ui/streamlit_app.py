"""
ui/streamlit_app.py
-------------------
Streamlit frontend for the Multi-Agent Travel Planner.

Multi-step wizard:
  Step 1 – Travel Requirements Form
  Step 2 – Review AI-Generated Itinerary
  Step 3 – Approval / Confirmation
  Step 4 – Simulated Booking Confirmation

Run with:
  streamlit run ui/streamlit_app.py
"""

from __future__ import annotations

import sys
import os
from datetime import date, timedelta
from pathlib import Path

import streamlit as st

# Allow imports from project root when running from /ui sub-directory
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.config import get_settings
from core.schemas import (
    BookingStatus,
    CabinClass,
    CarCategory,
    TravelRequest,
)
from workflow.graph import run_planning_workflow

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="✈️ AI Travel Planner",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .disclaimer-box {
        background: #fff3cd;
        border: 2px solid #ffc107;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 10px 0;
        font-size: 14px;
        color: #856404;
    }
    .simulated-badge {
        display: inline-block;
        background: #dc3545;
        color: white;
        font-size: 11px;
        font-weight: bold;
        padding: 2px 8px;
        border-radius: 4px;
        margin-left: 6px;
    }
    .success-box {
        background: #d4edda;
        border: 2px solid #28a745;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 10px 0;
        color: #155724;
    }
    .agent-card {
        background: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 16px;
        margin: 8px 0;
    }
    .stButton > button {
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "step" not in st.session_state:
    st.session_state.step = 1
if "plan" not in st.session_state:
    st.session_state.plan = None
if "plan_id" not in st.session_state:
    st.session_state.plan_id = None
if "booking_confirmed" not in st.session_state:
    st.session_state.booking_confirmed = False


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🤖 AI Travel Planner")
    st.caption("Powered by Groq LLM + LangGraph")

    settings = get_settings()
    if settings.groq_api_key:
        st.success(f"✅ Groq API connected\n`{settings.groq_model}`")
    else:
        st.error("❌ GROQ_API_KEY not set\nAdd it to your .env file")

    st.divider()
    st.markdown("""
**Three AI Agents:**
- ✈️ **Flight Agent** – finds best flights
- 🏨 **Hotel Agent** – recommends hotels
- 🚗 **Car Agent** – selects car rentals

**Orchestrated by LangGraph**

---
""")
    st.markdown("""
<div class="disclaimer-box">
⚠️ <b>DEMO MODE</b><br>
All travel options shown are <b>SIMULATED MOCK DATA</b>.<br>
No real bookings are made.<br>
No payments are processed.
</div>
""", unsafe_allow_html=True)

    # Progress indicator
    steps = {1: "📝 Requirements", 2: "🔍 Review Plan", 3: "✅ Approve", 4: "🎉 Confirmed"}
    st.divider()
    st.markdown("**Progress:**")
    for step_num, step_name in steps.items():
        prefix = "▶️" if step_num == st.session_state.step else ("✅" if step_num < st.session_state.step else "○")
        st.markdown(f"{prefix} {step_name}")

    if st.session_state.step > 1:
        st.divider()
        if st.button("🔄 Start Over", use_container_width=True):
            st.session_state.step = 1
            st.session_state.plan = None
            st.session_state.plan_id = None
            st.session_state.booking_confirmed = False
            st.rerun()


# ===========================================================================
# STEP 1 – Travel Requirements Form
# ===========================================================================
def step_1_form():
    st.title("✈️ Intelligent Travel Planner")
    st.markdown("""
<div class="disclaimer-box">
⚠️ <b>SIMULATED DEMO:</b> This application uses mock flight, hotel, and car data.
No real bookings will be made without your explicit approval, and even then all bookings are simulated.
</div>
""", unsafe_allow_html=True)

    st.subheader("Step 1: Enter Your Travel Requirements")

    with st.form("travel_form"):
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 🗺️ Route & Dates")
            origin = st.text_input(
                "Origin (city or airport code)", value="JFK",
                help="e.g. JFK, New York, LAX, Los Angeles"
            )
            destination = st.text_input(
                "Destination (city or airport code)", value="LAX",
                help="e.g. LAX, Los Angeles, LHR, London"
            )
            departure_date = st.date_input(
                "Departure Date", value=date.today() + timedelta(days=30),
                min_value=date.today()
            )
            is_round_trip = st.checkbox("Round Trip", value=True)
            if is_round_trip:
                return_date = st.date_input(
                    "Return Date", value=date.today() + timedelta(days=37),
                    min_value=departure_date
                )
            else:
                return_date = None

        with col2:
            st.markdown("### 👥 Traveler Details")
            num_travelers = st.number_input("Number of Travelers", min_value=1, max_value=20, value=2)
            cabin_class = st.selectbox(
                "Cabin Class",
                options=[c.value for c in CabinClass],
                index=0,
                format_func=lambda x: x.replace("_", " ").title()
            )
            budget_usd = st.number_input(
                "Total Budget (USD, optional)", min_value=0.0, value=0.0, step=100.0,
                help="Leave at 0 for no budget limit"
            )
            special_requests = st.text_area(
                "Special Requests (optional)",
                placeholder="e.g. window seat, hypoallergenic room, child seat"
            )

        st.divider()
        st.markdown("### 🏨 Hotel Preferences")
        col3, col4 = st.columns(2)
        with col3:
            num_rooms = st.number_input("Number of Rooms", min_value=1, max_value=10, value=1)
        with col4:
            hotel_check_in = st.date_input(
                "Hotel Check-in",
                value=departure_date,
                help="Defaults to departure date"
            )
            hotel_check_out = st.date_input(
                "Hotel Check-out",
                value=return_date if is_round_trip else departure_date + timedelta(days=7),
                help="Defaults to return date"
            )

        st.divider()
        st.markdown("### 🚗 Car Rental Preferences")
        need_car = st.checkbox("Include Car Rental", value=True)
        if need_car:
            col5, col6 = st.columns(2)
            with col5:
                car_category = st.selectbox(
                    "Car Category",
                    options=[c.value for c in CarCategory],
                    index=1,
                    format_func=lambda x: x.replace("_", " ").title()
                )
            with col6:
                car_pickup = st.date_input("Car Pickup Date", value=departure_date)
                car_dropoff = st.date_input(
                    "Car Drop-off Date",
                    value=return_date if is_round_trip else departure_date + timedelta(days=7)
                )
        else:
            car_category = CarCategory.COMPACT.value
            car_pickup = departure_date
            car_dropoff = departure_date

        submitted = st.form_submit_button("🚀 Generate AI Travel Plan", use_container_width=True)

    if submitted:
        if not origin.strip() or not destination.strip():
            st.error("Please enter both origin and destination.")
            return

        with st.spinner("🤖 Three AI agents are searching for the best options..."):
            try:
                request = TravelRequest(
                    origin=origin.upper().strip(),
                    destination=destination.upper().strip(),
                    departure_date=str(departure_date),
                    return_date=str(return_date) if return_date else None,
                    num_travelers=num_travelers,
                    cabin_class=CabinClass(cabin_class),
                    hotel_check_in=str(hotel_check_in),
                    hotel_check_out=str(hotel_check_out),
                    num_hotel_rooms=num_rooms,
                    need_car_rental=need_car,
                    car_category=CarCategory(car_category),
                    car_pickup_date=str(car_pickup) if need_car else None,
                    car_dropoff_date=str(car_dropoff) if need_car else None,
                    budget_usd=budget_usd if budget_usd > 0 else None,
                    special_requests=special_requests.strip() or None,
                )
                plan = run_planning_workflow(request=request, approved=False)
                st.session_state.plan = plan
                st.session_state.step = 2
                st.rerun()
            except Exception as exc:
                st.error(f"❌ Planning failed: {exc}")


# ===========================================================================
# STEP 2 – Review AI-Generated Itinerary
# ===========================================================================
def step_2_review():
    plan = st.session_state.plan
    if plan is None:
        st.warning("No plan found. Please go back to Step 1.")
        st.session_state.step = 1
        st.rerun()

    st.title("🔍 Your AI-Generated Travel Itinerary")
    st.markdown("""
<div class="disclaimer-box">
⚠️ <b>SIMULATED DATA:</b> All flight, hotel, and car options below are from mock datasets.
They do not reflect real availability or pricing. No booking has been made yet.
</div>
""", unsafe_allow_html=True)

    req = plan.travel_request

    # Trip overview
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Route", f"{req.origin} → {req.destination}")
    with col2:
        st.metric("Departure", req.departure_date)
    with col3:
        st.metric("Return", req.return_date or "One-way")
    with col4:
        st.metric("Travelers", req.num_travelers)

    st.divider()

    # --- Flight Results ---
    st.subheader("✈️ Flight Agent Results")
    if plan.flight:
        if plan.flight.error:
            st.warning(f"⚠️ Flight Agent: {plan.flight.error}")
        else:
            tabs_flight = st.tabs(["🌟 Recommended", "📋 All Options", "💭 Reasoning"])
            with tabs_flight[0]:
                if plan.flight.recommended_option:
                    fo = plan.flight.recommended_option
                    st.markdown(f"""
<div class="agent-card">
<b>{fo.airline}</b> {fo.flight_number}
<span class="simulated-badge">SIMULATED</span><br>
🛫 Departs: {fo.departure_datetime} &nbsp;|&nbsp; 🛬 Arrives: {fo.arrival_datetime}<br>
⏱️ Duration: {fo.duration_minutes // 60}h {fo.duration_minutes % 60}m &nbsp;|&nbsp;
💺 Cabin: {fo.cabin_class.value.replace('_',' ').title()}<br>
💰 ${fo.price_per_person_usd:,.2f}/person &nbsp;|&nbsp;
<b>Total: ${fo.total_price_usd:,.2f}</b> &nbsp;|&nbsp;
🪑 Seats available: {fo.seats_available}
</div>
""", unsafe_allow_html=True)

            with tabs_flight[1]:
                for opt in plan.flight.options:
                    marker = "⭐ " if opt.flight_id == (plan.flight.recommended_option.flight_id if plan.flight.recommended_option else None) else ""
                    st.markdown(f"""
<div class="agent-card">
{marker}<b>{opt.airline}</b> {opt.flight_number}
<span class="simulated-badge">SIMULATED</span><br>
Departs: {opt.departure_datetime} | ${opt.total_price_usd:,.2f} total
</div>
""", unsafe_allow_html=True)

            with tabs_flight[2]:
                st.info(plan.flight.reasoning or "No reasoning available.")

    # --- Hotel Results ---
    st.subheader("🏨 Hotel Agent Results")
    if plan.hotel:
        if plan.hotel.error:
            st.warning(f"⚠️ Hotel Agent: {plan.hotel.error}")
        else:
            tabs_hotel = st.tabs(["🌟 Recommended", "📋 All Options", "💭 Reasoning"])
            with tabs_hotel[0]:
                if plan.hotel.recommended_option:
                    ho = plan.hotel.recommended_option
                    st.markdown(f"""
<div class="agent-card">
<b>{ho.name}</b> {'⭐' * ho.star_rating}
<span class="simulated-badge">SIMULATED</span><br>
📍 {ho.address}<br>
📅 Check-in: {ho.check_in} &nbsp;|&nbsp; Check-out: {ho.check_out} &nbsp;|&nbsp;
{ho.num_nights} nights, {ho.num_rooms} room(s)<br>
🛎️ Amenities: {', '.join(ho.amenities[:6])}<br>
💰 ${ho.price_per_night_usd:,.2f}/night &nbsp;|&nbsp;
<b>Total: ${ho.total_price_usd:,.2f}</b>
</div>
""", unsafe_allow_html=True)

            with tabs_hotel[1]:
                for opt in plan.hotel.options:
                    marker = "⭐ " if opt.hotel_id == (plan.hotel.recommended_option.hotel_id if plan.hotel.recommended_option else None) else ""
                    st.markdown(f"""
<div class="agent-card">
{marker}<b>{opt.name}</b> {'⭐' * opt.star_rating}
<span class="simulated-badge">SIMULATED</span><br>
${opt.price_per_night_usd:,.2f}/night | {opt.num_nights} nights | Total: ${opt.total_price_usd:,.2f}
</div>
""", unsafe_allow_html=True)

            with tabs_hotel[2]:
                st.info(plan.hotel.reasoning or "No reasoning available.")

    # --- Car Rental Results ---
    if req.need_car_rental:
        st.subheader("🚗 Car Rental Agent Results")
        if plan.car:
            if plan.car.error:
                st.warning(f"⚠️ Car Agent: {plan.car.error}")
            else:
                tabs_car = st.tabs(["🌟 Recommended", "📋 All Options", "💭 Reasoning"])
                with tabs_car[0]:
                    if plan.car.recommended_option:
                        co = plan.car.recommended_option
                        st.markdown(f"""
<div class="agent-card">
<b>{co.provider}</b> – {co.model} ({co.category.value.title()})
<span class="simulated-badge">SIMULATED</span><br>
📅 Pickup: {co.pickup_date} &nbsp;|&nbsp; Drop-off: {co.dropoff_date} &nbsp;|&nbsp; {co.num_days} days<br>
🔧 Features: {', '.join(co.features[:5])}<br>
💰 ${co.price_per_day_usd:,.2f}/day &nbsp;|&nbsp;
<b>Total: ${co.total_price_usd:,.2f}</b>
</div>
""", unsafe_allow_html=True)

                with tabs_car[1]:
                    for opt in plan.car.options:
                        marker = "⭐ " if opt.car_id == (plan.car.recommended_option.car_id if plan.car.recommended_option else None) else ""
                        st.markdown(f"""
<div class="agent-card">
{marker}<b>{opt.provider}</b> {opt.model} ({opt.category.value})
<span class="simulated-badge">SIMULATED</span><br>
${opt.price_per_day_usd:,.2f}/day | {opt.num_days} days | Total: ${opt.total_price_usd:,.2f}
</div>
""", unsafe_allow_html=True)

                with tabs_car[2]:
                    st.info(plan.car.reasoning or "No reasoning available.")

    # --- Validation Summary ---
    st.divider()
    st.subheader("📊 Plan Validation")
    if plan.validation:
        v = plan.validation
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Estimated Total Cost", f"${v.total_cost_usd:,.2f} USD [SIMULATED]")
        with col_b:
            if req.budget_usd and v.within_budget is not None:
                budget_label = "✅ Within Budget" if v.within_budget else "❌ Over Budget"
                st.metric("Budget Status", budget_label)

        if v.warnings:
            for w in v.warnings:
                st.warning(f"⚠️ {w}")
        if not v.is_valid:
            for issue in v.issues:
                st.error(f"❌ {issue}")
        elif v.is_valid:
            st.success("✅ Plan validation passed.")

    st.divider()
    col_proceed, col_back = st.columns([3, 1])
    with col_proceed:
        if st.button("✅ Proceed to Approval →", use_container_width=True, type="primary"):
            st.session_state.step = 3
            st.rerun()
    with col_back:
        if st.button("← Back", use_container_width=True):
            st.session_state.step = 1
            st.rerun()


# ===========================================================================
# STEP 3 – Approval Gate
# ===========================================================================
def step_3_approve():
    plan = st.session_state.plan

    st.title("✅ Confirm Your Booking")
    st.markdown("""
<div class="disclaimer-box">
⚠️ <b>IMPORTANT – READ BEFORE CONFIRMING:</b><br>
Clicking "Confirm" below will create a <b>SIMULATED booking</b> using mock data only.<br>
<b>No real reservation will be made. No payment will be charged.</b><br>
This is a demonstration application. Real bookings require real travel APIs.
</div>
""", unsafe_allow_html=True)

    if plan and plan.validation:
        st.markdown(f"### 💰 Estimated Total: **${plan.validation.total_cost_usd:,.2f} USD** *(SIMULATED)*")

    st.markdown("### 📋 Summary")
    if plan:
        st.text(plan.summary)

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        if st.button(
            "🎉 Confirm Simulated Booking",
            use_container_width=True,
            type="primary",
            help="This will create a SIMULATED booking reference only.",
        ):
            with st.spinner("Processing simulated booking..."):
                try:
                    confirmed_plan = run_planning_workflow(
                        request=plan.travel_request, approved=True
                    )
                    st.session_state.plan = confirmed_plan
                    st.session_state.booking_confirmed = True
                    st.session_state.step = 4
                    st.rerun()
                except Exception as exc:
                    st.error(f"❌ Booking simulation failed: {exc}")

    with col2:
        if st.button("❌ Cancel – Start Over", use_container_width=True):
            st.session_state.step = 1
            st.session_state.plan = None
            st.rerun()


# ===========================================================================
# STEP 4 – Booking Confirmation
# ===========================================================================
def step_4_confirmation():
    plan = st.session_state.plan

    st.title("🎉 Simulated Booking Confirmed!")
    st.markdown("""
<div class="disclaimer-box">
⚠️ <b>REMINDER:</b> This is a <b>SIMULATED booking</b> using mock data.
No real reservation has been made. No payment has been charged.
</div>
""", unsafe_allow_html=True)

    if plan and plan.booking_reference:
        st.markdown(f"""
<div class="success-box">
✅ <b>Simulated Booking Reference: {plan.booking_reference}</b><br>
Status: {plan.status.value.upper()} [MOCK]<br><br>
In a real application, you would receive confirmation emails and actual booking details here.
</div>
""", unsafe_allow_html=True)

    if plan:
        st.markdown("### 📋 Full Itinerary Summary")
        st.text(plan.summary)

    st.divider()
    if st.button("🔄 Plan Another Trip", use_container_width=True, type="primary"):
        st.session_state.step = 1
        st.session_state.plan = None
        st.session_state.booking_confirmed = False
        st.rerun()


# ===========================================================================
# Router
# ===========================================================================
step = st.session_state.step
if step == 1:
    step_1_form()
elif step == 2:
    step_2_review()
elif step == 3:
    step_3_approve()
elif step == 4:
    step_4_confirmation()
else:
    st.session_state.step = 1
    st.rerun()
