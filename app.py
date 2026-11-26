import streamlit as st
import pandas as pd
import numpy as np
import joblib


# =========================================================
# Page Configuration
# =========================================================

st.set_page_config(
    page_title="Hotel Booking Cancellation Predictor",
    page_icon="🏨",
    layout="wide"
)


# =========================================================
# Load Model and Preprocessing
# =========================================================

@st.cache_resource
def load_artifacts():
    return joblib.load("hotel_cancellation_model.pkl")


try:
    artifacts = load_artifacts()

    model = artifacts["model"]
    country_frequency = artifacts["country_frequency"]
    hotel_encoder = artifacts["hotel_encoder"]
    feature_columns = artifacts["feature_columns"]

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# =========================================================
# Header
# =========================================================

st.title("🏨 Hotel Booking Cancellation Predictor")

st.write(
    "Enter the booking details below to predict "
    "whether the reservation is likely to be canceled."
)

st.divider()


# =========================================================
# Input Form
# =========================================================

with st.form("booking_form"):

    st.subheader("📅 Booking Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        hotel = st.selectbox(
            "Hotel",
            ["City Hotel", "Resort Hotel"]
        )

        lead_time = st.number_input(
            "Lead Time (days)",
            min_value=0,
            max_value=1000,
            value=100
        )

        arrival_date_year = st.selectbox(
            "Arrival Year",
            [2015, 2016, 2017]
        )

    with col2:

        arrival_date_month = st.selectbox(
            "Arrival Month",
            [
                "January",
                "February",
                "March",
                "April",
                "May",
                "June",
                "July",
                "August",
                "September",
                "October",
                "November",
                "December"
            ]
        )

        arrival_date_week_number = st.number_input(
            "Arrival Week Number",
            min_value=1,
            max_value=53,
            value=27
        )

        arrival_date_day_of_month = st.number_input(
            "Arrival Day",
            min_value=1,
            max_value=31,
            value=15
        )

    with col3:

        stays_in_weekend_nights = st.number_input(
            "Weekend Nights",
            min_value=0,
            max_value=20,
            value=1
        )

        stays_in_week_nights = st.number_input(
            "Week Nights",
            min_value=0,
            max_value=50,
            value=3
        )

        adults = st.number_input(
            "Adults",
            min_value=0,
            max_value=10,
            value=2
        )


    # =====================================================
    # Guests
    # =====================================================

    st.subheader("👨‍👩‍👧 Guest Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        children = st.number_input(
            "Children",
            min_value=0.0,
            max_value=10.0,
            value=0.0
        )

    with col2:

        meal = st.selectbox(
            "Meal",
            [
                "BB",
                "HB",
                "FB",
                "SC",
                "Undefined"
            ]
        )

    with col3:

        country = st.text_input(
            "Country Code",
            value="PRT"
        )


    # =====================================================
    # Booking Details
    # =====================================================

    st.subheader("📊 Booking Details")

    col1, col2, col3 = st.columns(3)

    with col1:

        market_segment = st.selectbox(
            "Market Segment",
            [
                "Online TA",
                "Offline TA/TO",
                "Groups",
                "Direct",
                "Corporate",
                "Complementary",
                "Aviation",
                "Undefined"
            ]
        )

    with col2:

        distribution_channel = st.selectbox(
            "Distribution Channel",
            [
                "TA/TO",
                "Direct",
                "Corporate",
                "GDS",
                "Undefined"
            ]
        )

    with col3:

        is_repeated_guest = st.selectbox(
            "Repeated Guest",
            [0, 1]
        )


    col1, col2, col3 = st.columns(3)

    with col1:

        previous_cancellations = st.number_input(
            "Previous Cancellations",
            min_value=0,
            max_value=50,
            value=0
        )

    with col2:

        previous_bookings_not_canceled = st.number_input(
            "Previous Bookings Not Canceled",
            min_value=0,
            max_value=100,
            value=0
        )

    with col3:

        booking_changes = st.number_input(
            "Booking Changes",
            min_value=0,
            max_value=50,
            value=0
        )


    # =====================================================
    # Room & Payment
    # =====================================================

    st.subheader("🛏️ Room & Payment")

    col1, col2, col3 = st.columns(3)

    with col1:

        reserved_room_type = st.selectbox(
            "Reserved Room Type",
            list("ABCDEFGH")
        )

    with col2:

        assigned_room_type = st.selectbox(
            "Assigned Room Type",
            list("ABCDEFGH")
        )

    with col3:

        deposit_type = st.selectbox(
            "Deposit Type",
            [
                "No Deposit",
                "Non Refund",
                "Refundable"
            ]
        )


    # =====================================================
    # Customer & Pricing
    # =====================================================

    st.subheader("👤 Customer & Pricing")

    col1, col2, col3 = st.columns(3)

    with col1:

        days_in_waiting_list = st.number_input(
            "Days in Waiting List",
            min_value=0,
            max_value=400,
            value=0
        )

    with col2:

        customer_type = st.selectbox(
            "Customer Type",
            [
                "Transient",
                "Transient-Party",
                "Contract",
                "Group"
            ]
        )

    with col3:

        adr = st.number_input(
            "Average Daily Rate (ADR)",
            min_value=0.0,
            max_value=10000.0,
            value=100.0
        )


    # =====================================================
    # Special Requests
    # =====================================================

    st.subheader("🚗 Special Requests")

    col1, col2 = st.columns(2)

    with col1:

        required_car_parking_spaces = st.number_input(
            "Required Car Parking Spaces",
            min_value=0,
            max_value=10,
            value=0
        )

    with col2:

        total_of_special_requests = st.number_input(
            "Total Special Requests",
            min_value=0,
            max_value=10,
            value=0
        )


    st.write("")

    submitted = st.form_submit_button(
        "🔮 Predict Cancellation",
        use_container_width=True
    )


# =========================================================
# Prediction
# =========================================================

if submitted:

    # -----------------------------------------------------
    # Create DataFrame
    # -----------------------------------------------------

    input_data = pd.DataFrame({

        "hotel": [hotel],

        "lead_time": [lead_time],

        "arrival_date_year": [
            arrival_date_year
        ],

        "arrival_date_month": [
            arrival_date_month
        ],

        "arrival_date_week_number": [
            arrival_date_week_number
        ],

        "arrival_date_day_of_month": [
            arrival_date_day_of_month
        ],

        "stays_in_weekend_nights": [
            stays_in_weekend_nights
        ],

        "stays_in_week_nights": [
            stays_in_week_nights
        ],

        "adults": [adults],

        "children": [children],

        "meal": [meal],

        "country": [country],

        "market_segment": [
            market_segment
        ],

        "distribution_channel": [
            distribution_channel
        ],

        "is_repeated_guest": [
            is_repeated_guest
        ],

        "previous_cancellations": [
            previous_cancellations
        ],

        "previous_bookings_not_canceled": [
            previous_bookings_not_canceled
        ],

        "reserved_room_type": [
            reserved_room_type
        ],

        "assigned_room_type": [
            assigned_room_type
        ],

        "booking_changes": [
            booking_changes
        ],

        "deposit_type": [
            deposit_type
        ],

        # The original model contains agent.
        # We use 0 because the user does not enter it.
        "agent": [0],

        "days_in_waiting_list": [
            days_in_waiting_list
        ],

        "customer_type": [
            customer_type
        ],

        "adr": [adr],

        "required_car_parking_spaces": [
            required_car_parking_spaces
        ],

        "total_of_special_requests": [
            total_of_special_requests
        ]
    })


    # -----------------------------------------------------
    # Clean Object Columns
    # -----------------------------------------------------

    object_columns = input_data.select_dtypes(
        include="object"
    ).columns

    for col in object_columns:

        input_data[col] = (
            input_data[col]
            .astype(str)
            .str.strip()
            .str.lower()
            .str.title()
        )


    # -----------------------------------------------------
    # Missing Values
    # -----------------------------------------------------

    input_data["country"] = input_data[
        "country"
    ].fillna("Unknown")

    input_data["children"] = input_data[
        "children"
    ].fillna(0)

    input_data["agent"] = input_data[
        "agent"
    ].fillna(0)


    # -----------------------------------------------------
    # Country Frequency Encoding
    # -----------------------------------------------------

    input_data["country"] = (
        input_data["country"]
        .map(country_frequency)
        .fillna(0)
    )


    # -----------------------------------------------------
    # Hotel Label Encoding
    # -----------------------------------------------------

    try:

        input_data["hotel"] = (
            hotel_encoder.transform(
                input_data["hotel"]
            )
        )

    except ValueError:

        st.error(
            "Invalid hotel value."
        )

        st.stop()


    # -----------------------------------------------------
    # One-Hot Encoding
    # -----------------------------------------------------

    categorical_columns = [
        "arrival_date_month",
        "meal",
        "market_segment",
        "distribution_channel",
        "reserved_room_type",
        "assigned_room_type",
        "deposit_type",
        "customer_type"
    ]

    input_data = pd.get_dummies(
        input_data,
        columns=categorical_columns,
        drop_first=True,
        dtype=int
    )


    # -----------------------------------------------------
    # Match Training Features
    # -----------------------------------------------------

    input_data = input_data.reindex(
        columns=feature_columns,
        fill_value=0
    )


    # -----------------------------------------------------
    # Prediction
    # -----------------------------------------------------

    try:

        prediction = model.predict(
            input_data
        )[0]

        probability = model.predict_proba(
            input_data
        )[0][1]


        st.divider()

        st.subheader("🎯 Prediction Result")


        if prediction == 1:

            st.error(
                "🔴 The booking is likely to be CANCELED."
            )

        else:

            st.success(
                "🟢 The booking is likely to be NOT CANCELED."
            )


        st.metric(
            "Cancellation Probability",
            f"{probability * 100:.2f}%"
        )


        st.progress(
            float(probability)
        )


    except Exception as e:

        st.error(
            f"Prediction failed: {e}"
        )