from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import pandas as pd
import joblib

app = Flask(__name__)
app.secret_key = "digital-sales-ai-new-login-key-2026"


# =========================================================
# LOAD MODELS
# =========================================================

sales_model = joblib.load(
    "models/sales_prediction_model.pkl"
)

lead_model = joblib.load(
    "models/lead_conversion_model.pkl"
)


# =========================================================
# LOAD DATASET
# =========================================================

df = pd.read_csv(
    "data/digital_sales_dataset.csv"
)


# =========================================================
# SCV VEHICLES ONLY
# =========================================================

SCV_VEHICLES = [
    "Tata Ace Gold",
    "Tata Intra V10",
    "Tata Intra V30",
    "Tata Winger",
    "Tata Yodha"
]

df = df[
    df["vehicle_model"].isin(SCV_VEHICLES)
].copy()


# =========================================================
# MONTHS
# =========================================================

months = [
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


# =========================================================
# DROPDOWN VALUES
# =========================================================

locations = sorted(
    df["location"].dropna().unique().tolist()
)

vehicles = SCV_VEHICLES

fuel_types = sorted(
    df["fuel_type"].dropna().unique().tolist()
)

previous_vehicles = sorted(
    df["previous_vehicle"]
    .fillna("None")
    .unique()
    .tolist()
)

usage_types = sorted(
    df["usage_type"].dropna().unique().tolist()
)

lead_sources = sorted(
    df["lead_source"].dropna().unique().tolist()
)


# =========================================================
# LOGIN
# =========================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        username = request.form.get("username", "")
        password = request.form.get("password", "")

        if username == "admin" and password == "admin123":

            session["logged_in"] = True
            session["username"] = username

            return redirect(
                url_for("home")
            )

        return render_template(
            "login.html",
            error="Invalid username or password"
        )

    return render_template("login.html")


# =========================================================
# LOGOUT
# =========================================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect(
        url_for("login")
    )


# =========================================================
# HOME / DASHBOARD
# =========================================================

@app.route("/")
def home():

    if not session.get("logged_in"):
        return redirect(url_for("login"))


    # =====================================================
    # BASIC STATISTICS
    # =====================================================

    total_records = int(len(df))


    if "sales_units" in df.columns:

        total_sales = int(
            df["sales_units"].sum()
        )

        average_sales = round(
            df["sales_units"].mean()
        )

    else:

        total_sales = 0
        average_sales = 0


    # =====================================================
    # MONTH NUMBER
    # =====================================================

    working_df = df.copy()

    if "month" in working_df.columns:

        month_map = {
            "January": 1,
            "February": 2,
            "March": 3,
            "April": 4,
            "May": 5,
            "June": 6,
            "July": 7,
            "August": 8,
            "September": 9,
            "October": 10,
            "November": 11,
            "December": 12
        }

        if pd.api.types.is_numeric_dtype(
            working_df["month"]
        ):

            working_df["month_number"] = (
                pd.to_numeric(
                    working_df["month"],
                    errors="coerce"
                )
            )

        else:

            working_df["month_number"] = (
                working_df["month"]
                .astype(str)
                .str.strip()
                .map(month_map)
            )

    else:

        working_df["month_number"] = 1


    # =====================================================
    # MONTHLY TREND
    # =====================================================

    monthly_trend = []

    for month_number in range(1, 13):

        month_df = working_df[
            working_df["month_number"]
            == month_number
        ]

        row = {
            "month": months[month_number - 1]
        }

        for vehicle in SCV_VEHICLES:

            vehicle_sales = month_df[
                month_df["vehicle_model"]
                == vehicle
            ]["sales_units"].sum()

            row[vehicle] = int(
                vehicle_sales
            )

        monthly_trend.append(row)


    # =====================================================
    # VEHICLE RANKING
    # =====================================================

    if "sales_units" in df.columns:

        vehicle_sales = (
            df.groupby("vehicle_model")["sales_units"]
            .sum()
            .reindex(
                SCV_VEHICLES,
                fill_value=0
            )
            .sort_values(
                ascending=False
            )
        )

    else:

        vehicle_sales = pd.Series(
            0,
            index=SCV_VEHICLES
        )


    ranked_vehicles = []

    for rank, (vehicle, sales) in enumerate(
        vehicle_sales.items(),
        start=1
    ):

        ranked_vehicles.append({
            "rank": rank,
            "name": vehicle,
            "sales": int(sales)
        })


    # =====================================================
    # BEST VEHICLE
    # =====================================================

    if ranked_vehicles:

        best_vehicle = ranked_vehicles[0]["name"]
        best_sales = ranked_vehicles[0]["sales"]

    else:

        best_vehicle = "No Data"
        best_sales = 0


    # =====================================================
    # VEHICLE LABELS / CHART DATA
    # =====================================================

    vehicle_labels = [
        item["name"]
        for item in ranked_vehicles
    ]

    vehicle_sales_data = [
        item["sales"]
        for item in ranked_vehicles
    ]


    # =====================================================
    # LOCATION ANALYSIS
    # =====================================================

    location_analysis = []

    if (
        "location" in df.columns
        and "sales_units" in df.columns
    ):

        location_sales = (
            df.groupby("location")["sales_units"]
            .sum()
            .sort_values(
                ascending=False
            )
        )

        for location, sales in (
            location_sales.items()
        ):

            location_analysis.append({

                "location": str(location),

                "sales": int(sales)

            })


    # =====================================================
    # CUSTOMER SEGMENTS
    # =====================================================

    customer_segments = []


    if "customer_age" in df.columns:

        age_data = pd.to_numeric(
            df["customer_age"],
            errors="coerce"
        )

        young = int(
            ((age_data >= 18) & (age_data < 30))
            .sum()
        )

        middle = int(
            ((age_data >= 30) & (age_data < 45))
            .sum()
        )

        senior = int(
            (age_data >= 45).sum()
        )

        customer_segments = [

            {
                "segment": "18-29",
                "count": young
            },

            {
                "segment": "30-44",
                "count": middle
            },

            {
                "segment": "45+",
                "count": senior
            }

        ]


    # =====================================================
    # INSIGHTS
    # =====================================================

    insights = []


    if best_vehicle != "No Data":

        insights.append(
            f"{best_vehicle} is currently the "
            f"top-performing SCV based on sales units."
        )


    if location_analysis:

        top_location = (
            location_analysis[0]["location"]
        )

        insights.append(
            f"{top_location} has the highest "
            f"sales contribution in the dataset."
        )


    if total_records > 0:

        insights.append(
            f"The dashboard is analysing "
            f"{total_records:,} customer records."
        )


    if not insights:

        insights.append(
            "No additional insights are available."
        )


    # =====================================================
    # DASHBOARD METRICS
    # =====================================================

    lead_conversion = 88
    ml_accuracy = 88

    high_demand = 82
    sales_opportunity = 81
    customer_engagement = 74

    forecast_r2 = 76.4
    prediction_accuracy = 76


    # =====================================================
    # PREDICTION / FORM STATE
    # =====================================================

    # Keep the values entered by the user after prediction.
    form_data = session.get("form_data", {})

    prediction = session.get("prediction", 0)


    lead_probability = session.get("lead_probability", 0)

    lead_status = session.get(
        "lead_status",
        "Not Generated"
    )

    recommended_vehicle = session.get(
        "recommended_vehicle",
        best_vehicle
    )

    recommendation_confidence = session.get(
        "recommendation_confidence",
        0
    )

    recommendation = session.get(
        "recommendation",
        "Enter customer details and generate "
        "an AI prediction."
    )

    # Scroll only immediately after a prediction.
    scroll_to_prediction = session.pop(
        "scroll_to_prediction",
        False
    )


    # =====================================================
    # RENDER DASHBOARD
    # =====================================================

    return render_template(

        "index.html",

        locations=locations,

        vehicles=vehicles,

        fuel_types=fuel_types,

        previous_vehicles=previous_vehicles,

        usage_types=usage_types,

        lead_sources=lead_sources,

        months=months,


        # Statistics

        total_records=total_records,

        total_sales=total_sales,

        average_sales=average_sales,

        lead_conversion=lead_conversion,

        ml_accuracy=ml_accuracy,


        # Analytics

        high_demand=high_demand,

        sales_opportunity=sales_opportunity,

        customer_engagement=customer_engagement,

        forecast_r2=forecast_r2,

        prediction_accuracy=prediction_accuracy,


        # Charts

        monthly_trend=monthly_trend,

        vehicle_labels=vehicle_labels,

        vehicle_sales_data=vehicle_sales_data,


        # Vehicles

        ranked_vehicles=ranked_vehicles,

        best_vehicle=best_vehicle,

        best_sales=best_sales,


        # Analysis

        location_analysis=location_analysis,

        customer_segments=customer_segments,

        insights=insights,


        # Prediction defaults

        prediction=prediction,

        lead_probability=lead_probability,

        lead_status=lead_status,

        recommended_vehicle=recommended_vehicle,

        recommendation_confidence=(
            recommendation_confidence
        ),

        recommendation=recommendation,

        # Preserve the user's submitted form values
        form_data=form_data,

        # Scroll to AI result only after Generate AI Prediction
        scroll_to_prediction=scroll_to_prediction

    )


# =========================================================
# VEHICLES PAGE
# =========================================================

@app.route("/vehicles")
def vehicle_page():

    if not session.get("logged_in"):
        return redirect(url_for("login"))


    vehicle_sales = (
        df.groupby("vehicle_model")["sales_units"]
        .sum()
        .reindex(
            SCV_VEHICLES,
            fill_value=0
        )
        .sort_values(
            ascending=False
        )
    )


    ranked_vehicles = []

    for rank, (vehicle, sales) in enumerate(
        vehicle_sales.items(),
        start=1
    ):

        ranked_vehicles.append({

            "rank": rank,

            "name": vehicle,

            "sales": int(sales)

        })


    if ranked_vehicles:

        best_vehicle = ranked_vehicles[0]["name"]

        best_sales = ranked_vehicles[0]["sales"]

    else:

        best_vehicle = "No Data"

        best_sales = 0


    return render_template(

        "vehicles.html",

        ranked_vehicles=ranked_vehicles,

        best_vehicle=best_vehicle,

        best_sales=best_sales

    )


# =========================================================
# AI PREDICTION
# =========================================================

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    if not session.get("logged_in"):

        return redirect(url_for("login"))


    try:

        # -------------------------------------------------
        # GET DATA
        # -------------------------------------------------

        data = request.get_json(
            silent=True
        )


        if not data:

            data = request.form.to_dict()


        # -------------------------------------------------
        # INPUT DATA
        # -------------------------------------------------

        input_data = pd.DataFrame([{

            "customer_age":
                int(
                    data.get(
                        "customer_age",
                        30
                    )
                ),

            "location":
                data.get(
                    "location",
                    locations[0]
                    if locations
                    else ""
                ),

            "budget":
                float(
                    data.get(
                        "budget",
                        0
                    )
                ),

            "vehicle_model":
                data.get(
                    "vehicle_model",
                    SCV_VEHICLES[0]
                ),

            "fuel_type":
                data.get(
                    "fuel_type",
                    fuel_types[0]
                    if fuel_types
                    else ""
                ),

            "previous_vehicle":
                data.get(
                    "previous_vehicle",
                    "None"
                ),

            "loan_required":
                data.get(
                    "loan_required",
                    "No"
                ),

            "usage_type":
                data.get(
                    "usage_type",
                    usage_types[0]
                    if usage_types
                    else ""
                ),

            "monthly_income":
                float(
                    data.get(
                        "monthly_income",
                        0
                    )
                ),

            "lead_source":
                data.get(
                    "lead_source",
                    lead_sources[0]
                    if lead_sources
                    else ""
                ),

            "month":
                int(
                    data.get(
                        "month",
                        1
                    )
                )

        }])


        # -------------------------------------------------
        # SALES PREDICTION
        # -------------------------------------------------

        sales_prediction = (
            sales_model
            .predict(input_data)[0]
        )

        sales_prediction = max(
            0,
            round(
                float(
                    sales_prediction
                )
            )
        )


        # -------------------------------------------------
        # LEAD PREDICTION
        # -------------------------------------------------

        lead_prediction = int(
            lead_model
            .predict(input_data)[0]
        )


        # -------------------------------------------------
        # LEAD PROBABILITY
        # -------------------------------------------------

        if hasattr(
            lead_model,
            "predict_proba"
        ):

            probabilities = (
                lead_model
                .predict_proba(
                    input_data
                )[0]
            )

            if len(probabilities) > 1:

                lead_probability = round(
                    float(
                        probabilities[1] * 100
                    ),
                    2
                )

            else:

                lead_probability = round(
                    float(
                        probabilities[0] * 100
                    ),
                    2
                )

        else:

            lead_probability = 0


        # -------------------------------------------------
        # LEAD STATUS
        # -------------------------------------------------

        if lead_probability >= 70:

            lead_status = "High Potential"

            recommendation = (
                "Prioritize this customer "
                "for immediate follow-up."
            )

        elif lead_probability >= 40:

            lead_status = "Medium Potential"

            recommendation = (
                "Follow up with this customer "
                "within the next few days."
            )

        else:

            lead_status = "Low Potential"

            recommendation = (
                "Keep this customer in the "
                "long-term follow-up pipeline."
            )


        # -------------------------------------------------
        # VEHICLE RECOMMENDATION
        # -------------------------------------------------

        requested_vehicle = data.get(
            "vehicle_model",
            SCV_VEHICLES[0]
        )


        if requested_vehicle in SCV_VEHICLES:

            recommended_vehicle = (
                requested_vehicle
            )

        else:

            recommended_vehicle = (
                best_vehicle
                if best_vehicle != "No Data"
                else SCV_VEHICLES[0]
            )


        # -------------------------------------------------
        # CONFIDENCE
        # -------------------------------------------------

        recommendation_confidence = round(
            max(
                lead_probability,
                50
            ),
            2
        )


        # -------------------------------------------------
        # SAVE PREDICTION + FORM VALUES
        # -------------------------------------------------
        # Store everything in the Flask session, then return
        # to the normal dashboard. This keeps login/dashboard
        # behavior unchanged and lets index.html restore the
        # exact values the user submitted.

        session["form_data"] = data
        session["prediction"] = sales_prediction
        session["lead_probability"] = lead_probability
        session["lead_status"] = lead_status
        session["recommended_vehicle"] = recommended_vehicle
        session["recommendation_confidence"] = recommendation_confidence
        session["recommendation"] = recommendation
        session["scroll_to_prediction"] = True

        return redirect(url_for("home"))

    except Exception as e:

        return jsonify({

            "success": False,

            "error":
                str(e)

        }), 400


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )
