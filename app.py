from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

# ============================================================
# LOAD ML MODELS
# ============================================================

sales_model = joblib.load("models/sales_prediction_model.pkl")
lead_model = joblib.load("models/lead_conversion_model.pkl")

# ============================================================
# LOAD THE SAME CSV FILE USED BY YOUR EXISTING CODE
# ============================================================

df = pd.read_csv("data/digital_sales_dataset.csv")

# ============================================================
# ONLY SMALL COMMERCIAL VEHICLES
# ============================================================

SCV_VEHICLES = [
    "Tata Ace Gold",
    "Tata Intra V10",
    "Tata Intra V30",
    "Tata Yodha",
    "Tata Winger"
]

df = df[df["vehicle_model"].isin(SCV_VEHICLES)].copy()

# ============================================================
# BASIC VALUES
# ============================================================

locations = sorted(df["location"].dropna().unique().tolist())
vehicles = SCV_VEHICLES
fuel_types = sorted(df["fuel_type"].dropna().unique().tolist())
previous_vehicles = sorted(
    df["previous_vehicle"].fillna("None").replace("", "None").unique().tolist()
)
usage_types = sorted(df["usage_type"].dropna().unique().tolist())
lead_sources = sorted(df["lead_source"].dropna().unique().tolist())

MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"
]

# ============================================================
# ANALYTICS
# ============================================================

def build_analytics():
    total_records = len(df)
    total_sales = int(df["sales_units"].sum())
    average_sales = round(float(df["sales_units"].mean()), 1)

    if "lead_converted" in df.columns:
        lead_conversion = round(float(df["lead_converted"].mean() * 100), 1)
    else:
        lead_conversion = 0

    # Vehicle ranking
    vehicle_sales = (
        df.groupby("vehicle_model")["sales_units"]
        .sum()
        .reindex(SCV_VEHICLES, fill_value=0)
        .sort_values(ascending=False)
    )

    ranked_vehicles = [
        {
            "rank": i,
            "name": vehicle,
            "sales": int(sales)
        }
        for i, (vehicle, sales) in enumerate(vehicle_sales.items(), start=1)
    ]

    best_vehicle = ranked_vehicles[0]["name"] if ranked_vehicles else "No Data"
    best_sales = ranked_vehicles[0]["sales"] if ranked_vehicles else 0

    # Monthly trend
    monthly_by_vehicle = (
        df.groupby(["month", "vehicle_model"])["sales_units"]
        .sum()
        .reset_index()
    )

    monthly_trend = []
    for month_no in range(1, 13):
        row = {"month": MONTHS[month_no - 1]}
        for vehicle in SCV_VEHICLES:
            values = monthly_by_vehicle[
                (monthly_by_vehicle["month"] == month_no)
                & (monthly_by_vehicle["vehicle_model"] == vehicle)
            ]["sales_units"]
            row[vehicle] = int(values.iloc[0]) if not values.empty else 0
        monthly_trend.append(row)

    # Best vehicle by location
    location_vehicle = (
        df.groupby(["location", "vehicle_model"])["sales_units"]
        .sum()
        .reset_index()
    )

    location_analysis = []
    for location in sorted(df["location"].dropna().unique()):
        temp = location_vehicle[location_vehicle["location"] == location]
        if temp.empty:
            continue
        top = temp.sort_values("sales_units", ascending=False).iloc[0]
        location_analysis.append({
            "location": location,
            "vehicle": top["vehicle_model"],
            "sales": int(top["sales_units"])
        })

    # Customer segmentation
    income_q1 = df["monthly_income"].quantile(0.33)
    income_q2 = df["monthly_income"].quantile(0.66)

    def segment(income):
        if income >= income_q2:
            return "High Value"
        elif income >= income_q1:
            return "Medium Value"
        return "Low Value"

    segment_counts = (
        df["monthly_income"]
        .apply(segment)
        .value_counts()
        .reindex(["High Value", "Medium Value", "Low Value"], fill_value=0)
    )

    customer_segments = [
        {
            "name": name,
            "count": int(count),
            "percentage": round(float(count / total_records * 100), 1)
        }
        for name, count in segment_counts.items()
    ]

    # AI-style data insights
    insights = [
        f"{best_vehicle} is the top-selling SCV with {best_sales:,} total units in the dataset.",
        f"{ranked_vehicles[1]['name']} is the second-highest selling SCV with {ranked_vehicles[1]['sales']:,} units."
        if len(ranked_vehicles) > 1 else "Vehicle ranking is available from the SCV dataset.",
    ]

    if location_analysis:
        top_market = max(location_analysis, key=lambda x: x["sales"])
        insights.append(
            f"{top_market['location']} has the strongest market opportunity for {top_market['vehicle']}."
        )

    if lead_conversion:
        insights.append(
            f"Overall lead conversion in the dataset is approximately {lead_conversion}%."
        )

    return {
        "total_records": total_records,
        "total_sales": total_sales,
        "average_sales": average_sales,
        "lead_conversion": lead_conversion,
        "ranked_vehicles": ranked_vehicles,
        "best_vehicle": best_vehicle,
        "best_sales": best_sales,
        "monthly_trend": monthly_trend,
        "months": MONTHS,
        "location_analysis": location_analysis,
        "customer_segments": customer_segments,
        "insights": insights,
    }


def page_data():
    data = build_analytics()
    data.update({
        "locations": locations,
        "vehicles": vehicles,
        "fuel_types": fuel_types,
        "previous_vehicles": previous_vehicles,
        "usage_types": usage_types,
        "lead_sources": lead_sources,
    })
    return data


# ============================================================
# HOME
# ============================================================

@app.route("/")
def home():
    return render_template("index.html", **page_data())


# ============================================================
# VEHICLE PERFORMANCE PAGE
# ============================================================

@app.route("/vehicles")
def vehicle_page():
    data = build_analytics()
    return render_template(
        "vehicles.html",
        ranked_vehicles=data["ranked_vehicles"],
        best_vehicle=data["best_vehicle"],
        best_sales=data["best_sales"]
    )


# ============================================================
# AI PREDICTION
# ============================================================

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)

        if data is None:
            data = request.form

        input_data = pd.DataFrame([{
            "customer_age": int(data["customer_age"]),
            "location": data["location"],
            "budget": float(data["budget"]),
            "vehicle_model": data["vehicle_model"],
            "fuel_type": data["fuel_type"],
            "previous_vehicle": data.get("previous_vehicle") or "None",
            "loan_required": data["loan_required"],
            "usage_type": data["usage_type"],
            "monthly_income": float(data["monthly_income"]),
            "lead_source": data["lead_source"],
            "month": int(data["month"])
        }])

        sales_prediction = max(
            0,
            round(float(sales_model.predict(input_data)[0]))
        )

        lead_prediction = int(lead_model.predict(input_data)[0])

        probabilities = lead_model.predict_proba(input_data)[0]
        conversion_probability = round(float(probabilities[1] * 100), 2)

        if conversion_probability >= 70:
            priority = "HIGH"
            lead_status = "Likely"
            recommendation = "Contact this customer as soon as possible."
        elif conversion_probability >= 40:
            priority = "MEDIUM"
            lead_status = "Potential"
            recommendation = "Follow up with this customer soon."
        else:
            priority = "LOW"
            lead_status = "Low Probability"
            recommendation = "Keep this customer in the follow-up pipeline."

        # Data-driven vehicle recommendation
        vehicle_scores = {}
        for vehicle in SCV_VEHICLES:
            subset = df[df["vehicle_model"] == vehicle]
            if subset.empty:
                continue

            score = 0

            budget_distance = abs(
                subset["budget"].median() - float(data["budget"])
            )
            score += max(
                0,
                40 - (budget_distance / max(float(data["budget"]), 1)) * 40
            )

            if data["usage_type"] in subset["usage_type"].astype(str).values:
                score += 20

            if data["location"] in subset["location"].astype(str).values:
                score += 20

            score += min(
                20,
                float(subset["sales_units"].mean()) /
                max(float(df["sales_units"].mean()), 1) * 20
            )

            vehicle_scores[vehicle] = score

        if vehicle_scores:
            recommended_vehicle = max(
                vehicle_scores,
                key=vehicle_scores.get
            )
            recommendation_confidence = round(
                min(98, max(55, vehicle_scores[recommended_vehicle])),
                1
            )
        else:
            recommended_vehicle = best_vehicle
            recommendation_confidence = 0

        response = {
            "success": True,
            "sales_prediction": sales_prediction,
            "lead_prediction": lead_prediction,
            "conversion_probability": conversion_probability,
            "priority": priority,
            "lead_status": lead_status,
            "recommendation": recommendation,
            "recommended_vehicle": recommended_vehicle,
            "recommendation_confidence": recommendation_confidence
        }

        if request.is_json:
            return jsonify(response)

        return render_template(
            "index.html",
            **page_data(),
            prediction=sales_prediction,
            lead_probability=conversion_probability,
            lead_status=lead_status,
            priority=priority,
            recommendation=recommendation,
            recommended_vehicle=recommended_vehicle,
            recommendation_confidence=recommendation_confidence
        )

    except Exception as e:
        if request.is_json:
            return jsonify({
                "success": False,
                "error": str(e)
            }), 400

        return render_template(
            "index.html",
            **page_data(),
            error=str(e)
        )


if __name__ == "__main__":
    print("=" * 60)
    print("DIGITAL SALES AI")
    print("Records:", len(df))
    print("SCV Vehicles:", sorted(df["vehicle_model"].unique().tolist()))
    print("=" * 60)
    app.run(debug=True)