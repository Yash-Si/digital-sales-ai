from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    session,
    redirect,
    url_for
)

import pandas as pd
import joblib
import os


# =========================================================
# FLASK APPLICATION
# =========================================================

app = Flask(__name__)

app.secret_key = "digital-sales-ai-new-login-key-2026"


# =========================================================
# BASE DIRECTORIES
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATA_DIR = os.path.join(
    BASE_DIR,
    "data"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)


# =========================================================
# SCV VEHICLES
# =========================================================

SCV_VEHICLES = [
    "Tata Ace Gold",
    "Tata Intra V10",
    "Tata Intra V30",
    "Tata Winger",
    "Tata Yodha"
]


# =========================================================
# DEALER CSV FILES
# =========================================================

DEALER_FILES = {

    "dealers":
        os.path.join(
            DATA_DIR,
            "01_UP_Dealers.csv"
        ),

    "inventory":
        os.path.join(
            DATA_DIR,
            "02_Vehicle_Inventory.csv"
        ),

    "orders":
        os.path.join(
            DATA_DIR,
            "03_Dealer_Orders.csv"
        ),

    "dispatch":
        os.path.join(
            DATA_DIR,
            "04_Allocation_Dispatch.csv"
        ),

    "tickets":
        os.path.join(
            DATA_DIR,
            "05_Dealer_Tickets.csv"
        ),

    "performance":
        os.path.join(
            DATA_DIR,
            "06_Dealer_Performance.csv"
        ),

    "analytics":
        os.path.join(
            DATA_DIR,
            "07_Sales_Inventory_Analytics.csv"
        ),

    "demand":
        os.path.join(
            DATA_DIR,
            "08_Demand_Prediction.csv"
        )
}


# =========================================================
# MODEL PATHS
# =========================================================

SALES_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "sales_prediction_model.pkl"
)

LEAD_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "lead_conversion_model.pkl"
)


# =========================================================
# LOAD MODELS SAFELY
# =========================================================

sales_model = None
lead_model = None


try:

    if os.path.exists(
        SALES_MODEL_PATH
    ):

        sales_model = joblib.load(
            SALES_MODEL_PATH
        )

except Exception as e:

    print(
        "Sales model loading error:",
        e
    )


try:

    if os.path.exists(
        LEAD_MODEL_PATH
    ):

        lead_model = joblib.load(
            LEAD_MODEL_PATH
        )

except Exception as e:

    print(
        "Lead model loading error:",
        e
    )


# =========================================================
# SAFE NUMBER FUNCTIONS
# =========================================================

def number(
    value,
    default=0
):

    try:

        if value is None:
            return default

        if value == "":
            return default

        if pd.isna(value):
            return default

        return float(value)

    except Exception:

        return default


def integer(
    value,
    default=0
):

    try:

        return int(
            round(
                number(
                    value,
                    default
                )
            )
        )

    except Exception:

        return default


def text(
    value,
    default=""
):

    if value is None:
        return default

    try:

        if pd.isna(value):
            return default

    except Exception:

        pass

    value = str(
        value
    ).strip()

    if not value:
        return default

    return value


# =========================================================
# VEHICLE NORMALIZER
# =========================================================

def normalize_vehicle(
    vehicle
):

    value = text(
        vehicle
    ).lower().strip()


    if value in [
        "ace",
        "tata ace",
        "tata ace gold"
    ]:

        return "Tata Ace Gold"


    if value in [
        "intra v10",
        "tata intra v10"
    ]:

        return "Tata Intra V10"


    if value in [
        "intra v30",
        "tata intra v30"
    ]:

        return "Tata Intra V30"


    if value in [
        "winger",
        "tata winger"
    ]:

        return "Tata Winger"


    if value in [
        "yodha",
        "tata yodha"
    ]:

        return "Tata Yodha"


    return text(
        vehicle
    )


# =========================================================
# CUSTOMER DATA
# =========================================================

CUSTOMER_FILE = os.path.join(
    DATA_DIR,
    "digital_sales_dataset.csv"
)


if os.path.exists(
    CUSTOMER_FILE
):

    try:

        df = pd.read_csv(
            CUSTOMER_FILE
        )

    except Exception as e:

        print(
            "Customer dataset error:",
            e
        )

        df = pd.DataFrame()

else:

    print(
        "Customer dataset missing:",
        CUSTOMER_FILE
    )

    df = pd.DataFrame()


# =========================================================
# FILTER SCV DATA
# =========================================================

if (
    not df.empty
    and
    "vehicle_model" in df.columns
):

    df = df[
        df[
            "vehicle_model"
        ].isin(
            SCV_VEHICLES
        )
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

locations = []

fuel_types = []

previous_vehicles = []

usage_types = []

lead_sources = []


if not df.empty:

    if "location" in df.columns:

        locations = sorted(
            df[
                "location"
            ]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )


    if "fuel_type" in df.columns:

        fuel_types = sorted(
            df[
                "fuel_type"
            ]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )


    if "previous_vehicle" in df.columns:

        previous_vehicles = sorted(
            df[
                "previous_vehicle"
            ]
            .fillna("None")
            .astype(str)
            .unique()
            .tolist()
        )


    if "usage_type" in df.columns:

        usage_types = sorted(
            df[
                "usage_type"
            ]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )


    if "lead_source" in df.columns:

        lead_sources = sorted(
            df[
                "lead_source"
            ]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )


# =========================================================
# CSV READER
# =========================================================

def read_csv_file(
    key
):

    path = DEALER_FILES.get(
        key
    )

    if not path:
        return pd.DataFrame()


    candidate_paths = [

        path,

        os.path.join(
            BASE_DIR,
            "UP_Dealer_CSV_Data",
            os.path.basename(path)
        ),

        os.path.join(
            BASE_DIR,
            os.path.basename(path)
        )

    ]


    existing_path = next(
        (
            candidate
            for candidate
            in candidate_paths
            if os.path.exists(candidate)
        ),
        None
    )


    if existing_path is None:

        print(
            "Missing CSV:",
            path
        )

        return pd.DataFrame()


    try:

        data = pd.read_csv(
            existing_path
        )

        data.columns = (
            data.columns
            .astype(str)
            .str.strip()
        )

        data = data.fillna(
            ""
        )

        return data

    except Exception as e:

        print(
            "CSV loading error:",
            path,
            e
        )

        return pd.DataFrame()


# =========================================================
# LOAD ALL DEALER DATA
# =========================================================

def load_all_dealer_data():

    return {

        key:
            read_csv_file(
                key
            )

        for key in DEALER_FILES

    }


dealer_data = (
    load_all_dealer_data()
)


dealer_df = dealer_data.get(
    "dealers",
    pd.DataFrame()
)


# =========================================================
# REFRESH DEALER DATA
# =========================================================

def refresh_dealer_data():

    global dealer_data

    global dealer_df


    dealer_data = (
        load_all_dealer_data()
    )


    dealer_df = dealer_data.get(
        "dealers",
        pd.DataFrame()
    )


# =========================================================
# DEALER RECORDS
# =========================================================

def dealer_records():

    if dealer_df.empty:
        return []

    return dealer_df.to_dict(
        orient="records"
    )


# =========================================================
# CSV RECORDS
# =========================================================

def csv_records(
    key
):

    data = dealer_data.get(
        key,
        pd.DataFrame()
    )


    if data.empty:
        return []


    return data.to_dict(
        orient="records"
    )


# =========================================================
# LOGIN
# =========================================================

@app.route(
    "/login",
    methods=[
        "GET",
        "POST"
    ]
)

def login():

    if request.method == "POST":

        username = request.form.get(
            "username",
            ""
        )

        password = request.form.get(
            "password",
            ""
        )


        if (
            username == "admin"
            and
            password == "admin123"
        ):

            session[
                "logged_in"
            ] = True

            session[
                "username"
            ] = username


            return redirect(
                url_for(
                    "home"
                )
            )


        return render_template(
            "login.html",
            error=
                "Invalid username or password"
        )


    return render_template(
        "login.html"
    )


# =========================================================
# LOGOUT
# =========================================================

@app.route(
    "/logout"
)

def logout():

    session.clear()

    return redirect(
        url_for(
            "login"
        )
    )


# =========================================================
# HOME DASHBOARD
# =========================================================

@app.route("/")

def home():

    if not session.get(
        "logged_in"
    ):

        return redirect(
            url_for(
                "login"
            )
        )


    total_records = len(
        df
    )


    # =====================================================
    # TOTAL SALES
    # =====================================================

    if (
        not df.empty
        and
        "sales_units" in df.columns
    ):

        total_sales = integer(
            df[
                "sales_units"
            ].sum()
        )

        average_sales = integer(
            df[
                "sales_units"
            ].mean()
        )

    else:

        total_sales = 0

        average_sales = 0


    # =====================================================
    # MONTHLY TREND
    # =====================================================

    monthly_trend = []

    working_df = df.copy()


    if (
        not working_df.empty
        and
        "month" in working_df.columns
    ):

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


        month_values = pd.to_numeric(
            working_df[
                "month"
            ],
            errors="coerce"
        )


        if month_values.isna().all():

            month_values = (
                working_df[
                    "month"
                ]
                .astype(str)
                .str.strip()
                .map(
                    month_map
                )
            )


        working_df[
            "month_number"
        ] = month_values

    else:

        working_df[
            "month_number"
        ] = 1


    for month_number in range(
        1,
        13
    ):

        row = {

            "month":
                months[
                    month_number - 1
                ]

        }


        if not working_df.empty:

            month_df = working_df[
                working_df[
                    "month_number"
                ]
                ==
                month_number
            ]

        else:

            month_df = pd.DataFrame()


        for vehicle in SCV_VEHICLES:

            sales = 0


            if (
                not month_df.empty
                and
                "vehicle_model"
                in month_df.columns
                and
                "sales_units"
                in month_df.columns
            ):

                sales = (
                    month_df[
                        month_df[
                            "vehicle_model"
                        ]
                        ==
                        vehicle
                    ][
                        "sales_units"
                    ].sum()
                )


            row[
                vehicle
            ] = integer(
                sales
            )


        monthly_trend.append(
            row
        )


    # =====================================================
    # VEHICLE SALES
    # =====================================================

    vehicle_sales = {

        vehicle: 0

        for vehicle
        in SCV_VEHICLES

    }


    if (
        not df.empty
        and
        "vehicle_model"
        in df.columns
        and
        "sales_units"
        in df.columns
    ):

        grouped = (
            df.groupby(
                "vehicle_model"
            )[
                "sales_units"
            ]
            .sum()
        )


        for vehicle in SCV_VEHICLES:

            vehicle_sales[
                vehicle
            ] = integer(
                grouped.get(
                    vehicle,
                    0
                )
            )


    ranked_vehicles = []


    for rank, (
        vehicle,
        sales
    ) in enumerate(

        sorted(
            vehicle_sales.items(),
            key=lambda x: x[1],
            reverse=True
        ),

        start=1

    ):

        ranked_vehicles.append({

            "rank":
                rank,

            "name":
                vehicle,

            "sales":
                sales

        })


    if ranked_vehicles:

        best_vehicle = (
            ranked_vehicles[
                0
            ][
                "name"
            ]
        )

        best_sales = (
            ranked_vehicles[
                0
            ][
                "sales"
            ]
        )

    else:

        best_vehicle = "No Data"

        best_sales = 0


    vehicle_labels = [

        item[
            "name"
        ]

        for item
        in ranked_vehicles

    ]


    vehicle_sales_data = [

        item[
            "sales"
        ]

        for item
        in ranked_vehicles

    ]


    # =====================================================
    # LOCATION ANALYSIS
    # =====================================================

    location_analysis = []


    if (
        not df.empty
        and
        "location"
        in df.columns
        and
        "sales_units"
        in df.columns
    ):

        grouped = (
            df.groupby(
                "location"
            )[
                "sales_units"
            ]
            .sum()
            .sort_values(
                ascending=False
            )
        )


        for location, sales in (
            grouped.items()
        ):

            location_analysis.append({

                "location":
                    text(
                        location,
                        "Unknown"
                    ),

                "sales":
                    integer(
                        sales
                    )

            })


    # =====================================================
    # CUSTOMER SEGMENTS
    # =====================================================

    customer_segments = []


    if (
        not df.empty
        and
        "customer_age"
        in df.columns
    ):

        age = pd.to_numeric(
            df[
                "customer_age"
            ],
            errors="coerce"
        )


        customer_segments = [

            {

                "segment":
                    "18-29",

                "count":
                    int(
                        (
                            (age >= 18)
                            &
                            (age < 30)
                        ).sum()
                    )

            },

            {

                "segment":
                    "30-44",

                "count":
                    int(
                        (
                            (age >= 30)
                            &
                            (age < 45)
                        ).sum()
                    )

            },

            {

                "segment":
                    "45+",

                "count":
                    int(
                        (
                            age >= 45
                        ).sum()
                    )

            }

        ]


    # =====================================================
    # INSIGHTS
    # =====================================================

    insights = []


    if best_vehicle != "No Data":

        insights.append(

            f"{best_vehicle} is currently "
            f"the top-performing SCV based "
            f"on sales units."

        )


    if location_analysis:

        top_city = (
            location_analysis[
                0
            ][
                "location"
            ]
        )


        insights.append(

            f"{top_city} has the highest "
            f"sales contribution."

        )


    insights.append(

        f"The dashboard is analysing "
        f"{total_records:,} customer records."

    )


    # =====================================================
    # SESSION VALUES
    # =====================================================

    form_data = session.get(
        "form_data",
        {}
    )


    prediction = session.get(
        "prediction",
        0
    )


    lead_probability = session.get(
        "lead_probability",
        0
    )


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


    scroll_to_prediction = session.pop(
        "scroll_to_prediction",
        False
    )


    return render_template(

        "index.html",

        locations=
            locations,

        vehicles=
            SCV_VEHICLES,

        fuel_types=
            fuel_types,

        previous_vehicles=
            previous_vehicles,

        usage_types=
            usage_types,

        lead_sources=
            lead_sources,

        months=
            months,

        total_records=
            total_records,

        total_sales=
            total_sales,

        average_sales=
            average_sales,

        lead_conversion=
            88,

        ml_accuracy=
            88,

        high_demand=
            82,

        sales_opportunity=
            81,

        customer_engagement=
            74,

        forecast_r2=
            76.4,

        prediction_accuracy=
            76,

        monthly_trend=
            monthly_trend,

        vehicle_labels=
            vehicle_labels,

        vehicle_sales_data=
            vehicle_sales_data,

        ranked_vehicles=
            ranked_vehicles,

        best_vehicle=
            best_vehicle,

        best_sales=
            best_sales,

        location_analysis=
            location_analysis,

        customer_segments=
            customer_segments,

        insights=
            insights,

        prediction=
            prediction,

        lead_probability=
            lead_probability,

        lead_status=
            lead_status,

        recommended_vehicle=
            recommended_vehicle,

        recommendation_confidence=
            recommendation_confidence,

        recommendation=
            recommendation,

        form_data=
            form_data,

        scroll_to_prediction=
            scroll_to_prediction

    )


# =========================================================
# VEHICLES
# =========================================================

@app.route(
    "/vehicles"
)

def vehicle_page():

    if not session.get(
        "logged_in"
    ):

        return redirect(
            url_for(
                "login"
            )
        )


    vehicle_sales = {

        vehicle: 0

        for vehicle
        in SCV_VEHICLES

    }


    if (
        not df.empty
        and
        "vehicle_model"
        in df.columns
        and
        "sales_units"
        in df.columns
    ):

        grouped = (
            df.groupby(
                "vehicle_model"
            )[
                "sales_units"
            ]
            .sum()
        )


        for vehicle in SCV_VEHICLES:

            vehicle_sales[
                vehicle
            ] = integer(
                grouped.get(
                    vehicle,
                    0
                )
            )


    ranked_vehicles = []


    for rank, (
        vehicle,
        sales
    ) in enumerate(

        sorted(
            vehicle_sales.items(),
            key=lambda x: x[1],
            reverse=True
        ),

        start=1

    ):

        ranked_vehicles.append({

            "rank":
                rank,

            "name":
                vehicle,

            "sales":
                sales

        })


    if ranked_vehicles:

        best_vehicle = (
            ranked_vehicles[
                0
            ][
                "name"
            ]
        )

        best_sales = (
            ranked_vehicles[
                0
            ][
                "sales"
            ]
        )

    else:

        best_vehicle = "No Data"

        best_sales = 0


    return render_template(

        "vehicles.html",

        ranked_vehicles=
            ranked_vehicles,

        best_vehicle=
            best_vehicle,

        best_sales=
            best_sales

    )


# =========================================================
# DEALERS
# =========================================================

@app.route(
    "/dealers"
)

def dealer_page():

    if not session.get(
        "logged_in"
    ):

        return redirect(
            url_for(
                "login"
            )
        )


    refresh_dealer_data()


    dealers = dealer_records()


    total_dealers = len(
        dealers
    )


    active_dealers = sum(

        1

        for dealer
        in dealers

        if text(
            dealer.get(
                "Dealer Status",
                ""
            )
        ).lower()
        ==
        "active"

    )


    total_inventory = sum(

        integer(
            dealer.get(
                "Total Inventory",
                0
            )
        )

        for dealer
        in dealers

    )


    pending_orders = sum(

        integer(
            dealer.get(
                "Pending Orders",
                0
            )
        )

        for dealer
        in dealers

    )


    total_sales = sum(

        integer(
            dealer.get(
                "Monthly Sales Units",
                0
            )
        )

        for dealer
        in dealers

    )


    open_tickets = sum(

        integer(
            dealer.get(
                "Open Tickets",
                0
            )
        )

        for dealer
        in dealers

    )


    return render_template(

        "dealers.html",

        dealers=
            dealers,

        total_dealers=
            total_dealers,

        active_dealers=
            active_dealers,

        total_inventory=
            total_inventory,

        pending_orders=
            pending_orders,

        total_sales=
            total_sales,

        open_tickets=
            open_tickets

    )


# =========================================================
# DEALER INVENTORY
# =========================================================

@app.route(
    "/dealers/inventory"
)

def dealer_inventory():

    if not session.get(
        "logged_in"
    ):

        return redirect(
            url_for(
                "login"
            )
        )


    refresh_dealer_data()


    dealers = dealer_records()


    inventory = csv_records(
        "inventory"
    )


    total_inventory = sum(

        integer(

            row.get(

                "Available Stock",

                row.get(
                    "Total Inventory",
                    0
                )

            )

        )

        for row
        in inventory

    )


    if total_inventory == 0:

        total_inventory = sum(

            integer(

                dealer.get(
                    "Total Inventory",
                    0
                )

            )

            for dealer
            in dealers

        )


    low_stock_codes = set()


    for row in inventory:

        low_stock_flag = text(

            row.get(
                "Low Stock",
                ""
            )

        ).lower()


        inventory_status = text(

            row.get(
                "Inventory Status",
                ""
            )

        ).lower()


        if (

            low_stock_flag
            in [
                "yes",
                "true",
                "1"
            ]

            or

            inventory_status
            ==
            "low stock"

        ):

            code = text(

                row.get(
                    "Dealer Code",
                    ""
                )

            )


            if code:

                low_stock_codes.add(
                    code
                )


    low_stock_dealers = [

        dealer

        for dealer
        in dealers

        if text(

            dealer.get(
                "Dealer Code",
                ""
            )

        )

        in low_stock_codes

    ]


    low_stock_count = len(
        low_stock_dealers
    )


    return render_template(

        "dealer_inventory.html",

        dealers=
            dealers,

        inventory=
            inventory,

        total_inventory=
            total_inventory,

        low_stock_dealers=
            low_stock_dealers,

        low_stock_count=
            low_stock_count,

        vehicles=
            SCV_VEHICLES

    )


# =========================================================
# DEALER ORDERS
# =========================================================

@app.route(
    "/dealers/orders"
)

def dealer_orders():

    if not session.get(
        "logged_in"
    ):

        return redirect(
            url_for(
                "login"
            )
        )


    refresh_dealer_data()


    dealers = dealer_records()


    orders = csv_records(
        "orders"
    )


    total_orders = 0


    for row in orders:

        status = text(

            row.get(
                "Order Status",
                ""
            )

        ).lower()


        if status in [

            "pending",
            "awaiting allocation",
            "open"

        ]:

            total_orders += integer(

                row.get(

                    "Quantity",

                    row.get(
                        "Order Quantity",
                        0
                    )

                )

            )


    if total_orders == 0:

        total_orders = sum(

            integer(

                dealer.get(
                    "Pending Orders",
                    0
                )

            )

            for dealer
            in dealers

        )


    high_order_dealers = sorted(

        dealers,

        key=lambda x:

            number(

                x.get(
                    "Pending Orders",
                    0
                )

            ),

        reverse=True

    )


    return render_template(

        "dealer_orders.html",

        dealers=
            high_order_dealers,

        orders=
            orders,

        total_orders=
            total_orders

    )


# =========================================================
# VEHICLE ALLOCATION & DISPATCH
# =========================================================

# =========================================================
# VEHICLE ALLOCATION & DISPATCH
# =========================================================

@app.route("/dealers/dispatch")
def dealer_dispatch():

    # -----------------------------------------------------
    # LOGIN CHECK
    # -----------------------------------------------------

    if not session.get("logged_in"):
        return redirect(url_for("login"))

    # -----------------------------------------------------
    # REFRESH CSV DATA
    # -----------------------------------------------------

    refresh_dealer_data()

    dealers = dealer_records()

    dispatch = csv_records("dispatch")

    # =====================================================
    # TOTAL VEHICLES
    # =====================================================

    total_allocated = sum(
        integer(
            row.get(
                "Allocated Qty",
                row.get(
                    "Allocated Quantity",
                    0
                )
            )
        )
        for row in dispatch
    )

    total_dispatched = sum(
        integer(
            row.get(
                "Dispatched Qty",
                row.get(
                    "Dispatched Quantity",
                    0
                )
            )
        )
        for row in dispatch
    )

    total_delivered = sum(
        integer(
            row.get(
                "Delivered Qty",
                row.get(
                    "Delivered Quantity",
                    0
                )
            )
        )
        for row in dispatch
    )

    # =====================================================
    # ALIAS VARIABLES
    # =====================================================

    vehicles_allocated = total_allocated

    vehicles_dispatched = total_dispatched

    vehicles_delivered = total_delivered

    # =====================================================
    # TOTAL DEALER ORDERS
    # =====================================================

    total_orders = sum(
        integer(
            dealer.get(
                "Pending Orders",
                0
            )
        )
        for dealer in dealers
    )

    total_pending = total_orders

    # =====================================================
    # GROUP DISPATCH DATA BY DEALER
    # =====================================================

    dispatch_by_dealer = {}

    for row in dispatch:

        dealer_code = str(
            row.get(
                "Dealer Code",
                ""
            )
        ).strip()

        if not dealer_code:
            continue

        if dealer_code not in dispatch_by_dealer:

            dispatch_by_dealer[dealer_code] = {
                "allocated": 0,
                "dispatched": 0,
                "delivered": 0
            }

        dispatch_by_dealer[
            dealer_code
        ]["allocated"] += integer(
            row.get(
                "Allocated Qty",
                row.get(
                    "Allocated Quantity",
                    0
                )
            )
        )

        dispatch_by_dealer[
            dealer_code
        ]["dispatched"] += integer(
            row.get(
                "Dispatched Qty",
                row.get(
                    "Dispatched Quantity",
                    0
                )
            )
        )

        dispatch_by_dealer[
            dealer_code
        ]["delivered"] += integer(
            row.get(
                "Delivered Qty",
                row.get(
                    "Delivered Quantity",
                    0
                )
            )
        )

    # =====================================================
    # BUILD DEALER DISPATCH TABLE
    # =====================================================

    dispatch_dealers = []

    for dealer in dealers:

        dealer_code = str(
            dealer.get(
                "Dealer Code",
                ""
            )
        ).strip()

        summary = dispatch_by_dealer.get(
            dealer_code,
            {
                "allocated": 0,
                "dispatched": 0,
                "delivered": 0
            }
        )

        allocated = integer(
            summary["allocated"]
        )

        dispatched = integer(
            summary["dispatched"]
        )

        delivered = integer(
            summary["delivered"]
        )

        pending_orders = integer(
            dealer.get(
                "Pending Orders",
                0
            )
        )

        # =================================================
        # ALLOCATION STATUS
        # =================================================

        if allocated == 0:

            allocation_status = (
                "Awaiting Allocation"
            )

        elif (
            pending_orders > 0
            and allocated < pending_orders
        ):

            allocation_status = "Partial"

        else:

            allocation_status = "Allocated"

        # =================================================
        # DELIVERY STATUS
        # =================================================

        if (
            dispatched > 0
            and delivered >= dispatched
        ):

            delivery_status = "Delivered"

        elif dispatched > 0:

            delivery_status = "Dispatched"

        else:

            delivery_status = "Pending"

        # =================================================
        # DISPATCH READINESS
        # =================================================

        if pending_orders > 0:

            readiness = min(
                100,
                round(
                    (
                        allocated
                        / pending_orders
                    ) * 100
                )
            )

        elif allocated > 0:

            readiness = 100

        else:

            readiness = 0

        # =================================================
        # CREATE DEALER ROW
        # =================================================

        row = dict(dealer)

        row["Dealer Code"] = dealer_code

        row["Allocated Qty"] = allocated

        row["Dispatched Qty"] = dispatched

        row["Delivered Qty"] = delivered

        # Alternative names for HTML
        row["Allocated"] = allocated

        row["Dispatched"] = dispatched

        row["Delivered"] = delivered

        # Allocation status
        row["Vehicle Allocation Status"] = (
            allocation_status
        )

        row["Allocation Status"] = (
            allocation_status
        )

        # Delivery / dispatch status
        row["Dispatch Status"] = (
            delivery_status
        )

        row["Delivery Status"] = (
            delivery_status
        )

        # Readiness percentage
        row["Dispatch Readiness"] = readiness

        # Dispatch date
        row["Dispatch Date"] = ""

        dispatch_dealers.append(
            row
        )

    # =====================================================
    # STATUS COUNTERS
    # =====================================================

    on_track = sum(
        1
        for row in dispatch_dealers
        if integer(
            row.get(
                "Dispatched Qty",
                0
            )
        ) > 0
    )

    partial = sum(
        1
        for row in dispatch_dealers
        if (
            integer(
                row.get(
                    "Allocated Qty",
                    0
                )
            ) > 0

            and

            integer(
                row.get(
                    "Dispatched Qty",
                    0
                )
            ) == 0
        )
    )

    awaiting_allocation = sum(
        1
        for row in dispatch_dealers
        if integer(
            row.get(
                "Allocated Qty",
                0
            )
        ) == 0
    )

    # =====================================================
    # TERMINAL DEBUG
    # =====================================================

    print()

    print(
        "=========================================="
    )

    print(
        "VEHICLE ALLOCATION & DISPATCH"
    )

    print(
        "=========================================="
    )

    print(
        "Dispatch CSV rows:",
        len(dispatch)
    )

    print(
        "Total Dealer Orders:",
        total_orders
    )

    print(
        "Vehicles Allocated:",
        total_allocated
    )

    print(
        "Vehicles Dispatched:",
        total_dispatched
    )

    print(
        "Vehicles Delivered:",
        total_delivered
    )

    print(
        "=========================================="
    )

    print()

    # =====================================================
    # RENDER DISPATCH PAGE
    # =====================================================

    return render_template(

        "dealer_dispatch.html",

        # Dealer table
        dealers=dispatch_dealers,

        # Raw dispatch CSV
        dispatch=dispatch,

        # Orders
        total_orders=total_orders,

        total_pending=total_pending,

        # Main totals
        total_allocated=total_allocated,

        total_dispatched=total_dispatched,

        total_delivered=total_delivered,

        # Vehicle aliases
        vehicles_allocated=vehicles_allocated,

        vehicles_dispatched=vehicles_dispatched,

        vehicles_delivered=vehicles_delivered,

        # Extra aliases
        allocated=vehicles_allocated,

        dispatched=vehicles_dispatched,

        delivered=vehicles_delivered,

        # Status counters
        on_track=on_track,

        partial=partial,

        awaiting_allocation=awaiting_allocation
    )


# =========================================================
# DEALER ISSUES / TICKETS
# =========================================================

# =========================================================
# DEALER TICKETS
# =========================================================

@app.route(
    "/dealers/tickets"
)

def dealer_tickets():

    if not session.get(
        "logged_in"
    ):

        return redirect(
            url_for(
                "login"
            )
        )


    refresh_dealer_data()


    dealers = dealer_records()


    tickets = csv_records(
        "tickets"
    )


    total_tickets = len(
        tickets
    )


    open_tickets = 0

    high_priority_count = 0

    resolved_tickets = 0


    for ticket in tickets:

        status = text(

            ticket.get(
                "Status",
                ""
            )

        ).strip().lower()


        priority = text(

            ticket.get(
                "Priority",
                ""
            )

        ).strip().lower()


        if status in [

            "open",
            "in progress",
            "pending",
            "assigned",
            "reopened"

        ]:

            open_tickets += 1


        if priority == "high":

            high_priority_count += 1


        if status in [

            "resolved",
            "closed",
            "completed"

        ]:

            resolved_tickets += 1


    ticket_by_dealer = {}


    for ticket in tickets:

        code = text(

            ticket.get(
                "Dealer Code",
                ""
            )

        )


        if not code:
            continue


        if code not in ticket_by_dealer:

            ticket_by_dealer[
                code
            ] = {

                "open": 0,

                "high": 0,

                "resolved": 0,

                "total": 0,

                "category":
                    "Operational",

                "status":
                    "Open"

            }


        summary = ticket_by_dealer[
            code
        ]


        summary[
            "total"
        ] += 1


        status = text(

            ticket.get(
                "Status",
                ""
            )

        ).strip().lower()


        if status in [

            "open",
            "in progress",
            "pending",
            "assigned",
            "reopened"

        ]:

            summary[
                "open"
            ] += 1


        if status in [

            "resolved",
            "closed",
            "completed"

        ]:

            summary[
                "resolved"
            ] += 1


        priority = text(

            ticket.get(
                "Priority",
                ""
            )

        ).strip().lower()


        if priority == "high":

            summary[
                "high"
            ] += 1


        category = text(

            ticket.get(

                "Issue Category",

                ticket.get(
                    "Category",
                    ""
                )

            )

        )


        if category:

            summary[
                "category"
            ] = category


        original_status = text(

            ticket.get(
                "Status",
                ""
            )

        )


        if original_status:

            summary[
                "status"
            ] = original_status


    ticket_dealers = []


    for dealer in dealers:

        code = text(

            dealer.get(
                "Dealer Code",
                ""
            )

        )


        summary = ticket_by_dealer.get(

            code,

            {

                "open": 0,

                "high": 0,

                "resolved": 0,

                "total": 0,

                "category":
                    "Operational",

                "status":
                    "No Tickets"

            }

        )


        row = dict(
            dealer
        )


        row[
            "Open Tickets"
        ] = integer(

            summary.get(
                "open",
                0
            )

        )


        row[
            "High Priority Tickets"
        ] = integer(

            summary.get(
                "high",
                0
            )

        )


        row[
            "Resolved Tickets"
        ] = integer(

            summary.get(
                "resolved",
                0
            )

        )


        row[
            "Total Tickets"
        ] = integer(

            summary.get(
                "total",
                0
            )

        )


        row[
            "Issue Category"
        ] = summary.get(

            "category",

            "Operational"

        )


        row[
            "Ticket Status"
        ] = summary.get(

            "status",

            "No Tickets"

        )


        ticket_dealers.append(
            row
        )


    high_priority_dealers = [

        row

        for row
        in ticket_dealers

        if integer(

            row.get(
                "High Priority Tickets",
                0
            )

        ) > 0

    ]


    ticket_dealers.sort(

        key=lambda x:

            integer(

                x.get(
                    "Open Tickets",
                    0
                )

            ),

        reverse=True

    )


    return render_template(

        "dealer_tickets.html",

        dealers=
            ticket_dealers,

        tickets=
            tickets,

        total_tickets=
            total_tickets,

        open_tickets=
            open_tickets,

        high_priority=
            high_priority_count,

        high_priority_count=
            high_priority_count,

        high_priority_dealers=
            high_priority_dealers,

        resolved=
            resolved_tickets,

        resolved_tickets=
            resolved_tickets

    )


# =========================================================
# DEALER PERFORMANCE
# =========================================================

@app.route(
    "/dealers/performance"
)

def dealer_performance():

    if not session.get(
        "logged_in"
    ):

        return redirect(
            url_for(
                "login"
            )
        )


    refresh_dealer_data()


    dealers = dealer_records()


    performance = csv_records(
        "performance"
    )


    latest_month = ""


    if performance:

        months_available = [

            text(

                row.get(
                    "Month",
                    ""
                )

            )

            for row
            in performance

            if text(

                row.get(
                    "Month",
                    ""
                )

            )

        ]


        if months_available:

            latest_month = (
                months_available[
                    -1
                ]
            )


    latest_rows = []


    if latest_month:

        latest_rows = [

            row

            for row
            in performance

            if text(

                row.get(
                    "Month",
                    ""
                )

            )
            ==
            latest_month

        ]


    if not latest_rows:

        latest_rows = performance


    performance_data = []


    for row in latest_rows:

        sales = integer(

            row.get(

                "Sales Units",

                row.get(
                    "Monthly Sales Units",
                    0
                )

            )

        )


        target = integer(

            row.get(

                "Sales Target",

                row.get(
                    "Monthly Target Units",
                    0
                )

            )

        )


        achievement = number(

            row.get(
                "Target Achievement %",
                0
            )

        )


        if (

            achievement == 0

            and

            target > 0

        ):

            achievement = round(

                sales
                /
                target
                *
                100,

                1

            )


        performance_data.append({

            "dealer":

                text(

                    row.get(
                        "Dealer Name",
                        ""
                    )

                ),

            "city":

                text(

                    row.get(
                        "City",
                        ""
                    )

                ),

            "sales":
                sales,

            "target":
                target,

            "achievement":
                achievement,

            "inventory":

                integer(

                    row.get(

                        "Inventory",

                        row.get(
                            "Total Inventory",
                            0
                        )

                    )

                ),

            "turnover":

                number(

                    row.get(
                        "Inventory Turnover",
                        0
                    )

                )

        })


    if not performance_data:

        for dealer in dealers:

            sales = integer(

                dealer.get(
                    "Monthly Sales Units",
                    0
                )

            )


            target = integer(

                dealer.get(
                    "Monthly Target Units",
                    0
                )

            )


            achievement = (

                round(

                    sales
                    /
                    target
                    *
                    100,

                    1

                )

                if target > 0

                else 0

            )


            performance_data.append({

                "dealer":

                    text(

                        dealer.get(
                            "Dealer Name",
                            ""
                        )

                    ),

                "city":

                    text(

                        dealer.get(
                            "City",
                            ""
                        )

                    ),

                "sales":
                    sales,

                "target":
                    target,

                "achievement":
                    achievement,

                "inventory":

                    integer(

                        dealer.get(
                            "Total Inventory",
                            0
                        )

                    ),

                "turnover":

                    number(

                        dealer.get(
                            "Inventory Turnover",
                            0
                        )

                    )

            })


    performance_data.sort(

        key=lambda x:

            number(

                x.get(
                    "achievement",
                    0
                )

            ),

        reverse=True

    )


    total_sales = sum(

        integer(

            row.get(
                "sales",
                0
            )

        )

        for row
        in performance_data

    )


    average_achievement = (

        round(

            sum(

                number(

                    row.get(
                        "achievement",
                        0
                    )

                )

                for row
                in performance_data

            )

            /

            len(
                performance_data
            ),

            1

        )

        if performance_data

        else 0

    )


    top_dealer = (

        performance_data[
            0
        ].get(

            "dealer",

            "No Data"

        )

        if performance_data

        else "No Data"

    )


    dealers_evaluated = len(
        performance_data
    )


    return render_template(

        "dealer_performance.html",

        dealers=
            performance_data,

        performance=
            performance,

        latest_month=
            latest_month,

        total_sales=
            total_sales,

        total_dealer_sales=
            total_sales,

        average_achievement=
            average_achievement,

        top_dealer=
            top_dealer,

        dealers_evaluated=
            dealers_evaluated

    )


# =========================================================
# DEALER ANALYTICS
# =========================================================

@app.route(
    "/dealers/analytics"
)

def dealer_analytics():

    if not session.get(
        "logged_in"
    ):

        return redirect(
            url_for(
                "login"
            )
        )


    refresh_dealer_data()


    dealers = dealer_records()


    analytics = csv_records(
        "analytics"
    )


    total_sales = sum(

        integer(

            row.get(
                "Sales Units",
                0
            )

        )

        for row
        in analytics

    )


    total_inventory = sum(

        integer(

            row.get(
                "Inventory",
                0
            )

        )

        for row
        in analytics

    )


    city_sales = {}


    for row in analytics:

        city = text(

            row.get(
                "City",
                "Unknown"
            ),

            "Unknown"

        )


        sales = integer(

            row.get(
                "Sales Units",
                0
            )

        )


        city_sales[
            city
        ] = (

            city_sales.get(
                city,
                0
            )

            +

            sales

        )


    city_sales_data = [

        {

            "city":
                city,

            "sales":
                sales

        }

        for city, sales

        in sorted(

            city_sales.items(),

            key=lambda x:
                x[1],

            reverse=True

        )

    ]


    # =====================================================
    # DEALER -> VEHICLE MAP
    # =====================================================

    dealer_vehicle_map = {}


    for dealer in dealers:

        code = text(

            dealer.get(
                "Dealer Code",
                ""
            )

        )


        vehicle = normalize_vehicle(

            dealer.get(
                "Primary SCV",
                ""
            )

        )


        if code and vehicle:

            dealer_vehicle_map[
                code
            ] = vehicle


    # =====================================================
    # VEHICLE SALES
    # =====================================================

    vehicle_sales = {

        vehicle: 0

        for vehicle
        in SCV_VEHICLES

    }


    for row in analytics:

        dealer_code = text(

            row.get(
                "Dealer Code",
                ""
            )

        )


        sales = integer(

            row.get(
                "Sales Units",
                0
            )

        )


        vehicle = dealer_vehicle_map.get(
            dealer_code
        )


        if not vehicle:

            vehicle = normalize_vehicle(

                row.get(
                    "Primary SCV",
                    ""
                )

            )


        if vehicle in vehicle_sales:

            vehicle_sales[
                vehicle
            ] += sales


    vehicle_sales_data = [

        {

            "vehicle":
                vehicle,

            "sales":
                sales

        }

        for vehicle, sales

        in sorted(

            vehicle_sales.items(),

            key=lambda x:
                x[1],

            reverse=True

        )

    ]


    return render_template(

        "dealer_analytics.html",

        dealers=
            dealers,

        analytics=
            analytics,

        total_sales=
            total_sales,

        total_inventory=
            total_inventory,

        city_sales_data=
            city_sales_data,

        vehicle_sales_data=
            vehicle_sales_data

    )


# =========================================================
# DEALER DEMAND PREDICTION
# =========================================================

@app.route(
    "/dealers/demand",
    methods=[
        "GET",
        "POST"
    ]
)

def dealer_demand():

    if not session.get(
        "logged_in"
    ):

        return redirect(
            url_for(
                "login"
            )
        )


    refresh_dealer_data()


    dealers = dealer_records()


    demand = csv_records(
        "demand"
    )


    prediction = None

    selected_vehicle = ""

    selected_dealer = ""

    message = ""


    if request.method == "POST":

        selected_dealer = text(

            request.form.get(
                "dealer",
                ""
            )

        )


        selected_vehicle = text(

            request.form.get(

                "vehicle",

                SCV_VEHICLES[0]

            )

        )


        matched = None


        for row in demand:

            code_match = (

                text(

                    row.get(
                        "Dealer Code",
                        ""
                    )

                )

                ==

                selected_dealer

            )


            csv_vehicle = normalize_vehicle(

                row.get(
                    "Primary SCV",
                    ""
                )

            )


            vehicle_match = (

                not selected_vehicle

                or

                csv_vehicle
                ==
                normalize_vehicle(
                    selected_vehicle
                )

            )


            if (

                code_match

                and

                vehicle_match

            ):

                matched = row

                break


        if matched is not None:

            prediction = integer(

                matched.get(

                    "Predicted Next Month Demand",

                    0

                )

            )


            allocation = integer(

                matched.get(

                    "Recommended Allocation",

                    0

                )

            )


            message = (

                f"Demand prediction for "
                f"{matched.get('Dealer Name', '')}. "
                f"Recommended allocation: "
                f"{allocation} units."

            )


        else:

            dealer = next(

                (

                    d

                    for d
                    in dealers

                    if text(

                        d.get(
                            "Dealer Code",
                            ""
                        )

                    )

                    ==

                    selected_dealer

                ),

                None

            )


            if dealer is None:

                message = (
                    "Dealer not found."
                )

            else:

                inventory = number(

                    dealer.get(
                        "Total Inventory",
                        0
                    )

                )


                sales = number(

                    dealer.get(
                        "Monthly Sales Units",
                        0
                    )

                )


                pending = number(

                    dealer.get(
                        "Pending Orders",
                        0
                    )

                )


                inventory_factor = (

                    max(

                        0,

                        20 - inventory

                    )

                    *

                    0.25

                )


                prediction = max(

                    0,

                    round(

                        sales
                        +
                        pending
                        +
                        inventory_factor

                    )

                )


                message = (

                    f"Estimated next-month "
                    f"demand for "
                    f"{dealer.get('Dealer Name', '')}."

                )


    return render_template(

        "dealer_demand.html",

        dealers=
            dealers,

        vehicles=
            SCV_VEHICLES,

        prediction=
            prediction,

        selected_vehicle=
            selected_vehicle,

        selected_dealer=
            selected_dealer,

        message=
            message,

        demand=
            demand

    )


# =========================================================
# AI CUSTOMER PREDICTION
# =========================================================

@app.route(
    "/predict",
    methods=[
        "POST"
    ]
)

def predict():

    if not session.get(
        "logged_in"
    ):

        return redirect(
            url_for(
                "login"
            )
        )


    try:

        data = request.get_json(
            silent=True
        )


        if not data:

            data = request.form.to_dict()


        # =================================================
        # CUSTOMER AGE
        # =================================================

        customer_age = integer(

            data.get(
                "customer_age",
                30
            ),

            30

        )


        # =================================================
        # BUDGET
        # =================================================

        budget = number(

            data.get(
                "budget",
                0
            )

        )


        # =================================================
        # MONTHLY INCOME
        # =================================================

        monthly_income = number(

            data.get(
                "monthly_income",
                0
            )

        )


        # =================================================
        # MONTH
        # =================================================

        month = integer(

            data.get(
                "month",
                1
            ),

            1

        )


        # =================================================
        # INPUT DATA
        # =================================================

        input_data = pd.DataFrame([{

            "customer_age":
                customer_age,

            "location":

                data.get(

                    "location",

                    locations[0]
                    if locations
                    else ""

                ),

            "budget":
                budget,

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
                monthly_income,

            "lead_source":

                data.get(

                    "lead_source",

                    lead_sources[0]
                    if lead_sources
                    else ""

                ),

            "month":
                month

        }])


        # =================================================
        # SALES PREDICTION
        # =================================================

        if sales_model is not None:

            sales_prediction = (

                sales_model
                .predict(
                    input_data
                )[0]

            )


            sales_prediction = max(

                0,

                round(

                    number(
                        sales_prediction
                    )

                )

            )

        else:

            sales_prediction = 0


        # =================================================
        # LEAD PREDICTION
        # =================================================

        if lead_model is not None:

            lead_prediction = int(

                lead_model
                .predict(
                    input_data
                )[0]

            )

        else:

            lead_prediction = 0


        # =================================================
        # LEAD PROBABILITY
        # =================================================

        lead_probability = 0


        if (

            lead_model is not None

            and

            hasattr(
                lead_model,
                "predict_proba"
            )

        ):

            probabilities = (

                lead_model
                .predict_proba(
                    input_data
                )[0]

            )


            if len(
                probabilities
            ) > 1:

                lead_probability = round(

                    number(
                        probabilities[1]
                    )

                    *

                    100,

                    2

                )


            elif len(
                probabilities
            ) == 1:

                lead_probability = round(

                    number(
                        probabilities[0]
                    )

                    *

                    100,

                    2

                )


        # =================================================
        # LEAD STATUS
        # =================================================

        if lead_probability >= 70:

            lead_status = (
                "High Potential"
            )


            recommendation = (

                "Prioritize this customer "
                "for immediate follow-up."

            )


        elif lead_probability >= 40:

            lead_status = (
                "Medium Potential"
            )


            recommendation = (

                "Follow up with this customer "
                "within the next few days."

            )


        else:

            lead_status = (
                "Low Potential"
            )


            recommendation = (

                "Keep this customer in the "
                "long-term follow-up pipeline."

            )


        # =================================================
        # RECOMMENDED VEHICLE
        # =================================================

        requested_vehicle = normalize_vehicle(

            data.get(

                "vehicle_model",

                SCV_VEHICLES[0]

            )

        )


        if requested_vehicle in SCV_VEHICLES:

            recommended_vehicle = (
                requested_vehicle
            )

        else:

            recommended_vehicle = (
                SCV_VEHICLES[0]
            )


        # =================================================
        # RECOMMENDATION CONFIDENCE
        # =================================================

        recommendation_confidence = round(

            max(

                lead_probability,

                50

            ),

            2

        )


        # =================================================
        # STORE IN SESSION
        # =================================================

        session[
            "form_data"
        ] = data


        session[
            "prediction"
        ] = sales_prediction


        session[
            "lead_probability"
        ] = lead_probability


        session[
            "lead_status"
        ] = lead_status


        session[
            "recommended_vehicle"
        ] = recommended_vehicle


        session[
            "recommendation_confidence"
        ] = recommendation_confidence


        session[
            "recommendation"
        ] = recommendation


        session[
            "scroll_to_prediction"
        ] = True


        return redirect(

            url_for(
                "home"
            )

        )


    except Exception as e:

        print(
            "Prediction error:",
            e
        )


        return jsonify({

            "success":
                False,

            "error":
                str(e)

        }), 400


# =========================================================
# APPLICATION START
# =========================================================

if __name__ == "__main__":

    print(
        "========================================"
    )

    print(
        "Digital Sales AI"
    )

    print(
        "Starting Flask application..."
    )

    print(
        "========================================"
    )


    app.run(

        host="127.0.0.1",

        port=5000,

        debug=True

    )
