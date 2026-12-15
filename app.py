
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import numpy as np
import os
import cv2
from datetime import timedelta

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Shelf Sense AI",
    page_icon="🛒",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
    /* Main page: light background with consistently dark, readable text */
    .stApp, [data-testid="stAppViewContainer"] {
        background-color: #F5F7F3;
        color: #172B24;
    }

    .main .block-container,
    [data-testid="stMain"] {
        color: #172B24;
    }

    .main h1, .main h2, .main h3, .main h4,
    .main p, .main label, .main li,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li {
        color: #172B24;
    }

    /* Input labels, dropdowns, text boxes and number fields */
    [data-testid="stWidgetLabel"] *,
    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stSelectbox"] *,
    [data-testid="stMultiSelect"] *,
    [data-testid="stDateInput"] input {
        color: #172B24 !important;
    }

    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stSelectbox"] > div > div,
    [data-testid="stMultiSelect"] > div > div {
        background-color: #FFFFFF !important;
        border-color: #CBD5D0 !important;
    }

    /* Tables and data display */
    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        color: #172B24 !important;
        background-color: #FFFFFF !important;
    }

    [data-testid="stDataFrame"] *,
    [data-testid="stTable"] * {
        color: #172B24 !important;
    }

    /* Keep the dark green navigation with white text */
    [data-testid="stSidebar"] {
        background-color: #173D32;
    }

    [data-testid="stSidebar"] * {
        color: #FFFFFF !important;
    }

    .main-title {
        font-size: 32px;
        font-weight: 750;
        color: #173D32;
        margin-bottom: 0;
    }

    .sub-title {
        color: #718078;
        font-size: 14px;
        margin-bottom: 25px;
    }

    .metric-card {
        background-color: white;
        padding: 22px;
        border-radius: 14px;
        border: 1px solid #E7ECE7;
        box-shadow: 0 3px 12px rgba(20, 50, 35, 0.04);
    }

    .metric-label {
        color: #718078;
        font-size: 13px;
        font-weight: 600;
    }

    .metric-value {
        color: #173D32;
        font-size: 27px;
        font-weight: 750;
        margin-top: 8px;
    }

    .section-title {
        color: #173D32;
        font-size: 20px;
        font-weight: 700;
        margin-top: 25px;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #E7ECE7;
        border-radius: 12px;
    }

    .stButton button {
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data():

    products = pd.read_csv("data/products.csv")
    inventory = pd.read_csv("data/inventory.csv")

    df = pd.merge(products, inventory, on="product_id")

    df["inventory_value"] = df["quantity"] * df["price"]

    df["stock_status"] = df.apply(
        lambda row: "Low Stock"
        if row["quantity"] <= row["reorder_level"]
        else "Available",
        axis=1
    )

    return df


df = load_data()


# ---------------- SIDEBAR ----------------

st.sidebar.markdown("# 🛒 Shelf Sense AI")
st.sidebar.caption("RETAIL INTELLIGENCE PLATFORM")

st.sidebar.divider()

page = st.sidebar.radio(
    "MAIN MENU",
    ["Dashboard", "Inventory", "Customer Demand", "Demand Forecasting", "Smart Reordering", "Shelf Image Inspection", "Sales Analytics"]
)

st.sidebar.divider()
st.sidebar.caption("AI-powered retail management")


# ====================================================
#                  DASHBOARD PAGE
# ====================================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Retail Overview</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">Monitor your supermarket inventory and business performance.</div>',
        unsafe_allow_html=True
    )

    # Calculate metrics

    total_products = len(df)
    total_stock = df["quantity"].sum()
    total_value = df["inventory_value"].sum()

    low_stock = df[df["stock_status"] == "Low Stock"]

    # Metric cards

    col1, col2, col3, col4 = st.columns(4)

    metrics = [
        ("TOTAL PRODUCTS", f"{total_products:,}"),
        ("TOTAL STOCK UNITS", f"{total_stock:,}"),
        ("INVENTORY VALUE", f"Rs. {total_value:,.0f}"),
        ("LOW STOCK ALERTS", f"{len(low_stock):,}")
    ]

    for col, (label, value) in zip(
        [col1, col2, col3, col4], metrics
    ):
        with col:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
            """, unsafe_allow_html=True)

    # Inventory charts

    st.markdown(
        '<div class="section-title">Inventory Insights</div>',
        unsafe_allow_html=True
    )

    chart_col1, chart_col2 = st.columns(2)

    # Stock by category

    with chart_col1:

        category_data = (
            df.groupby("category")["quantity"]
            .sum()
            .reset_index()
        )

        fig = px.bar(
            category_data,
            x="category",
            y="quantity",
            title="Stock by Category",
            color_discrete_sequence=["#47765B"]
        )

        fig.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            font=dict(
                family="Arial",
                size=13,
                color="#344B3C"
            ),
            title_font=dict(
                size=18,
                color="#173D32"
            ),
            margin=dict(l=20, r=20, t=55, b=20),
            xaxis_title="Category",
            yaxis_title="Stock Units"
        )

        st.plotly_chart(fig, use_container_width=True)

    # Inventory health

    with chart_col2:

        status_data = (
            df["stock_status"]
            .value_counts()
            .reset_index()
        )

        status_data.columns = ["Status", "Products"]

        fig = px.pie(
            status_data,
            names="Status",
            values="Products",
            hole=0.65,
            title="Inventory Health",
            color="Status",
            color_discrete_map={
                "Available": "#47765B",
                "Low Stock": "#E5A34B"
            }
        )

        fig.update_layout(
            paper_bgcolor="white",
            font=dict(
                family="Arial",
                size=13,
                color="#344B3C"
            ),
            title_font=dict(
                size=18,
                color="#173D32"
            ),
            margin=dict(l=20, r=20, t=55, b=20)
        )

        st.plotly_chart(fig, use_container_width=True)

    # Low stock alerts

    st.markdown(
        '<div class="section-title">⚠️ Low Stock Alerts</div>',
        unsafe_allow_html=True
    )

    if low_stock.empty:

        st.success("All products have sufficient stock.")

    else:

        st.dataframe(
            low_stock[
                ["product_name", "category", "quantity", "reorder_level"]
            ],
            use_container_width=True,
            hide_index=True
        )


# ====================================================
#                  INVENTORY PAGE
# ====================================================

elif page == "Inventory":

    st.markdown(
        '<div class="main-title">Inventory Management</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">View, search and monitor your supermarket products.</div>',
        unsafe_allow_html=True
    )

    # Search products

    search = st.text_input(
        "🔍 Search products",
        placeholder="Enter a product name..."
    )

    filtered_df = df.copy()

    if search:

        filtered_df = filtered_df[
            filtered_df["product_name"].str.contains(
                search,
                case=False,
                na=False
            )
        ]

    # Filter by stock status

    stock_filter = st.selectbox(
        "Filter by stock status",
        ["All Products", "Available", "Low Stock"]
    )

    if stock_filter != "All Products":

        filtered_df = filtered_df[
            filtered_df["stock_status"] == stock_filter
        ]

    # Inventory table

    st.dataframe(
        filtered_df[
            [
                "product_id",
                "product_name",
                "category",
                "price",
                "quantity",
                "reorder_level",
                "stock_status",
                "inventory_value"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.caption(f"Showing {len(filtered_df)} products")



# ====================================================
#              CUSTOMER DEMAND TRACKER PAGE
# ====================================================

elif page == "Customer Demand":

    st.markdown(
        '<div class="main-title">Customer Demand Tracker</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">Record products customers ask for but cannot find in the supermarket.</div>',
        unsafe_allow_html=True
    )

    # Store customer requests in a separate CSV file.
    requests_file = "data/customer_requests.csv"
    request_columns = [
        "date", "product_name", "category", "availability_status", "notes"
    ]

    try:
        requests = pd.read_csv(requests_file)
    except FileNotFoundError:
        requests = pd.DataFrame(columns=request_columns)

    # Add a new customer request.
    st.markdown(
        '<div class="section-title">Record a Customer Request</div>',
        unsafe_allow_html=True
    )

    with st.form("customer_request_form", clear_on_submit=True):

        requested_product = st.text_input(
            "Product name",
            placeholder="Example: Nutella"
        )

        request_category = st.selectbox(
            "Product category",
            [
                "Unknown / Other",
                "Dairy",
                "Bakery",
                "Grains",
                "Grocery",
                "Beverages",
                "Snacks",
                "Personal Care",
                "Condiments",
                "Spreads"
            ]
        )

        request_notes = st.text_input(
            "Additional notes (optional)",
            placeholder="Example: Customer requested the 500g jar"
        )

        submitted = st.form_submit_button(
            "Save Customer Request",
            use_container_width=True
        )

    if submitted:

        if not requested_product.strip():
            st.error("Please enter a product name.")

        else:
            clean_name = requested_product.strip()

            # Check whether the product already exists in supermarket inventory.
            matching_product = df[
                df["product_name"].astype(str).str.strip().str.casefold()
                == clean_name.casefold()
            ]

            if matching_product.empty:
                availability_status = "Not stocked"
            elif float(matching_product.iloc[0]["quantity"]) <= 0:
                availability_status = "Out of stock"
            else:
                availability_status = "Listed in inventory"

            new_request = pd.DataFrame([{
                "date": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                "product_name": clean_name,
                "category": request_category,
                "availability_status": availability_status,
                "notes": request_notes.strip()
            }])

            requests = pd.concat(
                [requests, new_request],
                ignore_index=True
            )

            requests.to_csv(requests_file, index=False)

            if availability_status == "Not stocked":
                st.success(
                    f"Request saved! '{clean_name}' is not currently in the product catalogue."
                )
            elif availability_status == "Out of stock":
                st.success(
                    f"Request saved! '{clean_name}' is listed in inventory but currently has zero stock."
                )
            else:
                st.warning(
                    f"Request saved, but '{clean_name}' currently appears in inventory with stock available. Please verify the stock record."
                )

    # Reload requests so the page immediately displays the saved record.
    try:
        requests = pd.read_csv(requests_file)
    except FileNotFoundError:
        requests = pd.DataFrame(columns=request_columns)

    st.divider()

    # Demand summary
    st.markdown(
        '<div class="section-title">Customer Demand Overview</div>',
        unsafe_allow_html=True
    )

    if requests.empty:
        st.info(
            "No customer requests have been recorded yet. Add the first request using the form above."
        )

    else:
        not_stocked_count = (
            requests["availability_status"] == "Not stocked"
        ).sum()

        out_of_stock_count = (
            requests["availability_status"] == "Out of stock"
        ).sum()

        total_requests = len(requests)
        unique_products = requests["product_name"].nunique()

        metric_cols = st.columns(4)

        demand_metrics = [
            ("TOTAL REQUESTS", f"{total_requests:,}"),
            ("UNIQUE PRODUCTS", f"{unique_products:,}"),
            ("NOT STOCKED", f"{not_stocked_count:,}"),
            ("OUT OF STOCK", f"{out_of_stock_count:,}")
        ]

        for col, (label, value) in zip(metric_cols, demand_metrics):
            with col:
                st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">{label}</div>
                        <div class="metric-value">{value}</div>
                    </div>
                """, unsafe_allow_html=True)

        # Count how often customers request each product.
        demand_summary = (
            requests.groupby(
                ["product_name", "availability_status"]
            )
            .size()
            .reset_index(name="request_count")
            .sort_values("request_count", ascending=False)
        )

        st.markdown(
            '<div class="section-title">Most Requested Products</div>',
            unsafe_allow_html=True
        )

        top_demand = (
            demand_summary.groupby("product_name")["request_count"]
            .sum()
            .reset_index()
            .sort_values("request_count", ascending=False)
            .head(10)
        )

        fig = px.bar(
            top_demand,
            x="request_count",
            y="product_name",
            orientation="h",
            title="Top 10 Customer-Requested Products",
            color_discrete_sequence=["#47765B"]
        )

        fig.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            font=dict(size=13, color="#344B3C"),
            title_font=dict(size=18, color="#173D32"),
            xaxis_title="Number of Requests",
            yaxis_title="Product",
            yaxis=dict(autorange="reversed"),
            margin=dict(l=20, r=20, t=55, b=20)
        )

        st.plotly_chart(fig, use_container_width=True)

        st.markdown(
            '<div class="section-title">Demand Report</div>',
            unsafe_allow_html=True
        )

        st.dataframe(
            demand_summary,
            use_container_width=True,
            hide_index=True
        )

        st.markdown(
            '<div class="section-title">Customer Request History</div>',
            unsafe_allow_html=True
        )

        st.dataframe(
            requests.sort_values("date", ascending=False),
            use_container_width=True,
            hide_index=True
        )

        # Simple rule-based recommendation, not a trained AI model.
        not_stocked_demand = requests[
            requests["availability_status"] == "Not stocked"
        ]

        if not not_stocked_demand.empty:
            most_requested = (
                not_stocked_demand["product_name"]
                .value_counts()
                .idxmax()
            )
            request_total = int(
                (not_stocked_demand["product_name"] == most_requested).sum()
            )

            st.info(
                f"Business insight: '{most_requested}' is the most requested "
                f"product that is not currently stocked ({request_total} requests). "
                "Consider reviewing customer interest before deciding whether to add it."
            )



# ====================================================
#              DEMAND FORECASTING PAGE
# ====================================================

elif page == "Demand Forecasting":

    st.markdown(
        '<div class="main-title">AI Demand Forecasting</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">Use historical sales patterns to estimate product demand for the next 7 days.</div>',
        unsafe_allow_html=True
    )

    model_path = "models/demand_model.pkl"

    if not os.path.exists(model_path):
        st.error(
            "The trained model was not found. Please run "
            "`python modules/demand_forecasting.py` from your project folder."
        )
    else:
        # Load the trained Random Forest model.
        model = joblib.load(model_path)

        # Load historical sales and prepare the same features used during training.
        sales = pd.read_csv("data/sales.csv")
        sales["date"] = pd.to_datetime(sales["date"])
        sales = sales.sort_values(["product_id", "date"])

        product_options = df[["product_id", "product_name"]].drop_duplicates()
        selected_product_name = st.selectbox(
            "Select a product",
            product_options["product_name"].tolist()
        )

        selected_product_id = product_options.loc[
            product_options["product_name"] == selected_product_name,
            "product_id"
        ].iloc[0]

        product_sales = sales[
            sales["product_id"] == selected_product_id
        ].sort_values("date")

        if len(product_sales) < 7:
            st.warning("At least 7 days of sales history are required for forecasting.")
        else:
            history = product_sales["units_sold"].astype(float).tolist()
            last_date = product_sales["date"].max()

            forecast_rows = []

            # Predict one day at a time. Each prediction is added to history
            # so it can be used to forecast the following day.
            for step in range(1, 8):
                forecast_date = last_date + timedelta(days=step)

                feature_row = pd.DataFrame([{
                    "product_id": selected_product_id,
                    "day": forecast_date.day,
                    "month": forecast_date.month,
                    "day_of_week": forecast_date.dayofweek,
                    "lag_1": history[-1],
                    "lag_7": history[-7],
                    "rolling_mean_7": float(np.mean(history[-7:]))
                }])

                predicted_units = max(0, float(model.predict(feature_row)[0]))
                predicted_units = round(predicted_units, 1)

                forecast_rows.append({
                    "date": forecast_date,
                    "predicted_demand": predicted_units
                })

                history.append(predicted_units)

            forecast_df = pd.DataFrame(forecast_rows)
            total_forecast = forecast_df["predicted_demand"].sum()
            average_forecast = forecast_df["predicted_demand"].mean()

            current_stock = float(
                df.loc[
                    df["product_id"] == selected_product_id,
                    "quantity"
                ].iloc[0]
            )

            suggested_reorder = max(
                0,
                int(np.ceil(total_forecast - current_stock))
            )

            metric_cols = st.columns(3)

            forecast_metrics = [
                ("7-DAY PREDICTED DEMAND", f"{total_forecast:.0f} units"),
                ("AVERAGE DAILY DEMAND", f"{average_forecast:.1f} units"),
                ("CURRENT STOCK", f"{current_stock:.0f} units")
            ]

            for col, (label, value) in zip(metric_cols, forecast_metrics):
                with col:
                    st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-label">{label}</div>
                            <div class="metric-value">{value}</div>
                        </div>
                    """, unsafe_allow_html=True)

            st.markdown(
                '<div class="section-title">Next 7 Days Demand Forecast</div>',
                unsafe_allow_html=True
            )

            fig = px.line(
                forecast_df,
                x="date",
                y="predicted_demand",
                markers=True,
                title=f"Predicted Daily Demand — {selected_product_name}",
                color_discrete_sequence=["#47765B"]
            )

            fig.update_layout(
                paper_bgcolor="white",
                plot_bgcolor="white",
                font=dict(size=13, color="#344B3C"),
                title_font=dict(size=18, color="#173D32"),
                xaxis_title="Date",
                yaxis_title="Predicted Units",
                margin=dict(l=20, r=20, t=55, b=20)
            )

            st.plotly_chart(fig, use_container_width=True)

            st.markdown(
                '<div class="section-title">Forecast Details</div>',
                unsafe_allow_html=True
            )

            display_forecast = forecast_df.copy()
            display_forecast["date"] = display_forecast["date"].dt.strftime("%Y-%m-%d")
            display_forecast["predicted_demand"] = display_forecast[
                "predicted_demand"
            ].round(1)

            st.dataframe(
                display_forecast.rename(columns={
                    "date": "Forecast Date",
                    "predicted_demand": "Predicted Units"
                }),
                use_container_width=True,
                hide_index=True
            )

            st.markdown(
                '<div class="section-title">Stock Planning Insight</div>',
                unsafe_allow_html=True
            )

            if suggested_reorder > 0:
                st.warning(
                    f"Based on the 7-day forecast, current stock may not cover "
                    f"predicted demand. A basic replenishment estimate is "
                    f"{suggested_reorder} additional units."
                )
            else:
                st.success(
                    "Current stock is greater than the predicted 7-day demand."
                )

            st.caption(
                "This is a demonstration forecast trained on synthetic sales data. "
                "The replenishment estimate only compares predicted demand with "
                "current stock; it does not include supplier lead time or safety stock."
            )



# ====================================================
#                 SMART REORDERING PAGE
# ====================================================

elif page == "Smart Reordering":

    st.markdown(
        '<div class="main-title">Smart Reordering</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">Estimate which products may need replenishment using recent sales and current stock.</div>',
        unsafe_allow_html=True
    )

    sales = pd.read_csv("data/sales.csv")
    sales["date"] = pd.to_datetime(sales["date"])

    # Let the store adjust the assumed supplier lead time.
    lead_time = st.slider(
        "Supplier lead time (days)",
        min_value=1,
        max_value=14,
        value=3,
        help="How many days it usually takes for a new order to arrive."
    )

    planning_days = st.slider(
        "Extra safety-stock allowance (days)",
        min_value=0,
        max_value=7,
        value=2,
        help="Additional days of stock kept as a buffer against demand changes."
    )

    # Calculate recent average daily demand for every product.
    latest_date = sales["date"].max()
    recent_start = latest_date - pd.Timedelta(days=6)
    recent_sales = sales[sales["date"] >= recent_start]

    average_demand = (
        recent_sales.groupby("product_id")["units_sold"]
        .mean()
        .rename("avg_daily_demand")
    )

    reorder_report = df[
        ["product_id", "product_name", "category", "quantity", "reorder_level"]
    ].merge(
        average_demand,
        on="product_id",
        how="left"
    )

    reorder_report["avg_daily_demand"] = (
        reorder_report["avg_daily_demand"].fillna(0)
    )

    # Basic planning calculation:
    # target stock = expected demand during lead time + safety-stock buffer.
    reorder_report["lead_time_demand"] = (
        reorder_report["avg_daily_demand"] * lead_time
    )

    reorder_report["safety_stock"] = (
        reorder_report["avg_daily_demand"] * planning_days
    )

    reorder_report["recommended_target_stock"] = (
        reorder_report["lead_time_demand"] + reorder_report["safety_stock"]
    ).apply(np.ceil).astype(int)

    reorder_report["suggested_order_quantity"] = (
        reorder_report["recommended_target_stock"] - reorder_report["quantity"]
    ).clip(lower=0).astype(int)

    reorder_report["reorder_status"] = np.where(
        reorder_report["suggested_order_quantity"] > 0,
        "Order Suggested",
        "Stock Sufficient"
    )

    # Summary metrics.
    products_to_order = reorder_report[
        reorder_report["suggested_order_quantity"] > 0
    ]

    col1, col2, col3 = st.columns(3)

    reorder_metrics = [
        ("PRODUCTS TO REVIEW", f"{len(products_to_order)}"),
        ("TOTAL SUGGESTED UNITS", f"{reorder_report['suggested_order_quantity'].sum():,}"),
        ("PLANNING LEAD TIME", f"{lead_time} days")
    ]

    for col, (label, value) in zip([col1, col2, col3], reorder_metrics):
        with col:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
            """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Replenishment Recommendations</div>',
        unsafe_allow_html=True
    )

    if products_to_order.empty:
        st.success("No products currently require a suggested order under these planning assumptions.")
    else:
        st.warning(
            f"{len(products_to_order)} products have stock below the estimated "
            "target level. Review these suggestions before placing any orders."
        )

    display_columns = [
        "product_name",
        "category",
        "quantity",
        "avg_daily_demand",
        "recommended_target_stock",
        "suggested_order_quantity",
        "reorder_status"
    ]

    display_report = reorder_report[display_columns].copy()
    display_report["avg_daily_demand"] = display_report[
        "avg_daily_demand"
    ].round(1)

    st.dataframe(
        display_report.sort_values(
            "suggested_order_quantity",
            ascending=False
        ).rename(columns={
            "product_name": "Product",
            "category": "Category",
            "quantity": "Current Stock",
            "avg_daily_demand": "Avg. Daily Sales",
            "recommended_target_stock": "Target Stock",
            "suggested_order_quantity": "Suggested Order",
            "reorder_status": "Status"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.markdown(
        '<div class="section-title">Products with Highest Reorder Suggestions</div>',
        unsafe_allow_html=True
    )

    top_reorders = (
        reorder_report[reorder_report["suggested_order_quantity"] > 0]
        .nlargest(10, "suggested_order_quantity")
        .sort_values("suggested_order_quantity", ascending=True)
    )

    if not top_reorders.empty:
        fig = px.bar(
            top_reorders,
            x="suggested_order_quantity",
            y="product_name",
            orientation="h",
            title="Top Products to Replenish",
            color_discrete_sequence=["#47765B"]
        )

        fig.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            font=dict(size=13, color="#344B3C"),
            title_font=dict(size=18, color="#173D32"),
            xaxis_title="Suggested Order Quantity (units)",
            yaxis_title="Product",
            margin=dict(l=20, r=20, t=55, b=20)
        )

        st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Planning estimate only: uses the latest 7 days of sample sales, "
        "a user-selected supplier lead time, and a safety-stock buffer. "
        "It does not account for minimum order quantities, pack sizes, "
        "supplier constraints, promotions, or actual purchase orders. "
        "Review recommendations before ordering."
    )



# ====================================================
#              SHELF IMAGE INSPECTION PAGE
# ====================================================

elif page == "Shelf Image Inspection":

    st.markdown(
        '<div class="main-title">Shelf Image Inspection</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">Upload a shelf photo to highlight areas that may need a closer visual check.</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Prototype feature: this version uses basic image processing to flag "
        "visually low-detail regions. It does not recognize individual products "
        "or reliably confirm that a shelf space is empty."
    )

    uploaded_image = st.file_uploader(
        "Upload a supermarket shelf photo",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image is not None:

        file_bytes = np.asarray(
            bytearray(uploaded_image.getvalue()),
            dtype=np.uint8
        )
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if image is None:
            st.error("This image could not be opened. Please try another JPG or PNG image.")
        else:
            # Resize very large images to keep processing fast.
            original_height, original_width = image.shape[:2]
            max_width = 1200

            if original_width > max_width:
                scale = max_width / original_width
                image = cv2.resize(
                    image,
                    (max_width, int(original_height * scale))
                )

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 60, 140)

            st.markdown(
                '<div class="section-title">Inspection sensitivity</div>',
                unsafe_allow_html=True
            )

            sensitivity = st.slider(
                "Flag regions with edge detail below this level (%)",
                min_value=1,
                max_value=30,
                value=8,
                help="Higher values flag more low-detail regions. Results depend heavily on lighting, packaging, and the shelf background."
            )

            # Examine a simple grid of image regions.
            rows = 3
            cols = 6
            height, width = gray.shape
            cell_h = height // rows
            cell_w = width // cols

            annotated = image.copy()
            flagged_regions = []

            for row in range(rows):
                for col in range(cols):
                    y1 = row * cell_h
                    y2 = height if row == rows - 1 else (row + 1) * cell_h
                    x1 = col * cell_w
                    x2 = width if col == cols - 1 else (col + 1) * cell_w

                    edge_region = edges[y1:y2, x1:x2]
                    edge_density = (
                        np.count_nonzero(edge_region) / edge_region.size
                    ) * 100

                    if edge_density < sensitivity:
                        flagged_regions.append({
                            "Grid region": f"Row {row + 1}, Column {col + 1}",
                            "Edge detail": round(edge_density, 1)
                        })
                        cv2.rectangle(
                            annotated,
                            (x1, y1),
                            (x2, y2),
                            (0, 165, 255),
                            3
                        )

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Uploaded shelf image**")
                st.image(
                    cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                    use_container_width=True
                )

            with col2:
                st.markdown("**Areas to visually review**")
                st.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    use_container_width=True
                )

            st.markdown(
                '<div class="section-title">Inspection Summary</div>',
                unsafe_allow_html=True
            )

            summary1, summary2, summary3 = st.columns(3)

            with summary1:
                st.metric("Image width", f"{width} px")

            with summary2:
                st.metric("Image height", f"{height} px")

            with summary3:
                st.metric("Low-detail regions flagged", len(flagged_regions))

            if flagged_regions:
                st.warning(
                    "Orange boxes show regions with relatively little edge detail. "
                    "Please inspect these areas in the original photo; they may be "
                    "empty spaces, plain packaging, shadows, or background."
                )
                st.dataframe(
                    pd.DataFrame(flagged_regions),
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.success(
                    "No regions were flagged at the selected sensitivity. "
                    "This does not guarantee that every shelf position is stocked."
                )

            st.caption(
                "This is an early computer-vision demonstration using OpenCV edge "
                "density, not a trained object-detection model. Camera angle, lighting, "
                "shelf labels, and product packaging can affect its results."
            )

    else:
        st.markdown(
            """
            **How to test this feature**
            1. Take or choose a clear photo of a grocery shelf.
            2. Upload the JPG or PNG image above.
            3. Review the orange highlighted regions.
            4. Confirm manually whether any highlighted area is actually empty.
            """
        )


# ====================================================
#                 SALES ANALYTICS PAGE
# ====================================================

elif page == "Sales Analytics":

    st.markdown(
        '<div class="main-title">Sales Analytics</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">Understand sales performance and product demand.</div>',
        unsafe_allow_html=True
    )

    # Load sales data

    sales = pd.read_csv("data/sales.csv")
    sales["date"] = pd.to_datetime(sales["date"])

    # Add product names

    sales = pd.merge(
        sales,
        df[["product_id", "product_name", "category"]],
        on="product_id"
    )

    # Calculate sales metrics

    total_revenue = sales["revenue"].sum()
    total_units = sales["units_sold"].sum()
    total_transactions = len(sales)

    average_daily_revenue = (
        sales.groupby("date")["revenue"].sum().mean()
    )

    # Sales metric cards

    col1, col2, col3, col4 = st.columns(4)

    metrics = [
        ("TOTAL REVENUE", f"Rs. {total_revenue:,.0f}"),
        ("UNITS SOLD", f"{total_units:,}"),
        ("SALES RECORDS", f"{total_transactions:,}"),
        ("AVG. DAILY REVENUE", f"Rs. {average_daily_revenue:,.0f}")
    ]

    for col, (label, value) in zip(
        [col1, col2, col3, col4], metrics
    ):
        with col:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
            """, unsafe_allow_html=True)

    # Daily revenue trend

    st.markdown(
        '<div class="section-title">Daily Revenue Trend</div>',
        unsafe_allow_html=True
    )

    daily_sales = (
        sales.groupby("date")["revenue"]
        .sum()
        .reset_index()
    )

    fig = px.line(
        daily_sales,
        x="date",
        y="revenue",
        title="Revenue Over Time",
        markers=True
    )

    fig.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(size=13, color="#344B3C"),
        title_font=dict(size=18, color="#173D32"),
        xaxis_title="Date",
        yaxis_title="Revenue (Rs.)",
        margin=dict(l=20, r=20, t=55, b=20)
    )

    st.plotly_chart(fig, use_container_width=True)

    # Best-selling products

    st.markdown(
        '<div class="section-title">Best-Selling Products</div>',
        unsafe_allow_html=True
    )

    best_products = (
        sales.groupby("product_name")["units_sold"]
        .sum()
        .reset_index()
        .sort_values("units_sold", ascending=False)
        .head(10)
    )

    fig = px.bar(
        best_products,
        x="units_sold",
        y="product_name",
        orientation="h",
        title="Top 10 Products by Units Sold",
        color_discrete_sequence=["#47765B"]
    )

    fig.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(size=13, color="#344B3C"),
        title_font=dict(size=18, color="#173D32"),
        xaxis_title="Units Sold",
        yaxis_title="Product",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=20, r=20, t=55, b=20)
    )

    st.plotly_chart(fig, use_container_width=True)

    # Product revenue report

    st.markdown(
        '<div class="section-title">Product Revenue Report</div>',
        unsafe_allow_html=True
    )

    revenue_report = (
        sales.groupby("product_name")
        .agg(
            units_sold=("units_sold", "sum"),
            total_revenue=("revenue", "sum")
        )
        .reset_index()
        .sort_values("total_revenue", ascending=False)
    )

    st.dataframe(
        revenue_report,
        use_container_width=True,
        hide_index=True
    )

