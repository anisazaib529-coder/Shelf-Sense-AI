
import pandas as pd
import numpy as np

# Reproducible sample data
np.random.seed(42)

# ---------------- PRODUCTS ----------------

products = {
    "product_id": range(1, 24),

    "product_name": [
        "Milk", "Bread", "Rice", "Cooking Oil",
        "Eggs", "Sugar", "Tea", "Flour",
        "Butter", "Cheese", "Yogurt", "Juice",
        "Biscuits", "Soap", "Shampoo", "Coffee",
        "Salt", "Pasta", "Lentils", "Water",
        "Pickle", "Jam", "Nutella"
    ],

    "category": [
        "Dairy", "Bakery", "Grains", "Grocery",
        "Dairy", "Grocery", "Beverages", "Grains",
        "Dairy", "Dairy", "Dairy", "Beverages",
        "Snacks", "Personal Care", "Personal Care",
        "Beverages", "Grocery", "Grains", "Grains",
        "Beverages", "Condiments", "Spreads", "Spreads"
    ],

    "price": [
        220, 100, 280, 550, 300, 160, 450, 140,
        350, 420, 180, 200, 100, 120, 450, 600,
        80, 180, 250, 100, 250, 300, 950
    ]
}

products_df = pd.DataFrame(products)

# ---------------- INVENTORY ----------------

inventory = {
    "product_id": range(1, 24),
    "quantity": np.random.randint(10, 150, 23),
    "reorder_level": np.random.randint(20, 50, 23),

    "supplier": [
        "Supplier A", "Supplier B", "Supplier C",
        "Supplier D", "Supplier A", "Supplier B",
        "Supplier C", "Supplier D", "Supplier A",
        "Supplier B", "Supplier C", "Supplier D",
        "Supplier A", "Supplier B", "Supplier C",
        "Supplier D", "Supplier A", "Supplier B",
        "Supplier C", "Supplier D", "Supplier A",
        "Supplier B", "Supplier C"
    ]
}

inventory_df = pd.DataFrame(inventory)

# ---------------- SALES ----------------

dates = pd.date_range(
    start="2026-01-01",
    periods=180,
    freq="D"
)

sales_records = []

for date in dates:
    for _, product in products_df.iterrows():

        units_sold = np.random.randint(1, 35)

        sales_records.append({
            "date": date,
            "product_id": product["product_id"],
            "units_sold": units_sold,
            "price": product["price"],
            "revenue": units_sold * product["price"]
        })

sales_df = pd.DataFrame(sales_records)

# ---------------- SAVE DATASETS ----------------

products_df.to_csv("data/products.csv", index=False)
inventory_df.to_csv("data/inventory.csv", index=False)
sales_df.to_csv("data/sales.csv", index=False)

print("Shelf Sense AI datasets created successfully!")
print("Products:", products_df.shape)
print("Inventory:", inventory_df.shape)
print("Sales:", sales_df.shape)
