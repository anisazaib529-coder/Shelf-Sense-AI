
import pandas as pd


def load_inventory():

    products = pd.read_csv("data/products.csv")
    inventory = pd.read_csv("data/inventory.csv")

    df = pd.merge(
        products,
        inventory,
        on="product_id"
    )

    return df


def check_stock(df):

    df["stock_status"] = df.apply(
        lambda row: "Low Stock"
        if row["quantity"] <= row["reorder_level"]
        else "Available",
        axis=1
    )

    return df


def calculate_inventory_value(df):

    df["inventory_value"] = (
        df["quantity"] * df["price"]
    )

    return df


def generate_inventory_report():

    df = load_inventory()

    df = check_stock(df)

    df = calculate_inventory_value(df)

    low_stock = df[
        df["stock_status"] == "Low Stock"
    ]

    print("\n===== SHELF SENSE AI =====")
    print("SMART INVENTORY REPORT")

    print("\nTotal Products:", len(df))

    print("Total Stock Units:", df["quantity"].sum())

    print("Low Stock Products:", len(low_stock))

    print(
        "Total Inventory Value: Rs.",
        df["inventory_value"].sum()
    )

    print("\n===== LOW STOCK ALERTS =====")

    if low_stock.empty:
        print("No products need restocking.")

    else:
        print(
            low_stock[
                ["product_name", "quantity", "reorder_level"]
            ].to_string(index=False)
        )

    df.to_csv("data/inventory_report.csv", index=False)

    print("\nInventory report saved successfully!")


if __name__ == "__main__":
    generate_inventory_report()
