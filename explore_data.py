
import pandas as pd

# Load datasets
products = pd.read_csv("data/products.csv")
inventory = pd.read_csv("data/inventory.csv")
sales = pd.read_csv("data/sales.csv")

# 1. Products information
print("\n========== PRODUCTS ==========")
print(products.head())
print("\nProducts shape:", products.shape)
print("\nProducts information:")
print(products.info())

# 2. Inventory information
print("\n========== INVENTORY ==========")
print(inventory.head())
print("\nInventory shape:", inventory.shape)

# 3. Sales information
print("\n========== SALES ==========")
print(sales.head())
print("\nSales shape:", sales.shape)

# 4. Check missing values
print("\n========== MISSING VALUES ==========")
print("Products:\n", products.isnull().sum())
print("Inventory:\n", inventory.isnull().sum())
print("Sales:\n", sales.isnull().sum())

# 5. Basic sales statistics
print("\n========== SALES STATISTICS ==========")
print(sales["units_sold"].describe())

print("\nTotal Revenue:", sales["revenue"].sum())
