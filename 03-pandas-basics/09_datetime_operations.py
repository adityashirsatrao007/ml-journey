import pandas as pd

# --- converting strings to datetime ---
dates = pd.to_datetime(["2025-01-15", "2025-03-22", "2025-07-04", "2025-12-31"])
print("datetime series:")
print(dates)

# different formats
messy_dates = pd.to_datetime(["15/01/2025", "22/03/2025"], format="%d/%m/%Y")
print("\nfrom dd/mm/yyyy:", messy_dates)

# with errors
weird_dates = pd.to_datetime(["2025-01-15", "not-a-date", "2025/07/04"], errors="coerce")
print("\nwith coerce:", weird_dates)
# NaT for bad dates

# --- DataFrame with date column ---
orders = pd.DataFrame({
    "date": ["2025-01-10", "2025-01-15", "2025-02-03", "2025-02-20", "2025-03-05", "2025-03-18"],
    "product": ["laptop", "mouse", "laptop", "keyboard", "mouse", "laptop"],
    "amount": [55000, 450, 52000, 1200, 500, 58000],
})
orders["date"] = pd.to_datetime(orders["date"])
print("\norders:")
print(orders)

# --- dt accessor ---
print("\n--- date parts ---")
print("year:", orders["date"].dt.year.values)
print("month:", orders["date"].dt.month.values)
print("day:", orders["date"].dt.day.values)
print("dayofweek:", orders["date"].dt.dayofweek.values)
# 0=monday, 6=sunday
print("quarter:", orders["date"].dt.quarter.values)

# extract month name
print("month name:", orders["date"].dt.month_name().values)

# --- date arithmetic ---
print("\n--- date arithmetic ---")
# days since first order
orders["days_since_first"] = (orders["date"] - orders["date"].min()).dt.days
print(orders[["date", "product", "days_since_first"]])

# add/subtract time
orders["week_later"] = orders["date"] + pd.Timedelta(weeks=1)
print("\n--- 1 week after order ---")
print(orders[["date", "week_later"]])

# --- filtering by date ---
print("\n--- orders in january ---")
print(orders[orders["date"].dt.month == 1])

# date range
all_dates = pd.date_range(start="2025-01-01", end="2025-01-31", freq="D")
print(f"\n--- january date range ({len(all_dates)} days) ---")
print(all_dates[:5], "...")

# --- resample (time-based groupby) ---
# create daily data
daily = pd.DataFrame({
    "date": pd.date_range("2025-01-01", periods=90, freq="D"),
    "sales": range(90),
})
print("\n--- weekly resample ---")
weekly = daily.resample("W", on="date")["sales"].sum()
print(weekly.head())

# monthly
print("\n--- monthly resample ---")
monthly = daily.resample("ME", on="date")["sales"].sum()
print(monthly)

# --- strftime ---
print("\n--- formatted dates ---")
print(orders["date"].dt.strftime("%d-%b-%Y").values)

# TODO: timezone handling — pd.to_datetime().tz_localize("Asia/Kolkata")
# TODO: timedelta arithmetic — useful for calculating duration, lead time, etc.
