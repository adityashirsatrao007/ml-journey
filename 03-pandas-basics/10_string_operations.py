import pandas as pd

# --- setup ---
df = pd.DataFrame({
    "full_name": ["  Rohan Sharma ", "PRIYA Patil", "amit kumar", "NeHa Deshmukh", "VIKRAM singh "],
    "email": ["rohan@gmail.com", "priya.yahoo.com", "amit@company.org", "neha@gmail.com", "vikram@outlook.com"],
    "address": ["pune, maharashtra", "mumbai, maharashtra", "delhi, delhi", "pune, karnataka", "bangalore, karnataka"],
    "phone": ["+91-9876543210", "+91-8765432109", "+91-7654321098", "+91-6543210987", "+91-9432109876"],
})
print("original:")
print(df)

# --- str.lower, str.upper, str.strip ---
print("\n--- cleaned names ---")
df["clean_name"] = df["full_name"].str.strip().str.title()
print(df[["full_name", "clean_name"]])

# --- contains ---
print("\n--- gmail users ---")
print(df[df["email"].str.contains("gmail", case=False)])

# --- replace ---
print("\n--- fixed emails ---")
df["email_fixed"] = df["email"].str.replace(".yahoo.com", "@yahoo.com", regex=False)
print(df[["email", "email_fixed"]])

# replace multiple
df["address_clean"] = df["address"].str.replace("maharashtra|karnataka|delhi", "IN", regex=True)
print("\n--- simplified addresses ---")
print(df[["address", "address_clean"]])

# --- split ---
print("\n--- split address ---")
addr_split = df["address"].str.split(", ", expand=True)
print(addr_split)
# expand=True gives us a DataFrame with separate columns

df["city"] = df["address"].str.split(", ").str[0]
df["state"] = df["address"].str.split(", ").str[1]
print("\n--- city and state ---")
print(df[["address", "city", "state"]])

# --- str.extract (regex) ---
print("\n--- extract domain from email ---")
df["domain"] = df["email"].str.extract(r"@(\w+)")
print(df[["email", "domain"]])

# extract country code from phone
df["country_code"] = df["phone"].str.extract(r"(\+\d{2})")
print("\n--- country codes ---")
print(df[["phone", "country_code"]])

# --- str.len ---
print("\n--- name lengths ---")
print(df["clean_name"].str.len())

# --- str.startswith, str.endswith ---
print("\n--- names starting with 'R' or 'P' ---")
mask = df["clean_name"].str.startswith(("R", "P"))
print(df[mask]["clean_name"])

# --- str.pad, str.zfill ---
print("\n--- padded numbers ---")
nums = pd.Series(["1", "22", "333", "4444"])
print(nums.str.pad(5, fillchar="0"))

# --- str.get ---
print("\n--- first char of each name ---")
print(df["clean_name"].str.get(0))

# --- method chaining ---
print("\n--- clean and extract in one chain ---")
df["clean_email"] = df["email"].str.strip().str.lower().str.replace(".yahoo.com", "@yahoo.com", regex=False)
print(df["clean_email"])

# TODO: str.contains supports regex — super powerful for pattern matching
# TODO: for complex string parsing, sometimes .str.extract with named groups is cleanest
# TODO: pd.Series.str.cat() joins strings — useful for creating formatted output
