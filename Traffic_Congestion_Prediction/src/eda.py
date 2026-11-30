from pathlib import Path
import matplotlib
matplotlib.use("Agg")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = Path("data/processed/traffic_cleaned.csv")
FIGURE_PATH = Path("reports/figures")
FIGURE_PATH.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)
df["date_time"] = pd.to_datetime(df["date_time"])

df["hour"] = df["date_time"].dt.hour
df["day_of_week"] = df["date_time"].dt.day_name()
df["month"] = df["date_time"].dt.month_name()

day_order = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday"
]

print("=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print("\n1. DATASET SUMMARY")
print(df.describe())

print("\n2. AVERAGE TRAFFIC BY HOUR")
hourly = df.groupby("hour")["traffic_volume"].mean()
print(hourly.round(2))

plt.figure(figsize=(10, 5))
hourly.plot(kind="bar")
plt.title("Average Traffic Volume by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Average Traffic Volume")
plt.tight_layout()
plt.savefig(FIGURE_PATH / "traffic_by_hour.png")
plt.close()

print("\n3. AVERAGE TRAFFIC BY DAY")
daily = df.groupby("day_of_week")["traffic_volume"].mean().reindex(day_order)
print(daily.round(2))

plt.figure(figsize=(10, 5))
daily.plot(kind="bar")
plt.title("Average Traffic Volume by Day of Week")
plt.xlabel("Day")
plt.ylabel("Average Traffic Volume")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(FIGURE_PATH / "traffic_by_day.png")
plt.close()

print("\n4. AVERAGE TRAFFIC BY MONTH")
monthly = df.groupby("month")["traffic_volume"].mean()
print(monthly.round(2))

plt.figure(figsize=(11, 5))
monthly.plot(kind="bar")
plt.title("Average Traffic Volume by Month")
plt.xlabel("Month")
plt.ylabel("Average Traffic Volume")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(FIGURE_PATH / "traffic_by_month.png")
plt.close()

print("\n5. AVERAGE TRAFFIC BY WEATHER")
weather = df.groupby("weather_main")["traffic_volume"].mean().sort_values(ascending=False)
print(weather.round(2))

plt.figure(figsize=(11, 6))
weather.plot(kind="bar")
plt.title("Average Traffic Volume by Weather Condition")
plt.xlabel("Weather")
plt.ylabel("Average Traffic Volume")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(FIGURE_PATH / "traffic_by_weather.png")
plt.close()

print("\n6. NUMERICAL CORRELATION")
numeric_df = df.select_dtypes(include="number")
correlation = numeric_df.corr()
print(correlation["traffic_volume"].sort_values(ascending=False))

plt.figure(figsize=(10, 7))
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Numerical Feature Correlation")
plt.tight_layout()
plt.savefig(FIGURE_PATH / "correlation_heatmap.png")
plt.close()

print("\nEDA CHARTS SAVED IN:", FIGURE_PATH)
print("EDA COMPLETED SUCCESSFULLY")
