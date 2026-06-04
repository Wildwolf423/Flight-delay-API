"""Generate a realistic synthetic airline operations dataset."""

from __future__ import annotations

import argparse
from math import asin, cos, radians, sin, sqrt

import numpy as np
import pandas as pd

from src.config import DEFAULT_N_ROWS, RANDOM_STATE, RAW_DATA_PATH, ensure_directories

AIRPORTS = {
    "AMS": {"lat": 52.3105, "lon": 4.7683, "congestion": 0.72},
    "CDG": {"lat": 49.0097, "lon": 2.5479, "congestion": 0.76},
    "LHR": {"lat": 51.4700, "lon": -0.4543, "congestion": 0.86},
    "FRA": {"lat": 50.0379, "lon": 8.5622, "congestion": 0.78},
    "MAD": {"lat": 40.4983, "lon": -3.5676, "congestion": 0.62},
    "FCO": {"lat": 41.8003, "lon": 12.2389, "congestion": 0.58},
    "BCN": {"lat": 41.2974, "lon": 2.0833, "congestion": 0.60},
    "MUC": {"lat": 48.3538, "lon": 11.7861, "congestion": 0.55},
    "ZRH": {"lat": 47.4581, "lon": 8.5555, "congestion": 0.46},
    "VIE": {"lat": 48.1103, "lon": 16.5697, "congestion": 0.43},
    "CPH": {"lat": 55.6180, "lon": 12.6560, "congestion": 0.42},
    "DUB": {"lat": 53.4213, "lon": -6.2701, "congestion": 0.40},
    "LIS": {"lat": 38.7742, "lon": -9.1342, "congestion": 0.38},
    "JFK": {"lat": 40.6413, "lon": -73.7781, "congestion": 0.84},
    "ATL": {"lat": 33.6407, "lon": -84.4277, "congestion": 0.88},
}

AIRCRAFT_TYPES = {
    "A320": {"turnaround_mean": 45, "maintenance_probability": 0.035},
    "A321": {"turnaround_mean": 50, "maintenance_probability": 0.040},
    "B737": {"turnaround_mean": 45, "maintenance_probability": 0.035},
    "E190": {"turnaround_mean": 35, "maintenance_probability": 0.030},
    "A330": {"turnaround_mean": 80, "maintenance_probability": 0.055},
    "B787": {"turnaround_mean": 85, "maintenance_probability": 0.050},
}

PEAK_HOURS = {7, 8, 9, 17, 18, 19, 20}
REQUIRED_COLUMNS = [
    "flight_id",
    "origin_airport",
    "destination_airport",
    "aircraft_type",
    "scheduled_departure_hour",
    "day_of_week",
    "month",
    "route_distance_km",
    "previous_leg_delay_minutes",
    "turnaround_time_minutes",
    "weather_severity",
    "airport_congestion_score",
    "crew_change_required",
    "maintenance_flag",
    "delay_minutes",
    "delay_risk",
]


def haversine_distance_km(origin: str, destination: str) -> float:
    """Calculate approximate great-circle route distance."""
    radius_km = 6_371
    origin_info = AIRPORTS[origin]
    destination_info = AIRPORTS[destination]

    lat1 = radians(origin_info["lat"])
    lon1 = radians(origin_info["lon"])
    lat2 = radians(destination_info["lat"])
    lon2 = radians(destination_info["lon"])
    d_lat = lat2 - lat1
    d_lon = lon2 - lon1

    a = sin(d_lat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(d_lon / 2) ** 2
    return 2 * radius_km * asin(sqrt(a))


def _choose_destinations(origins: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    airports = np.array(list(AIRPORTS.keys()))
    destinations = rng.choice(airports, size=len(origins))

    same_airport = destinations == origins
    while same_airport.any():
        destinations[same_airport] = rng.choice(airports, size=same_airport.sum())
        same_airport = destinations == origins

    return destinations


def _weather_severity(months: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    base = rng.beta(a=2.0, b=5.5, size=len(months))
    winter_boost = np.where(np.isin(months, [12, 1, 2]), 0.18, 0.0)
    summer_storm_boost = np.where(np.isin(months, [6, 7, 8]), 0.08, 0.0)
    random_weather_system = rng.normal(loc=0.0, scale=0.08, size=len(months))
    return np.clip(base + winter_boost + summer_storm_boost + random_weather_system, 0.0, 1.0)


def generate_flight_data(
    n_rows: int = DEFAULT_N_ROWS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Generate synthetic flight operations data."""
    rng = np.random.default_rng(random_state)
    airports = np.array(list(AIRPORTS.keys()))
    aircraft_types = np.array(list(AIRCRAFT_TYPES.keys()))

    airport_probabilities = np.array(
        [AIRPORTS[airport]["congestion"] for airport in airports],
        dtype=float,
    )
    airport_probabilities = airport_probabilities / airport_probabilities.sum()

    hour_weights = np.array(
        [0.35 if hour < 5 else 1.75 if hour in PEAK_HOURS else 1.0 for hour in range(24)],
        dtype=float,
    )
    hour_weights = hour_weights / hour_weights.sum()

    day_weights = np.array([0.95, 1.0, 1.0, 1.05, 1.25, 0.90, 1.15], dtype=float)
    day_weights = day_weights / day_weights.sum()

    month_weights = np.array([0.90, 0.88, 0.96, 1.00, 1.08, 1.15, 1.25, 1.22, 1.06, 1.00, 0.94, 1.10])
    month_weights = month_weights / month_weights.sum()

    origins = rng.choice(airports, size=n_rows, p=airport_probabilities)
    destinations = _choose_destinations(origins, rng)
    aircraft = rng.choice(aircraft_types, size=n_rows, p=[0.27, 0.18, 0.27, 0.10, 0.09, 0.09])
    hours = rng.choice(np.arange(24), size=n_rows, p=hour_weights)
    days = rng.choice(np.arange(1, 8), size=n_rows, p=day_weights)
    months = rng.choice(np.arange(1, 13), size=n_rows, p=month_weights)

    route_distances = np.array(
        [haversine_distance_km(origin, destination) for origin, destination in zip(origins, destinations, strict=True)]
    )
    route_distances = np.maximum(route_distances * rng.normal(1.04, 0.03, size=n_rows), 120)

    previous_delay_base = rng.gamma(shape=1.4, scale=7.0, size=n_rows)
    no_delay_mask = rng.random(n_rows) < 0.42
    previous_leg_delay = np.where(no_delay_mask, rng.exponential(scale=1.5, size=n_rows), previous_delay_base)
    previous_leg_delay = np.clip(previous_leg_delay, 0, 180)

    turnaround_means = np.array([AIRCRAFT_TYPES[item]["turnaround_mean"] for item in aircraft])
    turnaround_time = rng.normal(loc=turnaround_means, scale=12.0, size=n_rows)
    turnaround_time = np.clip(turnaround_time, 22, 150)

    weather = _weather_severity(months, rng)
    base_congestion = np.array([AIRPORTS[origin]["congestion"] for origin in origins])
    peak_pressure = np.where(np.isin(hours, list(PEAK_HOURS)), 0.11, 0.0)
    day_pressure = np.where(np.isin(days, [5, 7]), 0.05, 0.0)
    airport_congestion = np.clip(
        base_congestion + peak_pressure + day_pressure + rng.normal(0.0, 0.08, size=n_rows),
        0.0,
        1.0,
    )

    crew_change_required = rng.random(n_rows) < np.clip(0.16 + (route_distances > 2500) * 0.14, 0.0, 0.5)
    maintenance_probabilities = np.array([AIRCRAFT_TYPES[item]["maintenance_probability"] for item in aircraft])
    maintenance_probabilities = maintenance_probabilities + (route_distances > 3500) * 0.02
    maintenance_flag = rng.random(n_rows) < maintenance_probabilities

    short_turnaround_pressure = np.maximum(0, 48 - turnaround_time)
    peak_departure_pressure = np.where(np.isin(hours, list(PEAK_HOURS)), 4.0, 0.0)
    weekend_pressure = np.where(np.isin(days, [5, 7]), 2.0, 0.0)
    long_route_pressure = np.minimum(route_distances / 1_000, 7.0) * 0.8

    delay_minutes = (
        rng.gamma(shape=1.6, scale=2.7, size=n_rows)
        + weather * 22.0
        + airport_congestion * 12.0
        + previous_leg_delay * 0.34
        + short_turnaround_pressure * 0.55
        + maintenance_flag.astype(int) * rng.normal(loc=18.0, scale=5.0, size=n_rows)
        + crew_change_required.astype(int) * 3.5
        + peak_departure_pressure * 0.75
        + weekend_pressure * 0.75
        + long_route_pressure * 0.55
        + rng.normal(loc=-15.0, scale=7.5, size=n_rows)
    )
    delay_minutes = np.clip(np.round(delay_minutes), 0, 240).astype(int)
    delay_risk = (delay_minutes >= 15).astype(int)

    df = pd.DataFrame(
        {
            "flight_id": [f"FL{index:06d}" for index in range(1, n_rows + 1)],
            "origin_airport": origins,
            "destination_airport": destinations,
            "aircraft_type": aircraft,
            "scheduled_departure_hour": hours.astype(int),
            "day_of_week": days.astype(int),
            "month": months.astype(int),
            "route_distance_km": np.round(route_distances, 0).astype(int),
            "previous_leg_delay_minutes": np.round(previous_leg_delay, 0).astype(int),
            "turnaround_time_minutes": np.round(turnaround_time, 0).astype(int),
            "weather_severity": np.round(weather, 3),
            "airport_congestion_score": np.round(airport_congestion, 3),
            "crew_change_required": crew_change_required.astype(bool),
            "maintenance_flag": maintenance_flag.astype(bool),
            "delay_minutes": delay_minutes,
            "delay_risk": delay_risk,
        }
    )

    return df[REQUIRED_COLUMNS]


def save_dataset(df: pd.DataFrame, output_path: str | None = None) -> None:
    """Save generated data to CSV."""
    ensure_directories()
    path = RAW_DATA_PATH if output_path is None else output_path
    df.to_csv(path, index=False)
    delay_rate = df["delay_risk"].mean()
    print(f"Saved {len(df):,} rows to {path}")
    print(f"Delay risk rate: {delay_rate:.1%}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic airline operations data.")
    parser.add_argument("--rows", type=int, default=DEFAULT_N_ROWS, help="Number of rows to generate.")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = generate_flight_data(n_rows=args.rows, random_state=args.seed)
    save_dataset(df)


if __name__ == "__main__":
    main()
