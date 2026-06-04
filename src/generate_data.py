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
AIRCRAFT_PROBABILITIES = (0.27, 0.18, 0.27, 0.10, 0.09, 0.09)
DAY_OF_WEEK_WEIGHTS = (0.95, 1.00, 1.00, 1.05, 1.25, 0.90, 1.15)
MONTH_WEIGHTS = (0.90, 0.88, 0.96, 1.00, 1.08, 1.15, 1.25, 1.22, 1.06, 1.00, 0.94, 1.10)

DELAY_COEFFICIENTS = {
    "weather": 22.0,
    "congestion": 12.0,
    "previous_leg_delay": 0.34,
    "short_turnaround": 0.55,
    "crew_change": 3.5,
    "peak_departure": 0.75,
    "weekend": 0.75,
    "long_route": 0.55,
}
MAINTENANCE_DELAY_MEAN = 18.0
MAINTENANCE_DELAY_STD = 5.0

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


def _validate_row_count(n_rows: int) -> None:
    if n_rows <= 0:
        raise ValueError("n_rows must be a positive integer.")


def _normalized(values: list[float] | tuple[float, ...] | np.ndarray) -> np.ndarray:
    weights = np.array(values, dtype=float)
    return weights / weights.sum()


def _sample_schedule(
    n_rows: int,
    rng: np.random.Generator,
    airports: np.ndarray,
    aircraft_types: np.ndarray,
) -> dict[str, np.ndarray]:
    airport_probabilities = _normalized([AIRPORTS[airport]["congestion"] for airport in airports])
    hour_weights = _normalized(
        [0.35 if hour < 5 else 1.75 if hour in PEAK_HOURS else 1.0 for hour in range(24)]
    )

    origins = rng.choice(airports, size=n_rows, p=airport_probabilities)
    return {
        "origins": origins,
        "destinations": _choose_destinations(origins, rng),
        "aircraft": rng.choice(aircraft_types, size=n_rows, p=AIRCRAFT_PROBABILITIES),
        "hours": rng.choice(np.arange(24), size=n_rows, p=hour_weights),
        "days": rng.choice(np.arange(1, 8), size=n_rows, p=_normalized(DAY_OF_WEEK_WEIGHTS)),
        "months": rng.choice(np.arange(1, 13), size=n_rows, p=_normalized(MONTH_WEIGHTS)),
    }


def _route_distances_km(
    origins: np.ndarray,
    destinations: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    route_distances = np.array(
        [
            haversine_distance_km(origin, destination)
            for origin, destination in zip(origins, destinations, strict=True)
        ]
    )
    return np.maximum(route_distances * rng.normal(1.04, 0.03, size=len(origins)), 120)


def _previous_leg_delays(n_rows: int, rng: np.random.Generator) -> np.ndarray:
    previous_delay_base = rng.gamma(shape=1.4, scale=7.0, size=n_rows)
    no_delay_mask = rng.random(n_rows) < 0.42
    previous_leg_delay = np.where(no_delay_mask, rng.exponential(scale=1.5, size=n_rows), previous_delay_base)
    return np.clip(previous_leg_delay, 0, 180)


def _turnaround_times(aircraft: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    turnaround_means = np.array([AIRCRAFT_TYPES[item]["turnaround_mean"] for item in aircraft])
    turnaround_time = rng.normal(loc=turnaround_means, scale=12.0, size=len(aircraft))
    return np.clip(turnaround_time, 22, 150)


def _airport_congestion_scores(
    origins: np.ndarray,
    hours: np.ndarray,
    days: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    base_congestion = np.array([AIRPORTS[origin]["congestion"] for origin in origins])
    peak_pressure = np.where(np.isin(hours, list(PEAK_HOURS)), 0.11, 0.0)
    day_pressure = np.where(np.isin(days, [5, 7]), 0.05, 0.0)
    return np.clip(
        base_congestion + peak_pressure + day_pressure + rng.normal(0.0, 0.08, size=len(origins)),
        0.0,
        1.0,
    )


def _operational_flags(
    aircraft: np.ndarray,
    route_distances: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    crew_change_required = rng.random(len(aircraft)) < np.clip(0.16 + (route_distances > 2500) * 0.14, 0.0, 0.5)
    maintenance_probabilities = np.array([AIRCRAFT_TYPES[item]["maintenance_probability"] for item in aircraft])
    maintenance_probabilities = maintenance_probabilities + (route_distances > 3500) * 0.02
    maintenance_flag = rng.random(len(aircraft)) < maintenance_probabilities
    return crew_change_required, maintenance_flag


def _delay_minutes(
    route_distances: np.ndarray,
    previous_leg_delay: np.ndarray,
    turnaround_time: np.ndarray,
    weather: np.ndarray,
    airport_congestion: np.ndarray,
    crew_change_required: np.ndarray,
    maintenance_flag: np.ndarray,
    hours: np.ndarray,
    days: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    short_turnaround_pressure = np.maximum(0, 48 - turnaround_time)
    peak_departure_pressure = np.where(np.isin(hours, list(PEAK_HOURS)), 4.0, 0.0)
    weekend_pressure = np.where(np.isin(days, [5, 7]), 2.0, 0.0)
    long_route_pressure = np.minimum(route_distances / 1_000, 7.0) * 0.8

    delay_minutes = (
        rng.gamma(shape=1.6, scale=2.7, size=len(route_distances))
        + weather * DELAY_COEFFICIENTS["weather"]
        + airport_congestion * DELAY_COEFFICIENTS["congestion"]
        + previous_leg_delay * DELAY_COEFFICIENTS["previous_leg_delay"]
        + short_turnaround_pressure * DELAY_COEFFICIENTS["short_turnaround"]
        + maintenance_flag.astype(int)
        * rng.normal(loc=MAINTENANCE_DELAY_MEAN, scale=MAINTENANCE_DELAY_STD, size=len(route_distances))
        + crew_change_required.astype(int) * DELAY_COEFFICIENTS["crew_change"]
        + peak_departure_pressure * DELAY_COEFFICIENTS["peak_departure"]
        + weekend_pressure * DELAY_COEFFICIENTS["weekend"]
        + long_route_pressure * DELAY_COEFFICIENTS["long_route"]
        + rng.normal(loc=-15.0, scale=7.5, size=len(route_distances))
    )
    return np.clip(np.round(delay_minutes), 0, 240).astype(int)


def generate_flight_data(
    n_rows: int = DEFAULT_N_ROWS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Generate synthetic flight operations data."""
    _validate_row_count(n_rows)
    rng = np.random.default_rng(random_state)
    airports = np.array(list(AIRPORTS.keys()))
    aircraft_types = np.array(list(AIRCRAFT_TYPES.keys()))

    schedule = _sample_schedule(n_rows, rng, airports, aircraft_types)
    origins = schedule["origins"]
    destinations = schedule["destinations"]
    aircraft = schedule["aircraft"]
    hours = schedule["hours"]
    days = schedule["days"]
    months = schedule["months"]

    route_distances = _route_distances_km(origins, destinations, rng)
    previous_leg_delay = _previous_leg_delays(n_rows, rng)
    turnaround_time = _turnaround_times(aircraft, rng)
    weather = _weather_severity(months, rng)
    airport_congestion = _airport_congestion_scores(origins, hours, days, rng)
    crew_change_required, maintenance_flag = _operational_flags(aircraft, route_distances, rng)
    delay_minutes = _delay_minutes(
        route_distances,
        previous_leg_delay,
        turnaround_time,
        weather,
        airport_congestion,
        crew_change_required,
        maintenance_flag,
        hours,
        days,
        rng,
    )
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
