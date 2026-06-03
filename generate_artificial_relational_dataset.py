from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _make_output_dir(base_dir: Path) -> Path:
    output_dir = base_dir / "data" / "artificial_relational_test"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def _sample_weight(rng: np.random.Generator, fare_class: np.ndarray, loyalty_tier: np.ndarray) -> np.ndarray:
    base = rng.normal(loc=16.0, scale=4.0, size=fare_class.shape[0])
    fare_boost = np.select(
        [fare_class == 0, fare_class == 1, fare_class == 2, fare_class >= 3],
        [1.5, 0.8, -0.2, -1.5],
        default=0.0,
    )
    loyalty_shift = np.select(
        [loyalty_tier == 0, loyalty_tier == 1, loyalty_tier == 2, loyalty_tier >= 3],
        [1.8, 0.7, -0.6, -1.8],
        default=0.0,
    )
    weight = base + fare_boost + loyalty_shift
    return np.clip(weight, 2.0, 36.0).round(1)


def generate_dataset(seed: int = 42) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    airports = pd.DataFrame(
        {
            "id": np.arange(1, 17),
            "region": rng.integers(0, 4, size=16),
            "hub_score": rng.integers(20, 100, size=16),
            "capacity": rng.integers(1_000, 8_000, size=16),
        }
    )

    passengers = pd.DataFrame(
        {
            "id": np.arange(1, 1401),
            "home_region": rng.integers(0, 4, size=1400),
            "loyalty_tier": rng.choice([0, 1, 2, 3], size=1400, p=[0.28, 0.34, 0.24, 0.14]),
            "age_group": rng.integers(0, 5, size=1400),
            "income_band": rng.integers(0, 6, size=1400),
        }
    )

    flights = pd.DataFrame(
        {
            "id": np.arange(1, 721),
            "airport_id": rng.choice(airports["id"], size=720, replace=True),
            "departure_slot": rng.integers(0, 6, size=720),
            "route_band": rng.integers(0, 4, size=720),
            "distance_km": rng.integers(120, 4200, size=720),
        }
    )

    flights["delay_risk"] = np.clip(
        (flights["route_band"].to_numpy() * 0.25)
        + (flights["distance_km"].to_numpy() / 5000.0)
        + rng.normal(0.0, 0.15, size=720),
        0.0,
        1.0,
    ).round(3)

    ticket_passenger_ids = rng.choice(passengers["id"], size=1400, replace=False)
    ticket_flight_ids = rng.choice(flights["id"], size=1400, replace=True)

    ticket_flights = flights.set_index("id").loc[ticket_flight_ids].reset_index()
    ticket_passengers = passengers.set_index("id").loc[ticket_passenger_ids].reset_index()

    fare_class = np.clip(
        ticket_passengers["loyalty_tier"].to_numpy()
        + rng.integers(0, 3, size=1400)
        + (ticket_flights["route_band"].to_numpy() >= 2).astype(int),
        0,
        3,
    )
    purchase_channel = np.where(ticket_passengers["loyalty_tier"].to_numpy() >= 2, 0, rng.integers(0, 5, size=1400))
    seat_zone = np.where(ticket_flights["distance_km"].to_numpy() > 2200, 0, rng.integers(0, 3, size=1400))
    ticket_price = (
        90.0
        + ticket_flights["distance_km"].to_numpy() * 0.21
        + fare_class * 110.0
        - ticket_passengers["loyalty_tier"].to_numpy() * 18.0
        + rng.normal(0.0, 30.0, size=1400)
    ).round(2)

    tickets = pd.DataFrame(
        {
            "id": np.arange(1, 1401),
            "passenger_id": ticket_passenger_ids,
            "flight_id": ticket_flight_ids,
            "fare_class": fare_class,
            "purchase_channel": purchase_channel,
            "seat_zone": seat_zone,
            "ticket_price": ticket_price,
        }
    )

    baggage_weight = _sample_weight(rng, fare_class, ticket_passengers["loyalty_tier"].to_numpy())
    oversize = ((baggage_weight > 22.0) | (fare_class == 0) | (ticket_flights["delay_risk"].to_numpy() > 0.72)).astype(int)

    priority_logit = (
        1.9 * ticket_passengers["loyalty_tier"].to_numpy()
        + 0.9 * (fare_class >= 2).astype(int)
        + 0.7 * (seat_zone == 0).astype(int)
        - 1.2 * oversize
        - 0.06 * (baggage_weight - 14.0)
        - 0.5 * (purchase_channel >= 3).astype(int)
        + rng.normal(0.0, 0.35, size=1400)
    )
    priority_threshold = float(np.quantile(priority_logit, 0.5))
    is_priority = (priority_logit > priority_threshold).astype(int)

    baggage = pd.DataFrame(
        {
            "id": np.arange(1, 1401),
            "ticket_id": np.arange(1, 1401),
            "weight": baggage_weight,
            "oversize": oversize,
            "fare_class": fare_class,
            "purchase_channel": purchase_channel,
            "loyalty_tier": ticket_passengers["loyalty_tier"].to_numpy(),
            "distance_band": np.where(ticket_flights["distance_km"].to_numpy() > 2200, 2, np.where(ticket_flights["distance_km"].to_numpy() > 900, 1, 0)),
            "is_priority": is_priority,
        }
    )

    claim_ids = np.arange(1, 521)
    claim_baggage_ids = rng.choice(baggage["id"], size=520, replace=False)
    claims = pd.DataFrame(
        {
            "id": claim_ids,
            "baggage_id": claim_baggage_ids,
            "claim_type": rng.integers(0, 5, size=520),
            "claim_amount": (
                rng.gamma(shape=2.5, scale=145.0, size=520)
                + baggage.set_index("id").loc[claim_baggage_ids, "weight"].to_numpy() * 7.5
            ).round(2),
            "resolved": rng.choice([0, 1], size=520, p=[0.35, 0.65]),
        }
    )

    return {
        "airports": airports,
        "passengers": passengers,
        "flights": flights,
        "tickets": tickets,
        "baggage": baggage,
        "claims": claims,
    }


def write_dataset(dataset: dict[str, pd.DataFrame], output_dir: Path) -> None:
    for table_name, df in dataset.items():
        path = output_dir / f"confidential_{table_name}.csv"
        df.to_csv(path, index=False)

    manifest = {
        "tables": {name: {"rows": int(len(df)), "columns": list(df.columns)} for name, df in dataset.items()},
        "relationships": [
            ["airports", "id", "flights", "airport_id"],
            ["passengers", "id", "tickets", "passenger_id"],
            ["flights", "id", "tickets", "flight_id"],
            ["tickets", "id", "baggage", "ticket_id"],
            ["baggage", "id", "claims", "baggage_id"],
        ],
    }
    (output_dir / "schema_summary.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an artificial six-table relational benchmark dataset.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    if args.output:
        output_dir = Path(args.output).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = _make_output_dir(base_dir)

    dataset = generate_dataset(seed=args.seed)
    write_dataset(dataset, output_dir)
    print(f"Wrote artificial dataset to {output_dir}")
    for name, df in dataset.items():
        print(f"  {name}: {len(df)} rows, {len(df.columns)} columns")


if __name__ == "__main__":
    main()