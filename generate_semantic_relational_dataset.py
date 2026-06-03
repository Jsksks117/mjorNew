from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _make_output_dir(base_dir: Path) -> Path:
    output_dir = base_dir / "data" / "semantic_relational_test"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _choice(rng: np.random.Generator, values: list[str], size: int, p: list[float] | None = None) -> np.ndarray:
    return rng.choice(values, size=size, replace=True, p=p)


def _weighted_code_frame(prefix: str, count: int) -> list[str]:
    return [f"{prefix}{idx:03d}" for idx in range(1, count + 1)]


def generate_dataset(seed: int = 42) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    region_codes = _weighted_code_frame("RG", 8)
    store_codes = _weighted_code_frame("ST", 24)
    customer_codes = _weighted_code_frame("CU", 320)
    sku_codes = _weighted_code_frame("SKU", 64)

    regions = pd.DataFrame(
        {
            "region_code": region_codes,
            "region_group": _choice(rng, ["north", "south", "east", "west"], size=8),
            "avg_income_band": rng.integers(1, 6, size=8),
            "market_density": rng.integers(20, 100, size=8),
        }
    )

    stores = pd.DataFrame(
        {
            "store_code": store_codes,
            "region_code": _choice(rng, region_codes, size=24, p=[0.18, 0.16, 0.12, 0.14, 0.11, 0.1, 0.1, 0.09]),
            "store_format": _choice(rng, ["mall", "street", "flagship", "outlet"], size=24, p=[0.32, 0.34, 0.18, 0.16]),
            "staff_count": rng.integers(8, 65, size=24),
            "online_share": np.round(rng.uniform(0.05, 0.65, size=24), 3),
        }
    )

    customer_age_band = rng.integers(0, 6, size=320)
    customer_spend_band = rng.integers(0, 7, size=320)
    customer_region_pref = np.clip(
        customer_spend_band + rng.integers(-1, 2, size=320),
        0,
        len(region_codes) - 1,
    )
    customer_home_region_code = np.array([region_codes[idx] for idx in customer_region_pref])

    regional_store_map = stores.groupby("region_code")["store_code"].apply(list).to_dict()
    store_format_map = stores.set_index("store_code")["store_format"].to_dict()
    preferred_store_code = []
    for i in range(320):
        region_pool = regional_store_map.get(customer_home_region_code[i], store_codes)
        if customer_spend_band[i] >= 4:
            candidate_pool = [s for s in region_pool if store_format_map[s] in {"flagship", "mall"}] or region_pool
        else:
            candidate_pool = [s for s in region_pool if store_format_map[s] in {"street", "outlet"}] or region_pool
        preferred_store_code.append(rng.choice(candidate_pool))

    loyalty_score = (
        1.1 * customer_spend_band
        + 0.55 * customer_age_band
        + np.array([2 if store_format_map[s] in {"flagship", "mall"} else 0 for s in preferred_store_code])
        + np.array([1 if r in {"RG001", "RG002", "RG003"} else 0 for r in customer_home_region_code])
        + rng.normal(0.0, 0.55, size=320)
    )
    loyalty_tier = np.clip(np.round((loyalty_score - loyalty_score.min()) / (loyalty_score.max() - loyalty_score.min() + 1e-8) * 3.0), 0, 3).astype(int)

    customers = pd.DataFrame(
        {
            "customer_code": customer_codes,
            "home_region_code": customer_home_region_code,
            "preferred_store_code": np.array(preferred_store_code),
            "loyalty_tier": loyalty_tier,
            "age_band": customer_age_band,
            "spend_band": customer_spend_band,
        }
    )

    products = pd.DataFrame(
        {
            "sku": sku_codes,
            "category_code": _choice(rng, ["A", "B", "C", "D", "E", "F"], size=64),
            "price_band": rng.integers(0, 5, size=64),
            "margin_band": rng.integers(0, 5, size=64),
            "seasonality": rng.integers(0, 4, size=64),
        }
    )

    order_count = 480
    order_nos = [f"O{idx:06d}" for idx in range(1, order_count + 1)]
    chosen_customer_idx = rng.integers(0, len(customers), size=order_count)
    chosen_store_idx = rng.integers(0, len(stores), size=order_count)
    chosen_customers = customers.iloc[chosen_customer_idx].reset_index(drop=True)
    chosen_stores = stores.iloc[chosen_store_idx].reset_index(drop=True)

    order_values = (
        42.0
        + chosen_customers["loyalty_tier"].to_numpy() * 9.0
        + chosen_customers["spend_band"].to_numpy() * 2.5
        + chosen_stores["online_share"].to_numpy() * 35.0
        + rng.normal(0.0, 8.0, size=order_count)
    ).round(2)
    priority_flag = (
        (chosen_customers["loyalty_tier"].to_numpy() >= 2)
        | (chosen_stores["store_format"].isin(["flagship", "outlet"])).to_numpy()
        | (order_values > np.quantile(order_values, 0.62))
    ).astype(int)

    orders = pd.DataFrame(
        {
            "order_no": order_nos,
            "customer_code": chosen_customers["customer_code"].to_numpy(),
            "store_code": chosen_stores["store_code"].to_numpy(),
            "order_channel": _choice(rng, ["app", "web", "store", "phone"], size=order_count, p=[0.34, 0.31, 0.26, 0.09]),
            "order_value": order_values,
            "priority_flag": priority_flag,
        }
    )

    item_count = 960
    order_item_orders = _choice(rng, orders["order_no"].tolist(), size=item_count)
    order_item_products = _choice(rng, products["sku"].tolist(), size=item_count)
    order_lookup = orders.set_index("order_no")
    product_lookup = products.set_index("sku")

    item_quantity = rng.integers(1, 5, size=item_count)
    discount_band = np.clip(
        product_lookup.loc[order_item_products, "price_band"].to_numpy() + rng.integers(-1, 2, size=item_count),
        0,
        4,
    )
    item_value = (
        item_quantity * (14.0 + product_lookup.loc[order_item_products, "margin_band"].to_numpy() * 4.5)
        + order_lookup.loc[order_item_orders, "priority_flag"].to_numpy() * 5.0
        + rng.normal(0.0, 3.5, size=item_count)
    ).round(2)

    order_items = pd.DataFrame(
        {
            "item_no": [f"I{idx:06d}" for idx in range(1, item_count + 1)],
            "order_no": order_item_orders,
            "sku": order_item_products,
            "quantity": item_quantity,
            "discount_band": discount_band,
            "item_value": item_value,
        }
    )

    shipment_count = order_count
    shipments = pd.DataFrame(
        {
            "shipment_no": [f"SHP{idx:06d}" for idx in range(1, shipment_count + 1)],
            "order_no": orders["order_no"].to_numpy(),
            "shipping_region_code": orders["store_code"].map(
                stores.set_index("store_code")["region_code"]
            ).to_numpy(),
            "carrier_code": _choice(rng, ["C1", "C2", "C3", "C4"], size=shipment_count),
            "expedited_flag": (
                (orders["priority_flag"].to_numpy() == 1)
                | (orders["order_value"].to_numpy() > np.quantile(orders["order_value"], 0.75))
            ).astype(int),
            "transit_days": np.clip(
                2 + rng.integers(0, 8, size=shipment_count)
                - (orders["priority_flag"].to_numpy() * 2),
                1,
                14,
            ),
        }
    )

    return {
        "regions": regions,
        "stores": stores,
        "customers": customers,
        "products": products,
        "orders": orders,
        "order_items": order_items,
        "shipments": shipments,
    }


def write_dataset(dataset: dict[str, pd.DataFrame], output_dir: Path) -> None:
    for table_name, df in dataset.items():
        path = output_dir / f"confidential_{table_name}.csv"
        df.to_csv(path, index=False)

    manifest = {
        "tables": {name: {"rows": int(len(df)), "columns": list(df.columns)} for name, df in dataset.items()},
        "relationships": [
            ["regions", "region_code", "stores", "region_code"],
            ["regions", "region_code", "customers", "home_region_code"],
            ["stores", "store_code", "customers", "preferred_store_code"],
            ["customers", "customer_code", "orders", "customer_code"],
            ["stores", "store_code", "orders", "store_code"],
            ["orders", "order_no", "order_items", "order_no"],
            ["products", "sku", "order_items", "sku"],
            ["orders", "order_no", "shipments", "order_no"],
        ],
    }
    (output_dir / "schema_summary.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a semantic multi-relational benchmark dataset.")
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
    print(f"Wrote semantic relational dataset to {output_dir}")
    for name, df in dataset.items():
        print(f"  {name}: {len(df)} rows, {len(df.columns)} columns")


if __name__ == "__main__":
    main()