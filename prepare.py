"""Generate fictional product histories and run the dashboard's scoring pipeline."""

import sys
import random
from collections import defaultdict
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "backend"))
from app.cache_io import save_raw_table, stamp_fetch_meta
from app.scoring import rebuild_scores
from app.timeutil import today_ts_amsterdam


def samples():
    rng = random.Random(72)
    rows = defaultdict(list)
    today = today_ts_amsterdam()

    def day(n):
        return today - pd.Timedelta(days=n)

    for i in range(1, 121):

        def add(table, **values):
            rows[table].append(dict(conf_id=i, **values))

        group = (i - 1) // 40
        kind = ["Football boots", "Training tops", "Goalkeeper gloves"][group]
        brand = ["Vela", "Orin", "Tavia"][i % 3]
        sku = f"ARC{i:03}"
        color = ["Blue", "White", "Black", "Coral", "Green"][i % 5]
        model = [
            "Sprint",
            "Apex",
            "Orbit",
            "Glide",
            "Tempo",
            "Vista",
            "Slate",
            "Pulse",
        ][(i - 1) % 40 // 5]
        age = 6 if i % 19 == 0 else rng.randint(55, 180)
        end = 5 if i % 11 == 0 else 145
        stock = [16, 35, 90, 155, 240, 480, 65, 110, 140, 58][i % 10]
        choice = [100, 85, 80, 85, 100, 95, 20, 90, 85, 60][i % 10]
        list_price = [150, 75, 90][group]
        price = list_price * 0.8
        cost = round(price * 0.48, 2)
        changed = 0 if age < 30 else {1: 9, 2: 9, 3: 2, 4: 5}.get(i % 10, 0)
        old = price + (12 if i % 10 in (1, 3) else -10) if changed else price
        if changed:
            add(
                "price_changes",
                date=day(changed),
                old_price=old,
                new_price=price,
                price_change=price - old,
            )
        add(
            "attr",
            sku=sku,
            name=f"{brand} {model} {kind} {color}",
            type=kind,
            product_type="C",
            main_category="Footwear"
            if not group
            else "Apparel"
            if group == 1
            else "Accessories",
            brand=brand,
            brand_cat="Core",
            is_teamwear=int(group == 1 and i % 2 == 0),
            first_day_on_sale=day(age),
            release_date=day(age),
            end_of_life=day(-end),
            rrp=list_price,
            sale_price=price,
            sale_price_exc_vat=price / 1.21,
            sales_choice=choice,
        )
        add(
            "stock",
            warehouse="CENTRAL",
            avg_ph_price=cost,
            stock_qty=stock,
            stock_value=stock * cost,
        )
        if i % 4 == 0 or i % 11 == 0 or i % 10 == 5:
            qty = 100 if i % 11 == 0 else rng.randint(30, 155)
            add(
                "stock_coming",
                warehouse="ARRIVALS",
                date_expected=day(-10),
                qty_coming=qty,
                value_coming=qty * cost,
            )
        add(
            "inbounded",
            date=day(min(23, age)),
            qty_inbounded=stock + 30,
            value_inbounded=(stock + 30) * cost,
        )
        for t in range(1, min(age, 50) + 1):
            actual = old if t > changed else price
            qty = rng.choice([0, 0, 1, 1, 2, 3])
            if i % 10 == 1:
                qty = 6 if t <= changed else 2
            if i % 10 == 2:
                qty = 1 if t <= changed else 4
            if i % 10 in (3, 5):
                qty = int(t % 13 == 0)
            if i % 10 == 0:
                qty = rng.randint(3, 7)
            if i % 10 == 7:
                qty = 5
            if i % 10 == 6:
                qty = int(t % 3 == 0)
            revenue = round(qty * actual / 1.21, 2)
            add(
                "sales",
                date=day(t),
                qty_sold_net=qty,
                qty_sold_gross=qty,
                turnover_net=revenue,
                margin_net=round(revenue - qty * cost, 2),
            )
            add(
                "daily_prices",
                date=day(t),
                min_sale_price=actual,
                max_sale_price=actual,
            )
            if t > 28:
                continue
            impr = 2 if i % 17 == 0 else rng.randint(180, 1050)
            clicks = round(impr * (0.002 if i % 10 == 9 else 0.012 + 0.005 * (i % 7)))
            conv = min(qty, clicks // 8)
            add(
                "gss",
                date=day(t),
                impressions=impr,
                clicks=clicks,
                cost=clicks * 0.32,
                conversions=conv,
                conversion_value=conv * actual,
            )
            if i % 5 != 4:
                for k, shop in enumerate(["Northlane", "Fieldhouse", "Westport"]):
                    offer = round(
                        price
                        * (0.75 if i % 10 in (3, 5) else 1.08 if i % 10 == 1 else 1)
                        + k * 3
                        + int(t > 15) * 2,
                        2,
                    )
                    add(
                        "competitor",
                        date=day(t),
                        name=shop,
                        competitor_id=k + 1,
                        price_without_shipping=offer,
                        price_with_shipping=offer + 3,
                    )
    return {name: pd.DataFrame(records) for name, records in rows.items()}


def main():
    tables = samples()
    for name, frame in tables.items():
        save_raw_table(name, frame)
    stamp_fetch_meta({"tables": {name: len(df) for name, df in tables.items()}})
    print(rebuild_scores()["actions"])


if __name__ == "__main__":
    main()
