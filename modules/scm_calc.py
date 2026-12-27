"""SCM calculator engine — pure formulas, zero API quota.

Every function is deterministic maths (no AI, no network), so the
Inventory Calculator suite works even when every AI engine is out of
quota. Inputs are validated and raise ValueError with a human message.
"""

import math
from statistics import NormalDist

# Service level % -> Z factor (standard normal quantile).
def z_for_service_level(service_level_pct):
    if not 50 < service_level_pct < 100:
        raise ValueError("Service level must be between 50% and 99.99%.")
    return NormalDist().inv_cdf(service_level_pct / 100.0)


def _positive(name, value, allow_zero=False):
    if value is None or (value < 0 if allow_zero else value <= 0):
        raise ValueError(f"{name} must be {'zero or more' if allow_zero else 'greater than zero'}.")
    return float(value)


def eoq(annual_demand, order_cost, holding_cost_per_unit_year):
    """Economic Order Quantity.

    Returns dict: eoq, orders_per_year, cycle_days, annual_order_cost,
    annual_holding_cost, total_annual_cost (excl. purchase cost),
    avg_inventory_units, avg_inventory_value_units (units only).
    """
    d = _positive("Annual demand", annual_demand)
    s = _positive("Order cost", order_cost)
    h = _positive("Holding cost per unit per year", holding_cost_per_unit_year)
    q = math.sqrt(2 * d * s / h)
    orders = d / q
    return {
        "eoq": q,
        "orders_per_year": orders,
        "cycle_days": 365.0 / orders,
        "annual_order_cost": orders * s,
        "annual_holding_cost": (q / 2) * h,
        "total_annual_cost": orders * s + (q / 2) * h,
        "avg_inventory_units": q / 2,
    }


def eoq_cost_curve(annual_demand, order_cost, holding_cost_per_unit_year, points=25):
    """(order_qty, order_cost, holding_cost, total) rows around the EOQ,
    for charting the classic U-curve."""
    base = eoq(annual_demand, order_cost, holding_cost_per_unit_year)["eoq"]
    rows = []
    for i in range(points):
        q = base * (0.25 + 2.25 * i / (points - 1))  # 0.25x .. 2.5x EOQ
        oc = annual_demand / q * order_cost
        hc = q / 2 * holding_cost_per_unit_year
        rows.append({"order_qty": round(q, 1), "ordering": round(oc, 2),
                     "holding": round(hc, 2), "total": round(oc + hc, 2)})
    return rows


def safety_stock(avg_daily_demand, std_daily_demand, avg_lead_days,
                 std_lead_days=0.0, service_level_pct=95.0):
    """Safety stock covering demand + lead-time variability.

    SS = Z * sqrt( L * sigma_d^2 + d^2 * sigma_L^2 )
    """
    d = _positive("Average daily demand", avg_daily_demand)
    sd = _positive("Daily demand std dev", std_daily_demand, allow_zero=True)
    lead = _positive("Average lead time (days)", avg_lead_days)
    sl = _positive("Lead time std dev (days)", std_lead_days, allow_zero=True)
    z = z_for_service_level(service_level_pct)
    ss = z * math.sqrt(lead * sd ** 2 + d ** 2 * sl ** 2)
    return {"safety_stock": ss, "z": z, "service_level_pct": service_level_pct}


def reorder_point(avg_daily_demand, avg_lead_days, safety_stock_units=0.0):
    """ROP = demand during lead time + safety stock."""
    d = _positive("Average daily demand", avg_daily_demand)
    lead = _positive("Average lead time (days)", avg_lead_days)
    ss = _positive("Safety stock", safety_stock_units, allow_zero=True)
    ddl = d * lead
    return {"demand_during_lead": ddl, "safety_stock": ss,
            "reorder_point": ddl + ss}


def days_of_supply(on_hand_units, avg_daily_demand):
    """How many days current stock lasts at current demand."""
    stock = _positive("On-hand units", on_hand_units, allow_zero=True)
    d = _positive("Average daily demand", avg_daily_demand)
    return {"days_of_supply": stock / d, "weeks_of_supply": stock / d / 7.0}


def inventory_turnover(cogs_annual, avg_inventory_value):
    """Turns + days in inventory (DIO)."""
    cogs = _positive("Annual COGS", cogs_annual)
    avg = _positive("Average inventory value", avg_inventory_value)
    turns = cogs / avg
    return {"turns": turns, "days_in_inventory": 365.0 / turns}


def abc_classification(items, a_cutoff_pct=80.0, b_cutoff_pct=95.0):
    """ABC by annual consumption value.

    items: list of dicts {sku, annual_units, unit_cost}.
    Returns rows sorted by value desc with cumulative %, class A/B/C,
    plus summary counts/value share per class.
    """
    if not items:
        raise ValueError("Add at least one SKU.")
    if not (0 < a_cutoff_pct < b_cutoff_pct <= 100):
        raise ValueError("Cutoffs must satisfy 0 < A < B <= 100.")
    rows = []
    for it in items:
        units = _positive(f"Annual units for {it.get('sku', '?')}",
                          it["annual_units"], allow_zero=True)
        cost = _positive(f"Unit cost for {it.get('sku', '?')}",
                         it["unit_cost"], allow_zero=True)
        rows.append({"sku": str(it["sku"]), "annual_units": units,
                     "unit_cost": cost, "annual_value": units * cost})
    total = sum(r["annual_value"] for r in rows)
    if total <= 0:
        raise ValueError("Total annual value is zero — check units/costs.")
    rows.sort(key=lambda r: r["annual_value"], reverse=True)
    cumulative = 0.0
    for r in rows:
        cumulative += r["annual_value"]
        r["value_pct"] = r["annual_value"] / total * 100
        r["cumulative_pct"] = cumulative / total * 100
        # Class by cumulative share BEFORE this item crosses the line:
        # an item that starts inside A territory stays A.
        start_pct = r["cumulative_pct"] - r["value_pct"]
        r["class"] = "A" if start_pct < a_cutoff_pct else (
            "B" if start_pct < b_cutoff_pct else "C")
    summary = {}
    for cls in "ABC":
        members = [r for r in rows if r["class"] == cls]
        summary[cls] = {
            "skus": len(members),
            "sku_pct": len(members) / len(rows) * 100,
            "value": sum(r["annual_value"] for r in members),
            "value_pct": sum(r["annual_value"] for r in members) / total * 100,
        }
    return {"rows": rows, "total_value": total, "summary": summary}


def landed_cost(unit_price, qty, freight=0.0, insurance=0.0, duty_pct=0.0,
                other_fees=0.0):
    """Landed cost per unit: price + freight + insurance + duty + fees."""
    price = _positive("Unit price", unit_price)
    q = _positive("Quantity", qty)
    fr = _positive("Freight", freight, allow_zero=True)
    ins = _positive("Insurance", insurance, allow_zero=True)
    duty_rate = _positive("Duty %", duty_pct, allow_zero=True)
    fees = _positive("Other fees", other_fees, allow_zero=True)
    goods = price * q
    duty = goods * duty_rate / 100.0
    total = goods + fr + ins + duty + fees
    return {"goods_value": goods, "duty": duty, "total_landed": total,
            "per_unit": total / q, "uplift_pct": (total / goods - 1) * 100}


def fill_rate(units_fulfilled, units_demanded):
    """Unit fill rate %."""
    dem = _positive("Units demanded", units_demanded)
    ful = _positive("Units fulfilled", units_fulfilled, allow_zero=True)
    if ful > dem:
        raise ValueError("Fulfilled cannot exceed demanded.")
    return {"fill_rate_pct": ful / dem * 100, "short_units": dem - ful}


def otif(on_time_orders, in_full_orders, total_orders):
    """OTIF approximation from on-time and in-full counts (assumes
    independence if only marginals known — labelled as estimate)."""
    total = _positive("Total orders", total_orders)
    ot = _positive("On-time orders", on_time_orders, allow_zero=True)
    inf = _positive("In-full orders", in_full_orders, allow_zero=True)
    if ot > total or inf > total:
        raise ValueError("On-time / in-full cannot exceed total orders.")
    return {"on_time_pct": ot / total * 100, "in_full_pct": inf / total * 100,
            "otif_estimate_pct": ot / total * inf / total * 100}
