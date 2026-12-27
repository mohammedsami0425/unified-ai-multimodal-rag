import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules import scm_calc, scm_data


def test_eoq_known_values():
    r = scm_calc.eoq(12000, 1500, 40)
    assert r["eoq"] == pytest.approx(math.sqrt(2 * 12000 * 1500 / 40))
    # At EOQ ordering cost == holding cost.
    assert r["annual_order_cost"] == pytest.approx(r["annual_holding_cost"])
    assert r["orders_per_year"] == pytest.approx(12000 / r["eoq"])


def test_eoq_curve_minimum_near_eoq():
    rows = scm_calc.eoq_cost_curve(12000, 1500, 40)
    best = min(rows, key=lambda x: x["total"])
    eoq = scm_calc.eoq(12000, 1500, 40)["eoq"]
    assert abs(best["order_qty"] - eoq) / eoq < 0.15


def test_safety_stock_and_rop():
    r = scm_calc.safety_stock(120, 35, 7, 1.5, 95)
    assert r["z"] == pytest.approx(1.645, abs=0.01)
    expected = r["z"] * math.sqrt(7 * 35 ** 2 + 120 ** 2 * 1.5 ** 2)
    assert r["safety_stock"] == pytest.approx(expected)
    rop = scm_calc.reorder_point(120, 7, r["safety_stock"])
    assert rop["reorder_point"] == pytest.approx(840 + r["safety_stock"])
    # Higher service level -> more buffer.
    assert scm_calc.safety_stock(120, 35, 7, 1.5, 99)["safety_stock"] > r["safety_stock"]


def test_days_of_supply_and_turns():
    assert scm_calc.days_of_supply(5400, 120)["days_of_supply"] == 45
    t = scm_calc.inventory_turnover(4800000, 800000)
    assert t["turns"] == 6
    assert t["days_in_inventory"] == pytest.approx(365 / 6)


def test_abc_classification():
    items = [{"sku": f"S{i}", "annual_units": u, "unit_cost": c}
             for i, (u, c) in enumerate(
                 [(24000, 85), (18000, 60), (9000, 140), (30000, 12),
                  (4500, 210), (60000, 4), (2200, 95), (15000, 18),
                  (800, 320), (40000, 6)])]
    r = scm_calc.abc_classification(items)
    assert r["rows"][0]["annual_value"] >= r["rows"][-1]["annual_value"]
    assert r["rows"][-1]["cumulative_pct"] == pytest.approx(100)
    assert sum(r["summary"][c]["skus"] for c in "ABC") == 10
    assert r["summary"]["A"]["value_pct"] >= 70
    assert all(row["class"] in "ABC" for row in r["rows"])


def test_landed_cost_fill_otif():
    r = scm_calc.landed_cost(450, 2000, 85000, 9000, 10, 15000)
    assert r["goods_value"] == 900000
    assert r["duty"] == 90000
    assert r["per_unit"] == pytest.approx((900000 + 85000 + 9000 + 90000 + 15000) / 2000)
    assert scm_calc.fill_rate(9650, 10000)["fill_rate_pct"] == pytest.approx(96.5)
    o = scm_calc.otif(920, 945, 1000)
    assert o["otif_estimate_pct"] == pytest.approx(0.92 * 0.945 * 100)


def test_validation():
    with pytest.raises(ValueError):
        scm_calc.eoq(0, 100, 10)
    with pytest.raises(ValueError):
        scm_calc.safety_stock(10, 5, 7, service_level_pct=100)
    with pytest.raises(ValueError):
        scm_calc.abc_classification([])
    with pytest.raises(ValueError):
        scm_calc.fill_rate(11, 10)


def test_reference_data_complete():
    codes = [t["code"] for t in scm_data.INCOTERMS]
    assert codes == ["EXW", "FCA", "FAS", "FOB", "CFR", "CIF", "CPT",
                     "CIP", "DAP", "DPU", "DDP"]
    assert len(scm_data.POLISH_SCM) >= 25
    assert all(len(w) == 4 for w in scm_data.POLISH_SCM)
