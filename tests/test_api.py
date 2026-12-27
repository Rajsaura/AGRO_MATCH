"""Smoke tests for AgroMatch Phase 6 FastAPI backend (src/api/main.py)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_locate_lat_lon_thanjavur():
    r = client.get("/api/locate", params={"lat": 10.7870, "lon": 79.1378})
    assert r.status_code == 200
    data = r.json()
    assert data["nearest_district"] == "Thanjavur"
    assert data["outside_tamil_nadu"] is False
    assert data["distance_km"] < 30.0


def test_locate_outside_tn_warning():
    r = client.get("/api/locate", params={"lat": 28.6139, "lon": 77.2090})  # New Delhi
    assert r.status_code == 200
    data = r.json()
    assert data["outside_tamil_nadu"] is True
    assert data["warning"] is not None


def test_recommend_thanjavur_summer_and_fallback():
    r = client.post("/api/recommend", json={
        "district": "Thanjavur",
        "season": "Summer",
        "use_gw_model": False,
        "include_sunflower": True,
    })
    assert r.status_code == 200
    data = r.json()
    assert data["district"] == "Thanjavur"
    assert data["season"] == "Summer"
    assert len(data["suitability_top5"]) > 0
    assert len(data["recommendations"]) >= 2
    # Sunflower fallback row check
    sf = [c for c in data["recommendations"] if c["crop"] == "Sunflower"]
    assert len(sf) == 1
    assert sf[0]["economic_ranking_mode"] == "revenue_only_fallback"
    # Empirical interval & break-even check on Rice
    rice = [c for c in data["recommendations"] if c["crop"] == "Rice"][0]
    assert rice["yield_low_t_ha"] <= rice["final_yield_t_ha"] <= rice["yield_high_t_ha"]
    assert rice["break_even_price_rs_per_t"] is not None
    assert "Empirical prediction interval" in rice["interval_label"]
    assert len(rice["reliability_reason"]) > 10


def test_recommend_weather_simulator_override():
    base = client.post("/api/recommend", json={
        "district": "Coimbatore",
        "season": "Kharif",
        "use_gw_model": False,
    }).json()
    shock = client.post("/api/recommend", json={
        "district": "Coimbatore",
        "season": "Kharif",
        "use_gw_model": False,
        "weather_overrides": {
            "rainfall_delta_pct": -55.0,
            "temp_delta_c": 3.5,
            "soil_moisture_delta_pct": -30.0,
            "humidity_delta_pct": -15.0,
        },
    }).json()
    assert shock["weather_overrides_applied"] is True
    b_maize = [c for c in base["recommendations"] if c["crop"] == "Maize"][0]
    s_maize = [c for c in shock["recommendations"] if c["crop"] == "Maize"][0]
    assert s_maize["d_ood"] > b_maize["d_ood"]
    assert s_maize["reliability_lambda"] <= b_maize["reliability_lambda"]


def test_soil_profile_metadata():
    r = client.get("/api/soil/Thanjavur")
    assert r.status_code == 200
    data = r.json()
    assert data["district"] == "Thanjavur"
    assert data["data_source_type"] == "Aggregated (SHC 2023-25 district sample counts)"
    assert data["shc_sample_count"] > 1000
    assert "zinc_zn" in data["micronutrients_deficient_pct"]
    assert "nitrogen" in data["macronutrients"]


def test_research_summary():
    r = client.get("/api/research-summary")
    assert r.status_code == 200
    data = r.json()
    assert data["training_period"].startswith("2009-10")
    assert data["test_period"].startswith("2022-23")
    pop = [m for m in data["crop_suitability_vs_popularity_baseline"]["models"] if m["model"] == "Global_Popularity_Baseline"][0]
    assert pop["NDCG@3"] == 0.975
    assert len(data["yield_benchmarks_temporal"]) >= 6
    assert len(data["stress_test_a_missingness_macro_nrmse_pct"]) == 4
