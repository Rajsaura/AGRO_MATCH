"""Fetch Phase 1 Tamil Nadu raw extracts from India Data Portal CKAN DataStore API.

Datasets (Tamil Nadu ONLY):
1. DES APY:                      f980409d-49a2-42ae-9eb0-182365005c04
2. UPAG APY:                     6f70d961-3a4f-4caa-b08f-f72f708791e1
3. District LGD Codes:           19df978a-675e-4ff5-8015-d0e1de447319
4. LUS - Area Under Crops:       adbda590-ac79-448f-95ff-2c455c538288
5. LUS - Crop Wise Irrigated Area: 0fb99c18-a1f7-46f0-b40d-ddffca021319
6. LUS - Sources of Irrigation:  ef174105-0886-45f2-bd0d-679c45e05845
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://ckandev.indiadataportal.com/api/3/action/datastore_search_sql"
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "phase1"

DATASETS = [
    ("des_apy", "f980409d-49a2-42ae-9eb0-182365005c04"),
    ("upag_apy", "6f70d961-3a4f-4caa-b08f-f72f708791e1"),
    ("lgd_districts", "19df978a-675e-4ff5-8015-d0e1de447319"),
    ("lus_area_under_crops", "adbda590-ac79-448f-95ff-2c455c538288"),
    ("lus_crop_wise_irrigated_area", "0fb99c18-a1f7-46f0-b40d-ddffca021319"),
    ("lus_sources_of_irrigation", "ef174105-0886-45f2-bd0d-679c45e05845"),
]

# Match Tamil Nadu regardless of capitalization or float-string state_code ('33' vs '33.0').
# Note: CKAN DataStore SQL blocks TRIM(), so avoid TRIM() in server-side SQL.
TN_WHERE = "LOWER(state_name) = 'tamil nadu' OR state_code IN ('33', '33.0')"


def sql_query(sql: str, retries: int = 3, timeout: int = 90) -> list[dict]:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(BASE_URL, params={"sql": sql}, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            if not payload.get("success"):
                raise RuntimeError(f"CKAN API returned success=False: {payload}")
            return payload["result"]["records"]
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError(f"Query failed after {retries} attempts: {last_err}\nSQL: {sql}")


def fetch_dataset(alias: str, resource_id: str, page_size: int = 25000) -> dict:
    count_sql = f'SELECT COUNT(*) AS cnt FROM "{resource_id}" WHERE {TN_WHERE}'
    expected = int(sql_query(count_sql)[0]["cnt"])

    # Also check for any typo/alternate TN spellings just in case
    alt_sql = (
        f'SELECT DISTINCT state_name, state_code, COUNT(*) AS cnt FROM "{resource_id}" '
        f"WHERE LOWER(state_name) LIKE '%tamil%' OR LOWER(state_name) LIKE '%madras%' "
        f"GROUP BY state_name, state_code"
    )
    alt_matches = sql_query(alt_sql)

    rows: list[dict] = []
    offset = 0
    while True:
        page_sql = (
            f'SELECT * FROM "{resource_id}" WHERE {TN_WHERE} '
            f'ORDER BY id ASC LIMIT {page_size} OFFSET {offset}'
        )
        batch = sql_query(page_sql)
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
        if len(batch) < page_size:
            break

    df = pd.DataFrame(rows)
    if "_id" in df.columns:
        df = df.drop(columns=["_id"])
    if "_full_text" in df.columns:
        df = df.drop(columns=["_full_text"])

    out_path = RAW_DIR / f"{alias}_tn_raw.csv"
    df.to_csv(out_path, index=False, encoding="utf-8")

    # Sanity check exact match and zero duplicate _id/id
    dup_id = int(df["id"].duplicated().sum()) if "id" in df.columns else 0
    ok = len(df) == expected
    status = "OK" if ok else "MISMATCH"
    print(
        f"[{status}] {alias:30s} | expected={expected:6d} fetched={len(df):6d} "
        f"| cols={len(df.columns):2d} | dup_id={dup_id} | size={out_path.stat().st_size:,} B"
    )
    if len(alt_matches) > 1:
        print(f"    NOTE alternate TN spellings: {alt_matches}")
    if not ok:
        raise RuntimeError(f"Row count mismatch for {alias}: expected {expected}, got {len(df)}")

    return {
        "alias": alias,
        "resource_id": resource_id,
        "expected_rows": expected,
        "fetched_rows": len(df),
        "columns": list(df.columns),
        "file_bytes": out_path.stat().st_size,
        "alt_state_matches": alt_matches,
        "query_filter": TN_WHERE,
    }


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for alias, rid in DATASETS:
        manifest.append(fetch_dataset(alias, rid))
    manifest_path = RAW_DIR / "fetch_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved manifest to {manifest_path}")


if __name__ == "__main__":
    main()
