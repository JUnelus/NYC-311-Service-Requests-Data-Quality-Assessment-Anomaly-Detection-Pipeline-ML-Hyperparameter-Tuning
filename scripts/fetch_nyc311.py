from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

try:
    from scripts.pipeline_utils import DEFAULT_RAW_DATA_PATH, ensure_parent_dir, resolve_project_path
except ModuleNotFoundError:
    from pipeline_utils import DEFAULT_RAW_DATA_PATH, ensure_parent_dir, resolve_project_path

NYC311_URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"
DEFAULT_LIMIT = 10_000
PAGE_SIZE = 2_000
MIN_PAGE_SIZE = 250
COLUMNS = (
    "unique_key",
    "created_date",
    "closed_date",
    "agency",
    "complaint_type",
    "descriptor",
    "location_type",
    "incident_zip",
    "city",
    "borough",
    "latitude",
    "longitude",
)


def fetch_nyc311(limit=DEFAULT_LIMIT, output_csv=None, timeout=30):
    if limit <= 0:
        raise ValueError("NYC 311 request limit must be positive.")

    retry = Retry(
        total=3,
        allowed_methods={"GET"},
        status_forcelist=(429, 500, 502, 503, 504),
        backoff_factor=2,
        raise_on_status=False,
    )
    rows = []
    batch_size = PAGE_SIZE
    params = {
        "$select": ",".join(COLUMNS),
        "$order": "created_date DESC, unique_key DESC",
    }
    with requests.Session() as session:
        session.mount(NYC311_URL, HTTPAdapter(max_retries=retry))
        while len(rows) < limit:
            page_size = min(batch_size, limit - len(rows))
            params["$limit"] = page_size
            try:
                response = session.get(NYC311_URL, params=params, timeout=timeout)
                response.raise_for_status()
                page = response.json()
            except requests.RequestException as exc:
                if (
                    isinstance(exc, requests.HTTPError)
                    and exc.response is not None
                    and exc.response.status_code == 503
                    and page_size > MIN_PAGE_SIZE
                ):
                    batch_size = max(MIN_PAGE_SIZE, page_size // 2)
                    print(
                        f"NYC Open Data returned HTTP 503 after {len(rows)} rows. "
                        f"Retrying with {batch_size} rows per page."
                    )
                    continue
                raise RuntimeError(f"NYC Open Data request failed after {len(rows)} rows: {exc}") from exc

            if not isinstance(page, list) or len(page) > page_size or any(
                not isinstance(row, dict) or not row.get("unique_key") for row in page
            ):
                raise ValueError(f"Unexpected NYC Open Data response after {len(rows)} rows.")

            rows.extend(page)
            if len(page) < page_size or len(rows) == limit:
                break

            # Continue after the last row, including when several requests share a timestamp.
            last_row = page[-1]
            created_date = last_row.get("created_date")
            if not isinstance(created_date, str) or not created_date:
                raise ValueError(f"Missing NYC 311 pagination timestamp after {len(rows)} rows.")
            timestamp = created_date.replace("'", "''")
            key = str(last_row["unique_key"]).replace("'", "''")
            params["$where"] = (
                f"created_date < '{timestamp}' OR "
                f"(created_date = '{timestamp}' AND unique_key < '{key}')"
            )

    if not rows:
        raise ValueError("NYC Open Data returned no service requests.")
    if len({row["unique_key"] for row in rows}) != len(rows):
        raise ValueError("NYC Open Data returned duplicate request IDs across the fetched rows.")

    df = pd.DataFrame(rows)
    df = df[[column for column in COLUMNS if column in df.columns]]
    csv_path = resolve_project_path(output_csv, DEFAULT_RAW_DATA_PATH)
    ensure_parent_dir(csv_path)
    # Close the temporary file before replacing the destination for Windows compatibility.
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=csv_path.parent, delete=False)
    temp_path = Path(temp.name)
    try:
        with temp:
            df.to_csv(temp, index=False, lineterminator="\n")
        temp_path.replace(csv_path)
    finally:
        temp_path.unlink(missing_ok=True)

    print(f"Fetched and saved {len(df)} records to {csv_path}.")
    return df


if __name__ == "__main__":
    fetch_nyc311()
