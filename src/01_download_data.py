"""Step 1: Download the raw earthquake catalog.

Sources (standard FDSN event web services, both public):
  - USGS ComCat: https://earthquake.usgs.gov/fdsnws/event/1/query
  - EMSC       : https://www.seismicportal.eu/fdsnws/event/1/query

The AFAD API (servisnet.afad.gov.tr/.../apiv2/event/filter) only returns the last
few days; the historical catalog is only available through its web interface.
FDSN services are used so that the data can be reproduced by a script.

Usage:  python src/01_download_data.py         (downloads both sources)
        python src/01_download_data.py usgs
"""
import io
import sys
import time
from pathlib import Path

import pandas as pd
import requests

from config import DOWNLOAD_END, DOWNLOAD_MIN_MAG, DOWNLOAD_START, RAW_DIR, REGION

SOURCES = {
    "usgs": "https://earthquake.usgs.gov/fdsnws/event/1/query",
    "emsc": "https://www.seismicportal.eu/fdsnws/event/1/query",
}
MAX_EVENTS = 20000  # per-request limit of both services


def download_chunk(source: str, start: str, end: str) -> pd.DataFrame:
    params = {
        "starttime": start,
        "endtime": end,
        "minlatitude": REGION["lat_min"],
        "maxlatitude": REGION["lat_max"],
        "minlongitude": REGION["lon_min"],
        "maxlongitude": REGION["lon_max"],
        "minmagnitude": DOWNLOAD_MIN_MAG,
        "orderby": "time-asc",
    }
    if source == "usgs":
        params["format"] = "csv"
    else:
        params["format"] = "text"
        params["limit"] = MAX_EVENTS
    for attempt in range(5):
        try:
            r = requests.get(SOURCES[source], params=params, timeout=180)
            if r.status_code == 204 or not r.text.strip():
                return pd.DataFrame()
            r.raise_for_status()
            break
        except requests.RequestException as e:
            print(f"  error ({e}), retrying...")
            time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"could not download {source} {start}-{end}")

    if source == "usgs":
        df = pd.read_csv(io.StringIO(r.text))
        df = df.rename(columns={"latitude": "lat", "longitude": "lon", "magType": "mag_type",
                                "id": "event_id"})
    else:
        df = pd.read_csv(io.StringIO(r.text), sep="|")
        df.columns = [c.lstrip("#").strip() for c in df.columns]
        df = df.rename(columns={"Time": "time", "Latitude": "lat", "Longitude": "lon",
                                "Depth/km": "depth", "Magnitude": "mag",
                                "MagType": "mag_type", "EventID": "event_id"})
    return df[["event_id", "time", "lat", "lon", "depth", "mag", "mag_type"]]


def download(source: str) -> Path:
    # Yearly chunks; quarterly for EMSC since one year may exceed the request limit.
    freq = "QS" if source == "emsc" else "YS"
    bounds = list(pd.date_range(DOWNLOAD_START, DOWNLOAD_END, freq=freq))
    bounds = sorted(set([pd.Timestamp(DOWNLOAD_START)] + bounds + [pd.Timestamp(DOWNLOAD_END)]))
    chunks = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        df = download_chunk(source, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        if len(df) >= MAX_EVENTS:
            raise RuntimeError(f"{source} chunk starting {start.date()} hit the request limit")
        print(f"{source} {start.date()} -> {end.date()}: {len(df)} events", flush=True)
        chunks.append(df)
        time.sleep(1)
    catalog = pd.concat(chunks, ignore_index=True).drop_duplicates("event_id")
    path = RAW_DIR / f"catalog_{source}.csv"
    catalog.to_csv(path, index=False)
    print(f"-> {path} ({len(catalog)} events)")
    return path


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for s in (sys.argv[1:] or list(SOURCES)):
        download(s)
