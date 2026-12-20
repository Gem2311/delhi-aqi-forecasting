"""Download hourly PM2.5 for one OpenAQ location from the public OpenAQ S3 archive.

Default: location 8118, US Diplomatic Post New Delhi (Chanakyapuri), 2017-2025.
Writes data/delhi_pm25_hourly.csv with columns: datetime (IST), pm25 (ug/m3).

Usage: python scripts/download_openaq.py [--location 8118] [--years 2017-2025]
"""
import argparse
import gzip
import io
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

BUCKET = "https://openaq-data-archive.s3.amazonaws.com"


def list_keys(prefix):
    keys, token = [], None
    while True:
        url = f"{BUCKET}/?list-type=2&prefix={urllib.parse.quote(prefix)}&max-keys=1000"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token, safe="")
        xml = urllib.request.urlopen(url).read().decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", xml)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            return keys
        token = m.group(1)


def fetch(key):
    raw = urllib.request.urlopen(f"{BUCKET}/{key}").read()
    return pd.read_csv(io.BytesIO(gzip.decompress(raw)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--location", type=int, default=8118)
    ap.add_argument("--years", default="2017-2025")
    ap.add_argument("--out", default="data/delhi_pm25_hourly.csv")
    a = ap.parse_args()
    y0, y1 = map(int, a.years.split("-"))

    keys = []
    for y in range(y0, y1 + 1):
        keys += list_keys(f"records/csv.gz/locationid={a.location}/year={y}/")
    print(f"{len(keys)} daily files")
    with ThreadPoolExecutor(32) as ex:
        df = pd.concat(ex.map(fetch, keys))

    df = df[df.parameter == "pm25"]
    df["datetime"] = pd.to_datetime(df.datetime, utc=True).dt.tz_convert("Asia/Kolkata")
    df = df.drop_duplicates("datetime").set_index("datetime").sort_index()
    s = df["value"].astype(float)
    s = s.resample("h").mean()
    s = s[(s.index.year >= y0) & (s.index.year <= y1)]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    s.to_frame("pm25").to_csv(a.out)
    print(f"wrote {a.out}: {len(s)} hours, {s.isna().mean():.1%} missing before cleaning")


if __name__ == "__main__":
    main()
