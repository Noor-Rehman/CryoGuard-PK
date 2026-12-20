"""13_fetch_timeline.py - real 2020 -> current-month timeline for CryoGuard-PK.

Fetches (one-off, network required; dashboard stays offline after this):
  1. ERA5 daily temperature + precipitation over the AOI centroid from the
     Open-Meteo archive API (real ERA5 reanalysis, no API key).
     -> aggregated to calendar-month means / sums and to yearly means.
  2. Sentinel-2 L2A and Sentinel-1 GRD acquisition calendars over the AOI
     bbox from Microsoft Planetary Computer STAC.
     -> per-month scene counts (+ median cloud for S2).

Writes outputs/timeline_2020_2026.json, consumed by 11_prep_v3_data.py
which inlines it into data_v3.json (single-file offline dashboard).

Frequency produced:
  - climate: native daily -> monthly (and yearly) aggregates
  - optical/radar: actual acquisition timestamps (revisit is empirical)
"""
from __future__ import annotations

import calendar
import json
import statistics
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "timeline_2020_2026.json"

LAT, LON = 36.43, 74.61          # AOI centroid
BBOX = [74.4423, 36.3904, 74.7908, 36.4722]   # AOI (W, S, E, N)
START = date(2020, 1, 1)
# ERA5 archive is available up to the current day -> cover through THIS month
END = date.today()                                    # 2026-11-23 -> Nov 2026 (partial)
UA = {"User-Agent": "CryoGuard-PK/1.0 (research prototype)"}


def http(url: str, body: dict | None = None, timeout: int = 60):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json", **UA} if data else dict(UA),
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


# ---------------------------------------------------------------- ERA5 daily
def fetch_era5() -> tuple[list[dict], str]:
    """Return ([{time,tmax,tmin,precip}], coverage note)."""
    u = (f"https://archive-api.open-meteo.com/v1/archive?latitude={LAT}&longitude={LON}"
         f"&start_date={START.isoformat()}&end_date={END.isoformat()}"
         "&daily=temperature_2m_max,temperature_2m_min,precipitation_sum&timezone=auto")
    j = http(u, timeout=120)
    d = j["daily"]
    rows = []
    for t, tmax, tmin, p in zip(d["time"], d["temperature_2m_max"],
                                d["temperature_2m_min"], d["precipitation_sum"]):
        if tmax is None or tmin is None:
            continue
        rows.append({"time": t, "tmax": tmax, "tmin": tmin,
                     "t": round((tmax + tmin) / 2, 3),
                     "p": 0.0 if p is None else p})
    print(f"[ERA5] {len(rows)} days {rows[0]['time']} -> {rows[-1]['time']}")
    return rows, f"{rows[0]['time']} -> {rows[-1]['time']}"


def monthly_yearly(daily: list[dict]):
    m_t: dict[str, list[float]] = defaultdict(list)
    m_p: dict[str, float] = defaultdict(float)
    m_days: dict[str, int] = defaultdict(int)
    y_t: dict[int, list[float]] = defaultdict(list)
    y_p: dict[int, float] = defaultdict(float)
    y_days: dict[int, int] = defaultdict(int)
    for r in daily:
        ym = r["time"][:7]
        y = int(r["time"][:4])
        m_t[ym].append(r["t"])
        m_p[ym] += r["p"]
        m_days[ym] += 1
        y_t[y].append(r["t"])
        y_p[y] += r["p"]
        y_days[y] += 1

    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
             "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    months = []
    for ym in sorted(m_t):
        y_, m_ = int(ym[:4]), int(ym[5:7])
        full = calendar.monthrange(y_, m_)[1]
        months.append({
            "key": ym, "y": y_, "m": m_,
            "month": m_, "month_name": names[m_ - 1],
            "temp_c": round(statistics.fmean(m_t[ym]), 2),
            "precip_mm": round(m_p[ym], 1),
            "days": m_days[ym],
            "partial": m_days[ym] < full,      # current (or first) month is incomplete
        })
    years = []
    for y in sorted(y_t):
        years.append({
            "y": y, "days": y_days[y], "partial": y_days[y] < 365,
            "temp_c": round(statistics.fmean(y_t[y]), 2),
            "precip_mm": round(y_p[y], 1),
        })
    return months, years


# ------------------------------------------------------------ STAC calendar
def stac_items(collection: str, start: str, end: str) -> list[dict]:
    items, href = [], None
    while True:
        if href:
            j = http(href, timeout=90)
        else:
            body = {"collections": [collection], "bbox": BBOX,
                    "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z", "limit": 1000}
            j = http("https://planetarycomputer.microsoft.com/api/stac/v1/search",
                     body, timeout=120)
        items.extend(j.get("features", []))
        nxt = next((l.get("href") for l in j.get("links", []) if l.get("rel") == "next"),
                   None)
        if not nxt or len(j.get("features", [])) == 0:
            break
        href = nxt
        print(f"  [{collection}] paging -> {len(items)} so far")
    return items


def scene_calendar():
    out = {}
    for coll, label in (("sentinel-2-l2a", "s2"), ("sentinel-1-grd", "s1")):
        items = stac_items(coll, START.isoformat(), date.today().isoformat())
        counts: dict[str, int] = defaultdict(int)
        clouds: dict[str, list[float]] = defaultdict(list)
        seen: dict[str, float] = {}
        for f in items:
            raw = (f.get("properties", {}).get("datetime") or "")[:19]
            if not raw:
                continue
            # one AOI can be covered by two adjacent tiles of the SAME acquisition
            # -> count unique acquisitions, not STAC items
            c = f.get("properties", {}).get("eo:cloud_cover")
            if raw not in seen or (c is not None and c < seen[raw]):
                seen[raw] = c if c is not None else 999.0
        dates = sorted(d[:10] for d in seen)
        for raw, c in sorted(seen.items()):          # -> unique acquisitions only
            dt = raw[:10]
            counts[dt[:7]] += 1
            if label == "s2" and c is not None and c < 900:
                clouds[dt[:7]].append(c)
        dates.sort()
        gaps = []
        for a, b in zip(dates, dates[1:]):
            d0 = datetime.strptime(a, "%Y-%m-%d").date()
            d1 = datetime.strptime(b, "%Y-%m-%d").date()
            gaps.append((d1 - d0).days)
        out[label] = {
            "n": len(dates), "first": dates[0] if dates else None,
            "last": dates[-1] if dates else None,
            "counts": dict(counts),
            "clouds": {k: round(statistics.median(v), 1)
                       for k, v in clouds.items() if v},
            "median_gap_days": statistics.median(gaps) if gaps else None,
        }
        print(f"[{label.upper()}] {len(dates)} acquisitions "
              f"{out[label]['first']} -> {out[label]['last']} "
              f"median gap {out[label]['median_gap_days']} d")
    return out


def main() -> None:
    daily, cov = fetch_era5()
    months, years = monthly_yearly(daily)
    cal = scene_calendar()

    # attach scene counts to every month row
    for m in months:
        m["s2"] = cal["s2"]["counts"].get(m["key"], 0)
        m["s1"] = cal["s1"]["counts"].get(m["key"], 0)
        m["cloud_pct"] = cal["s2"]["clouds"].get(m["key"])
    for y in years:
        yk = str(y["y"])
        y["s2"] = sum(v for k, v in cal["s2"]["counts"].items() if k.startswith(yk))
        y["s1"] = sum(v for k, v in cal["s1"]["counts"].items() if k.startswith(yk))

    payload = {
        "meta": {
            "generated": datetime.now().isoformat(timespec="seconds"),
            "range": f"{months[0]['key']} -> {months[-1]['key']}",
            "n_months": len(months),
            "n_days": len(daily),
            "climate_source": "ERA5 daily 2 m temperature + precipitation "
                              "(Open-Meteo archive API, 0.25 deg)",
            "climate_native_freq": "daily",
            "climate_presented_freq": "monthly (yearly aggregates)",
            "scene_source": "Microsoft Planetary Computer STAC "
                            "(sentinel-2-l2a, sentinel-1-grd)",
            "coverage_note": cov,
            "s2_median_gap_days": cal["s2"]["median_gap_days"],
            "s1_median_gap_days": cal["s1"]["median_gap_days"],
            "s2_n": cal["s2"]["n"], "s1_n": cal["s1"]["n"],
            "s2_range": f"{cal['s2']['first']} -> {cal['s2']['last']}",
            "s1_range": f"{cal['s1']['first']} -> {cal['s1']['last']}",
        },
        "months": months,
        "years": years,
        "daily_n": len(daily),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"[OUT] {OUT} ({OUT.stat().st_size} bytes) "
          f"{payload['meta']['range']} ({len(months)} months)")


if __name__ == "__main__":
    main()
