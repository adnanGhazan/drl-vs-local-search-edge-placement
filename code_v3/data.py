"""
data.py - Load city datasets and turn them into a common "City" object.

City fields
-----------
coords   : (N, 2) array of candidate-site lat/lon (base stations)
dist_km  : (N, N) haversine distance matrix in km
base_demand : (T, N) request intensity per time slot and site (from real data)
name     : dataset name

Supported sources
-----------------
1. Shanghai Telecom base-station dataset (Wang et al., JPDC 2019).
   Put the raw .xlsx/.csv files in data/shanghai/.  Column names differ between
   copies of the dataset, so columns are auto-detected by keyword
   (latitude / longitude / start time).  Override with SHANGHAI_COLS if needed.
2. EUA dataset (Lai et al., ICSOC 2018).  Put the site CSV and the user CSV in
   data/eua/.  EUA is static (no timestamps), so a diurnal profile is applied
   and this is stated in the paper.
3. synthetic  - ONLY for smoke tests of the code. Never report these numbers.
"""
import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")

# Optional manual override, e.g. {"lat": "latitude", "lon": "longitude", "time": "start time"}
SHANGHAI_COLS = None


class City:
    def __init__(self, name, coords, base_demand, start_hour=0.0):
        self.name = name
        self.start_hour = float(start_hour)      # local hour of day of slot 0
        self.coords = np.asarray(coords, dtype=float)
        self.base_demand = np.asarray(base_demand, dtype=float)
        self.N = self.coords.shape[0]
        self.T = self.base_demand.shape[0]
        self.dist_km = haversine_matrix(self.coords)

    def subset(self, idx):
        return City(self.name, self.coords[idx], self.base_demand[:, idx], self.start_hour)

    def __repr__(self):
        return f"City({self.name}, N={self.N}, T={self.T})"


def haversine_matrix(coords):
    lat = np.radians(coords[:, 0])[:, None]
    lon = np.radians(coords[:, 1])[:, None]
    dlat = lat - lat.T
    dlon = lon - lon.T
    a = np.sin(dlat / 2) ** 2 + np.cos(lat) * np.cos(lat.T) * np.sin(dlon / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _find_col(cols, keys):
    """Return the first column matching the highest-priority key.
    Exact (normalised) matches win over substring matches, and earlier keys win over
    later ones, so e.g. 'start time' is preferred over 'end time' for keys
    ['start time', 'start', 'time']."""
    norm = [(c, str(c).strip().lower().replace("_", " ")) for c in cols]
    for k in keys:
        for c, lc in norm:
            if lc == k:
                return c
    for k in keys:
        for c, lc in norm:
            if k in lc:
                return c
    return None


def _read_any(path):
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    return pd.read_csv(path)


# --------------------------------------------------------------------------
# Shanghai Telecom
# --------------------------------------------------------------------------
def load_shanghai(n_sites=200, slot_minutes=60, max_days=None, seed=0, rank_offset=0):
    """rank_offset=0: the n_sites busiest stations (development instance 'Shanghai-A').
    rank_offset=200, n_sites=200: stations ranked 201-400 (fresh test instance 'Shanghai-B')."""
    files = sorted(glob.glob(os.path.join(DATA_DIR, "shanghai", "*.xlsx")) +
                   glob.glob(os.path.join(DATA_DIR, "shanghai", "*.xls")) +
                   glob.glob(os.path.join(DATA_DIR, "shanghai", "*.csv")))
    if not files:
        raise FileNotFoundError("No Shanghai Telecom files in data/shanghai/")
    # Cache of the final (coords, demand) arrays: aggregating ~7M records needs >1 GB
    # of RAM, which matters when several experiment processes run in parallel.
    city_cache = os.path.join(DATA_DIR, "shanghai", "_cache",
                              f"v3_city_n{n_sites}_o{rank_offset}_s{slot_minutes}_d{max_days}.npz")
    newest = max(os.path.getmtime(f) for f in files)
    name = "shanghai" if rank_offset == 0 else f"shanghai_r{rank_offset + 1}"
    if os.path.exists(city_cache) and os.path.getmtime(city_cache) >= newest and not SHANGHAI_COLS:
        z = np.load(city_cache)
        return City(name, z["coords"], z["demand"], float(z["start_hour"]))
    city = _load_shanghai_raw(files, n_sites, slot_minutes, max_days, rank_offset)
    city.name = name
    os.makedirs(os.path.dirname(city_cache), exist_ok=True)
    np.savez(city_cache, coords=city.coords, demand=city.base_demand, start_hour=city.start_hour)
    return city


def _load_shanghai_raw(files, n_sites, slot_minutes, max_days, rank_offset=0):
    frames = []
    cache_dir = os.path.join(DATA_DIR, "shanghai", "_cache")
    os.makedirs(cache_dir, exist_ok=True)
    for f in files:
        # Parsing a 600k-row .xlsx takes minutes; cache the three needed columns.
        cpath = os.path.join(cache_dir, os.path.basename(f) + ".pkl")
        if os.path.exists(cpath) and os.path.getmtime(cpath) >= os.path.getmtime(f) and not SHANGHAI_COLS:
            frames.append(pd.read_pickle(cpath))
            continue
        df = _read_any(f)
        cols = list(df.columns)
        if SHANGHAI_COLS:
            lat_c, lon_c, t_c = SHANGHAI_COLS["lat"], SHANGHAI_COLS["lon"], SHANGHAI_COLS["time"]
        else:
            lat_c = _find_col(cols, ["latitude", "lat"])
            lon_c = _find_col(cols, ["longitude", "lon", "lng"])
            t_c = _find_col(cols, ["start time", "start", "time"])
        if lat_c is None or lon_c is None or t_c is None:
            raise ValueError(f"Could not detect lat/lon/time columns in {f}: {cols}. "
                             "Set SHANGHAI_COLS in data.py.")
        sub = df[[lat_c, lon_c, t_c]].copy()
        sub.columns = ["lat", "lon", "t"]
        sub.to_pickle(cpath)
        frames.append(sub)
    # Memory-lean aggregation on NumPy arrays (the earlier string-key version needed
    # several GB for the ~7M records).  Sites = coordinates rounded to 5 decimals.
    keys, times = [], []
    for sub in frames:
        lat = pd.to_numeric(sub["lat"], errors="coerce").to_numpy(float)
        lon = pd.to_numeric(sub["lon"], errors="coerce").to_numpy(float)
        t = pd.to_datetime(sub["t"], errors="coerce").to_numpy("datetime64[ns]").astype(np.int64)
        ok = ~np.isnan(lat) & ~np.isnan(lon) & (t != np.iinfo(np.int64).min)
        # Keep coordinates inside the Shanghai bounding box (removes corrupt rows)
        ok &= (lat >= 30.6) & (lat <= 31.9) & (lon >= 120.8) & (lon <= 122.1)
        lat_i = np.round(lat[ok] * 1e5).astype(np.int64)
        lon_i = np.round(lon[ok] * 1e5).astype(np.int64)
        keys.append(lat_i * 100_000_000 + lon_i)
        times.append(t[ok])
    del frames
    key = np.concatenate(keys); t = np.concatenate(times); del keys, times
    day_ns = 86_400 * 10**9
    if max_days is not None:
        t0 = (t.min() // day_ns) * day_ns
        sel = t < t0 + max_days * day_ns
        key, t = key[sel], t[sel]

    # Choose the n_sites busiest base stations as candidate sites / demand zones
    # (ties broken deterministically by coordinate key)
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    order = np.lexsort((uk, -cnt))[rank_offset:rank_offset + n_sites]
    site_of_u = np.full(len(uk), -1, dtype=np.int64)
    site_of_u[order] = np.arange(len(order))
    site = site_of_u[inv]
    sel = site >= 0
    site, t = site[sel], t[sel]
    kept = uk[order]
    coords = np.stack([(kept // 100_000_000) / 1e5, (kept % 100_000_000) / 1e5], axis=1)

    slot_ns = slot_minutes * 60 * 10**9
    t0 = (t.min() // slot_ns) * slot_ns
    slot = (t - t0) // slot_ns
    T = int(slot.max()) + 1
    demand = np.zeros((T, len(kept)))
    np.add.at(demand, (slot, site), 1.0)
    start_hour = float((t0 % (86400 * 10**9)) / (3600 * 10**9))   # local (naive) times
    return City("shanghai", coords, demand, start_hour)


# --------------------------------------------------------------------------
# EUA (Melbourne CBD)
# --------------------------------------------------------------------------
def load_eua(n_days=7, seed=0):
    files = sorted(glob.glob(os.path.join(DATA_DIR, "eua", "*.csv")))
    site_f = [f for f in files if "site" in os.path.basename(f).lower() or "server" in os.path.basename(f).lower()]
    user_f = [f for f in files if "user" in os.path.basename(f).lower()]
    # The EUA release ships several files: site.csv (all of Australia, ~95k sites),
    # users-aus.csv (IP geolocations, all of Australia) and the Melbourne-CBD subset
    # used in the EUA papers (site-optus-melbCBD.csv, users-melbcbd-generated.csv).
    # Prefer the Melbourne-CBD pair; fall back to whatever is present.
    cbd = lambda fs: [f for f in fs if "melbcbd" in os.path.basename(f).lower()] or fs
    site_f, user_f = cbd(site_f), cbd(user_f)
    if not site_f or not user_f:
        raise FileNotFoundError("Need EUA site CSV (name contains 'site') and user CSV "
                                "(name contains 'user') in data/eua/")
    s = pd.read_csv(site_f[0])
    u = pd.read_csv(user_f[0])
    s_lat, s_lon = _find_col(s.columns, ["latitude", "lat"]), _find_col(s.columns, ["longitude", "lon"])
    u_lat, u_lon = _find_col(u.columns, ["latitude", "lat"]), _find_col(u.columns, ["longitude", "lon"])
    coords = s[[s_lat, s_lon]].values.astype(float)
    users = u[[u_lat, u_lon]].values.astype(float)
    # Assign each user to its nearest site -> static spatial weight per site
    d = haversine_cross(users, coords)
    nearest = d.argmin(1)
    w = np.bincount(nearest, minlength=len(coords)).astype(float) + 1e-3
    # EUA has no timestamps: apply a standard diurnal profile (documented in paper)
    hours = np.arange(24 * n_days) % 24
    diurnal = 0.35 + 0.65 * np.exp(-0.5 * ((hours - 13) / 4.5) ** 2)
    demand = diurnal[:, None] * w[None, :] * 40.0
    return City("eua", coords, demand)


# --------------------------------------------------------------------------
# Milan (Telecom Italia Big Data Challenge, Barlacchi et al., Sci. Data 2015)
# --------------------------------------------------------------------------
MILAN_DAYS = [f"2013-11-{d:02d}" for d in range(4, 25)]      # Mon 4 - Sun 24 Nov 2013 (21 days)


def load_milan(n_zone_side=14, utc_offset_h=1):
    """Internet activity of the 100x100 Milano grid (~235 m cells, 10-min records), summed per
    local hour and aggregated to n_zone_side x n_zone_side zones (14 x 14 = 196 zones of ~1.6 km).
    Every zone is a candidate site and a demand zone.  Slot 0 = local midnight of 4 Nov 2013."""
    d = os.path.join(DATA_DIR, "milan")
    cache = os.path.join(d, "_cache", f"milan_z{n_zone_side}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return City("milan", z["coords"], z["demand"], 0.0)
    import json
    g = json.load(open(os.path.join(d, "milano-grid.geojson")))
    cen = np.zeros((10000, 2))
    for f in g["features"]:
        cid = int(f["properties"]["cellId"])
        ring = np.array(f["geometry"]["coordinates"][0], float)     # (lon, lat)
        cen[cid - 1] = [ring[:-1, 1].mean(), ring[:-1, 0].mean()]
    cid = np.arange(10000)
    row, col = cid // 100, cid % 100
    edges = [a[0] for a in np.array_split(np.arange(100), n_zone_side)] + [100]
    zr = np.searchsorted(edges, row, side="right") - 1
    zc = np.searchsorted(edges, col, side="right") - 1
    zone = zr * n_zone_side + zc                                      # (10000,)
    Z = n_zone_side ** 2
    coords = np.zeros((Z, 2))
    for z_ in range(Z):
        coords[z_] = cen[zone == z_].mean(0)
    start_ms = np.datetime64("2013-11-04T00:00") - np.timedelta64(utc_offset_h, "h")
    start_ms = start_ms.astype("datetime64[ms]").astype(np.int64)
    T = 24 * len(MILAN_DAYS)
    demand = np.zeros((T, Z))
    info = []
    for day in MILAN_DAYS:
        fn = os.path.join(d, f"sms-call-internet-mi-{day}.txt")
        df = pd.read_csv(fn, sep="\t", header=None, usecols=[0, 1, 7], names=["cell", "t", "internet"])
        df = df.dropna(subset=["internet"])
        slot = (df["t"].to_numpy(np.int64) - start_ms) // 3_600_000
        ok = (slot >= 0) & (slot < T)
        np.add.at(demand, (slot[ok], zone[df["cell"].to_numpy(int)[ok] - 1]), df["internet"].to_numpy(float)[ok])
        info.append((day, int(df["t"].min()), int(df["t"].max()), int((~ok).sum())))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, coords=coords, demand=demand)
    with open(os.path.join(d, "_cache", "load_info.txt"), "w") as fh:
        for day, a, b, n in info:
            fh.write(f"{day} min_t={np.datetime64(a, 'ms')} max_t={np.datetime64(b, 'ms')} "
                     f"outside_window={n}\n")
    return City("milan", coords, demand, 0.0)


def haversine_cross(a, b):
    lat1 = np.radians(a[:, 0])[:, None]; lon1 = np.radians(a[:, 1])[:, None]
    lat2 = np.radians(b[:, 0])[None, :]; lon2 = np.radians(b[:, 1])[None, :]
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


# --------------------------------------------------------------------------
# Synthetic city (smoke tests only)
# --------------------------------------------------------------------------
def load_synthetic(n_sites=120, n_days=4, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.uniform([31.1, 121.3], [31.35, 121.6], size=(5, 2))
    coords = np.vstack([c + rng.normal(0, 0.03, size=(n_sites // 5, 2)) for c in centers])
    w = rng.lognormal(0, 1.0, size=len(coords))
    hours = np.arange(24 * n_days) % 24
    diurnal = 0.3 + 0.7 * np.exp(-0.5 * ((hours - 14) / 4) ** 2)
    demand = diurnal[:, None] * w[None, :] * 30 * rng.uniform(0.8, 1.2, size=(len(hours), len(coords)))
    return City("synthetic", coords, demand)


def load_city(name, **kw):
    if name == "shanghai":
        return load_shanghai(**kw)
    if name == "shanghai_b":
        return load_shanghai(rank_offset=200, **{k: v for k, v in kw.items() if k != "rank_offset"})
    if name == "milan":
        return load_milan()
    if name == "eua":
        return load_eua(**{k: v for k, v in kw.items() if k in ("n_days", "seed")})
    if name == "synthetic":
        return load_synthetic(**{k: v for k, v in kw.items() if k in ("n_sites", "n_days", "seed")})
    raise ValueError(name)
