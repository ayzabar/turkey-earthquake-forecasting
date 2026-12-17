"""Gardner-Knopoff (1974) window declustering.

Sources:
  Gardner, J. K. & Knopoff, L. (1974). Is the sequence of earthquakes in Southern
    California, with aftershocks removed, Poissonian? BSSA 64(5), 1363-1367.
  van Stiphout, T., Zhuang, J. & Marsan, D. (2012). Seismicity declustering.
    Community Online Resource for Statistical Seismicity Analysis (CORSSA).

Windows (the standard fit of the original table, as given in van Stiphout et al. 2012):
  distance  L(M) = 10^(0.1238*M + 0.983) km
  duration  T(M) = 10^(0.032*M + 2.7389) days     if M >= 6.5
            T(M) = 10^(0.5409*M - 0.547) days     otherwise
  e.g. L(4) ~ 30 km, L(7) ~ 70 km; T(4) ~ 41 d, T(5) ~ 145 d, T(7) ~ 918 d.

Variant implemented ("mainshock window", no linking):
  1. Events are visited in order of decreasing magnitude (ties: earlier event first).
  2. An event that is not yet assigned to any cluster becomes a mainshock. Every other
     still-unassigned event within its space-time window, i.e. epicentral (haversine)
     distance <= L(M) and |dt| <= T(M) BEFORE OR AFTER it, is assigned to its cluster
     and removed (aftershocks and foreshocks). Because of the visiting order these
     events have magnitude <= the mainshock's.
  3. Events already assigned to a cluster never open a cluster of their own, and an
     event is never re-assigned (the windows of secondary events are not used, so
     clusters are not chained/linked).
"""
import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0


def gk_distance_km(mag):
    return 10 ** (0.1238 * np.asarray(mag, float) + 0.983)


def gk_duration_days(mag):
    mag = np.asarray(mag, float)
    return np.where(mag >= 6.5, 10 ** (0.032 * mag + 2.7389), 10 ** (0.5409 * mag - 0.547))


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def gardner_knopoff(catalog: pd.DataFrame) -> pd.DataFrame:
    """catalog: columns time (datetime), lat, lon, mag.
    Returns a DataFrame with the same index and columns
      is_mainshock (bool)  True if the event is kept (independent / mainshock)
      cluster_mainshock    index label of the mainshock whose window removed it
                           (the event's own label for mainshocks)
    """
    n = len(catalog)
    order_t = np.argsort(catalog.time.to_numpy(), kind="stable")   # time-sorted positions
    t = (catalog.time.to_numpy()[order_t] - np.datetime64("1970-01-01")) / np.timedelta64(1, "D")
    lat = catalog.lat.to_numpy(float)[order_t]
    lon = catalog.lon.to_numpy(float)[order_t]
    mag = catalog.mag.to_numpy(float)[order_t]
    L, T = gk_distance_km(mag), gk_duration_days(mag)

    cluster = np.full(n, -1, np.int64)   # time-sorted position of the cluster's mainshock
    # Decreasing magnitude; ties broken by time (positions are already time-sorted).
    for i in np.lexsort((np.arange(n), -mag)):
        if cluster[i] >= 0:
            continue
        cluster[i] = i
        lo = np.searchsorted(t, t[i] - T[i], side="left")
        hi =np.searchsorted(t, t[i] + T[i], side="right")
        cand = np.arange(lo, hi)
        cand = cand[cluster[cand] < 0]
        if cand.size:
            near = haversine_km(lat[i], lon[i], lat[cand], lon[cand]) <= L[i]
            cluster[cand[near]] = i

    labels = catalog.index.to_numpy()[order_t]
    out = pd.DataFrame({"is_mainshock": cluster == np.arange(n),
                        "cluster_mainshock": labels[cluster]}, index=labels)
    return out.loc[catalog.index]
