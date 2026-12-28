"""
Paper C - script 2: clean the data and make the split
Needs script 1 to have run once (it uses data/cache/usgs_v3_needed_columns.csv).

Split rule: oilfields stay whole, fields are placed in 0.5 degree blocks,
blocks are divided into pilot (20%) and five folds inside each basin.

Run:  python 02_prepare_and_split.py
"""
import argparse, hashlib, sys
from pathlib import Path

try:
    import numpy as np, pandas as pd
    from scipy.spatial import cKDTree
except ImportError as e:
    sys.exit(f"Missing package: {e.name}. Run:  python -m pip install numpy pandas scipy")

PROJECT = Path(__file__).resolve().parent.parent
SEED = 20261220
IONS = ["Na", "Ca", "Mg", "Cl", "SO4", "HCO3"]
SEVEN = IONS + ["TDS"]
MEQ = {"Na": (22.990, 1), "Ca": (20.039, 1), "Mg": (12.153, 1), "Cl": (35.453, -1), "SO4": (48.03, -1),
       "HCO3": (61.017, -1), "K": (39.098, 1), "Sr": (43.81, 1), "Ba": (68.664, 1), "CO3": (30.004, -1)}
BLANK = {"", "nan", "none", "na", "n/a", "-9999", "-9999.0", "unknown"}
NOT_A_FIELD = BLANK | {"wildcat", "wc", "core", "unnamed", "undesignated", "not given", "other"}
CELL, MIN_REPORTS, MIN_BLOCKS, BIG_BLOCK, FOLDS, PILOT = 0.5, 500, 10, 0.30, 5, 0.20


def blank(s):
    return s.fillna("").astype(str).str.strip().str.lower().isin(BLANK)


def km(lat1, lon1, lat2, lon2):
    a, b, c, d = (np.radians(np.asarray(x, float)) for x in (lat1, lon1, lat2, lon2))
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def balance(d, ions):
    cat = sum(d[i].fillna(0) / MEQ[i][0] for i in ions if MEQ[i][1] > 0)
    an = sum(d[i].fillna(0) / MEQ[i][0] for i in ions if MEQ[i][1] < 0)
    return 100 * (cat - an) / (cat + an)


def grid(lat, lon, size):
    return (np.floor(lat / size).astype(int).astype(str) + "_" + np.floor(lon / size).astype(int).astype(str))


def spread(sizes, shares, rng):
    """Give blocks to parts, largest first, always to the part furthest below its share."""
    order = sizes.sample(frac=1, random_state=int(rng.integers(1 << 31))).sort_values(ascending=False, kind="stable")
    load, place = np.zeros(len(shares)), {}
    for b, n in order.items():
        k = int(np.argmin(load / shares))
        place[b], load[k] = k, load[k] + n
    return place


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=str(PROJECT))
    project = Path(ap.parse_args().project)
    source = project / "data" / "cache" / "usgs_v3_needed_columns.csv"
    if not source.exists():
        sys.exit("Run 01_check_data.py first.")
    clean, out = project / "data" / "clean", project / "results" / "02_split"
    clean.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    lines, rng = [], np.random.default_rng(SEED)

    def say(t=""):
        print(t)
        lines.append(str(t))

    d = pd.read_csv(source, dtype=str, keep_default_na=False, low_memory=False)
    for c in SEVEN + ["K", "Sr", "Ba", "CO3", "LATITUDE", "LONGITUDE"]:
        v = pd.to_numeric(d[c], errors="coerce")
        d[c] = v.mask(v <= -9000)
    steps = [("All rows in version 3.0", len(d), 0)]

    def keep(mask, label):
        nonlocal d
        n = len(d)
        d = d[mask].copy()
        steps.append((label, len(d), n - len(d)))

    kind = (d["PLAYTYPE"] + " " + d["WELLTYPE"]).str.lower()
    keep(~kind.str.contains("geothermal|injection|groundwater"), "Remove geothermal, injection, groundwater")
    keep(~(blank(d["PLAYTYPE"]) & blank(d["WELLTYPE"])), "Remove undefined well type")
    keep(blank(d["TIMESERIES"]), "Remove time-series samples")
    keep(d[SEVEN].notna().all(axis=1), "Keep only reports with all six ions and TDS")
    keep((d[SEVEN] > 0).all(axis=1) & (d["TDS"] >= d[IONS].max(axis=1)), "Remove zero or impossible values")
    keep(~blank(d["BASIN"]), "Remove reports with no basin")
    keep(d["LATITUDE"].between(15, 75) & d["LONGITUDE"].between(-180, -60), "Remove reports with no location")
    r3 = d[IONS].apply(lambda s: s.map(lambda x: f"{x:.3g}")).agg("|".join, axis=1)
    per = r3.map(d.groupby(r3)["BASIN"].nunique())
    keep(per.eq(1), "Remove same water listed in two basins")
    keep(~r3.loc[d.index].duplicated(), "Keep one of each near-duplicate group")

    # ------------------------------------------------------------- blocks
    field = d["FIELD"].str.strip().str.lower()
    has = ~field.isin(NOT_A_FIELD)
    key = d["BASIN"] + "|" + d["STATE"].str.strip() + "|" + field
    api = d["API"].str.replace(r"\D", "", regex=True).str[:10]
    well = pd.Series(np.where(api.str.len() >= 10, "A" + api,
                     np.where(blank(d["WELLNAME"]), "", "W" + d["WELLNAME"].str.strip().str.lower() + "|" + d["COUNTY"])), index=d.index)
    lat, lon = d["LATITUDE"].copy(), d["LONGITUDE"].copy()
    w = well[well != ""]
    wk = d.loc[w.index, "BASIN"] + "|" + w                       # every sample of a well shares one place
    lat.loc[w.index] = lat.loc[w.index].groupby(wk).transform("median")
    lon.loc[w.index] = lon.loc[w.index].groupby(wk).transform("median")
    owner = key.where(has).loc[w.index].groupby(wk).transform(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else np.nan)
    key2 = key.where(has)
    key2.loc[w.index] = owner
    f = key2.dropna()
    flat, flon = lat.loc[f.index].groupby(f).transform("median"), lon.loc[f.index].groupby(f).transform("median")
    near = km(lat.loc[f.index], lon.loc[f.index], flat, flon) <= 50     # ignore same-name fields far away
    idx = f.index[near]
    lat.loc[idx], lon.loc[idx] = flat.loc[idx], flon.loc[idx]
    d["block"] = d["BASIN"] + "|" + grid(lat, lon, CELL)
    for b, g in d.groupby("BASIN"):                              # one level of splitting for very large blocks
        share = g["block"].value_counts(normalize=True)
        for k in share.index[share > BIG_BLOCK]:
            i = g.index[g["block"] == k]
            d.loc[i, "block"] = b + "|q" + grid(lat.loc[i], lon.loc[i], CELL / 2)

    rows = []
    for b, g in d.groupby("BASIN"):
        n = g["block"].value_counts()
        rows.append(dict(basin=b, reports=len(g), blocks=len(n), blocks_with_10=int((n >= 10).sum()),
                         largest_block=round(n.iloc[0] / len(g), 3), fields=int(key2.loc[g.index].nunique())))
    B = pd.DataFrame(rows).sort_values("reports", ascending=False)
    B["kept"] = (B.reports >= MIN_REPORTS) & (B.blocks_with_10 >= MIN_BLOCKS)
    keep(d["BASIN"].isin(B.loc[B.kept, "basin"]), f"Keep basins with {MIN_REPORTS} reports and {MIN_BLOCKS} blocks")
    if d.empty:
        sys.exit("No basin passes the rule. Send sources and blocks tables to Claude.")

    # ------------------------------------------------------------- split
    place = {}
    for b, g in d.groupby("BASIN"):
        shares = np.r_[PILOT, np.full(FOLDS, (1 - PILOT) / FOLDS)]
        place.update(spread(g["block"].value_counts(), shares, rng))
    d["well_id"], d["field_id"] = well.reindex(d.index), key2.reindex(d.index)
    d["part"] = d["block"].map(place) - 1                        # -1 pilot, 0..4 folds
    d["cbe_six"], d["cbe_all"] = balance(d, IONS), balance(d, IONS + ["K", "Sr", "Ba", "CO3"])
    d["exactly_balanced"] = (d["cbe_six"].abs() <= 0.1) | (d["cbe_all"].abs() <= 0.1)
    s6 = d[IONS].sum(axis=1)
    s6b = s6 - d["HCO3"] * (1 - 0.4917)
    d["passes_standard_check"] = (d["cbe_six"].abs() <= 5) & (((d["TDS"] / s6 - 1).abs() <= .1) | ((d["TDS"] / s6b - 1).abs() <= .1))
    d["source"] = d["REFERENCE"].str.strip()
    d["year"] = d["DATESAMPLE"].str.extract(r"(1[89]\d\d|20[012]\d)")[0]
    cols = ["IDUSGS", "BASIN", "part", "block"] + SEVEN + ["K", "Sr", "Ba", "CO3", "cbe_six", "cbe_all", "exactly_balanced",
            "passes_standard_check", "source", "year", "LATITUDE", "LONGITUDE"]
    d = d.sort_values("IDUSGS", key=lambda s: pd.to_numeric(s, errors="coerce"), kind="stable").reset_index(drop=True)
    target = clean / "paper_c_reports.csv"
    d[cols].to_csv(target, index=False, lineterminator="\n")
    code = hashlib.sha256(target.read_bytes()).hexdigest()

    # ------------------------------------------------------------- checks
    table = d.pivot_table(index="BASIN", columns="part", values="IDUSGS", aggfunc="count", fill_value=0)
    table.columns = ["pilot" if c == -1 else f"fold{c + 1}" for c in table.columns]
    table.to_csv(out / "reports_by_part.csv")
    xyz = lambda g: np.c_[np.cos(np.radians(g.LATITUDE)) * np.cos(np.radians(g.LONGITUDE)),
                          np.cos(np.radians(g.LATITUDE)) * np.sin(np.radians(g.LONGITUDE)), np.sin(np.radians(g.LATITUDE))]
    close = []
    for k in range(FOLDS):
        te, tr = d[d.part == k], d[(d.part >= 0) & (d.part != k)]
        dist = 6371 * cKDTree(xyz(tr)).query(xyz(te))[0]
        close.append((k + 1, len(te), (dist <= 1).mean(), (dist <= 10).mean(), np.median(dist)))
    B.to_csv(out / "blocks_by_basin.csv", index=False)
    pd.DataFrame(steps, columns=["step", "rows_left", "rows_removed"]).to_csv(out / "filter_counts.csv", index=False)

    say("PAPER C - CLEAN DATA AND SPLIT")
    say("=" * 60)
    say("\n1. FILTERS (rows left / removed)")
    for lab, left, gone in steps:
        say(f"  {left:>8,}  {gone:>8,}  {lab}")
    say(f"\n2. BLOCKS BY BASIN (rule: {MIN_REPORTS} reports, {MIN_BLOCKS} blocks with 10 or more reports)")
    say("  " + B[B.reports >= 100].to_string(index=False).replace("\n", "\n  "))
    say(f"\n3. KEPT: {len(d):,} reports, {d.BASIN.nunique()} basins, {d.block.nunique():,} blocks")
    say("  " + table.to_string().replace("\n", "\n  "))
    say("\n4. CHECKS")
    ok1 = d.groupby("block")["part"].nunique().max() == 1
    ok2 = not d.duplicated(SEVEN).any()
    ok3 = d[SEVEN].notna().all().all() and (d[SEVEN] > 0).all().all()
    ok4 = (table > 0).all().all()
    say(f"  Every block is in one part only: {'PASS' if ok1 else 'FAIL'}")
    wells = d[d["well_id"] != ""].groupby(["BASIN", "well_id"])["part"].nunique()
    fields = d[d["field_id"].notna()].groupby("field_id")["part"].nunique()
    say(f"  Wells in more than one part: {int((wells > 1).sum())} of {len(wells):,}")
    say(f"  Fields in more than one part: {int((fields > 1).sum())} of {len(fields):,} (very wide fields, or same name far apart)")
    say(f"  No duplicate reports: {'PASS' if ok2 else 'FAIL'}")
    say(f"  No missing or zero values: {'PASS' if ok3 else 'FAIL'}")
    say(f"  Every basin is in every part: {'PASS' if ok4 else 'FAIL'}   smallest cell: {int(table.min().min())}")
    say("  Distance from test reports to the nearest training report:")
    for k, n, a, b, m in close:
        say(f"    fold {k}: {n:,} reports, within 1 km {a:.1%}, within 10 km {b:.1%}, middle value {m:.0f} km")
    say(f"  Exactly balanced (within 0.1%): {d.exactly_balanced.mean():.1%}   pass the standard check: {d.passes_standard_check.mean():.1%}")
    top = d["source"].value_counts(normalize=True)
    say(f"  Largest source: {top.index[0]} {top.iloc[0]:.1%}")
    say(f"\nData fingerprint (SHA-256): {code}")
    say(f"Files written to: {target}\n                  {out}")
    (out / "split_report.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
