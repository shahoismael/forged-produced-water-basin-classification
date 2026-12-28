"""
Paper C - script 1: data check
Reads USGS Produced Waters 3.0 and 2.3. Changes nothing in the original files.
Answers: how many usable reports, how many sources per basin, and how much
sodium was calculated by difference (OPEN 1 and OPEN 2 in the method).

Run:  python 01_check_data.py
Safe to stop and run again: the slow Excel step is saved and reused.
"""
import argparse, csv, sys, time
from pathlib import Path

try:
    import numpy as np, pandas as pd, openpyxl
except ImportError as e:
    sys.exit(f"Missing package: {e.name}. Run:  python -m pip install numpy pandas openpyxl")

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
USGS = PROJECT / "data" / "usgs"

IONS = ["Na", "Ca", "Mg", "Cl", "SO4", "HCO3"]
SEVEN = IONS + ["TDS"]
# mg/L per meq/L, and sign of the charge
MEQ = {"Na": (22.990, 1), "Ca": (20.039, 1), "Mg": (12.153, 1), "Cl": (35.453, -1),
       "SO4": (48.03, -1), "HCO3": (61.017, -1),
       "K": (39.098, 1), "Sr": (43.81, 1), "Ba": (68.664, 1), "CO3": (30.004, -1)}
EXTRA = ["K", "Sr", "Ba", "CO3"]
KEEP = ["IDUSGS", "IDDB", "SOURCE", "REFERENCE", "BASIN", "PLAYTYPE", "WELLTYPE", "TIMESERIES", "API",
        "WELLNAME", "STATE", "COUNTY", "FIELD", "LAB", "DATESAMPLE", "LATITUDE", "LONGITUDE", "UNITSORIG",
        "TDSDESC", "CHARGEBAL", "KNa", "REMARKS"] + SEVEN + EXTRA
NEED = ["IDUSGS", "BASIN"] + SEVEN
BLANK = {"", "nan", "none", "na", "n/a", "-9999", "-9999.0", "unknown"}
MIN_SAMPLES, MIN_SOURCES = 500, 10


def excel_to_csv(xlsx, out):
    """Copy the needed columns of the big Excel file to a small CSV, once."""
    if out.exists():
        print(f"  using saved copy: {out.name}")
        return
    print("  reading the Excel file once (several minutes) ...")
    t0, tmp = time.time(), out.with_suffix(".part")
    wb = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
    ws = max(wb.worksheets, key=lambda s: (s.max_row or 0))
    rows = ws.iter_rows(values_only=True)
    head = []
    for _ in range(20):                      # the header may not be on the first row
        head = [str(c).strip() if c is not None else "" for c in next(rows)]
        if "IDUSGS" in head:
            break
    missing = [c for c in NEED if c not in head]
    if missing:
        sys.exit(f"Columns not found in the Excel file: {missing}\nFirst columns seen: {head[:30]}")
    cols = [c for c in KEEP if c in head]
    pos = [head.index(c) for c in cols]
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for n, r in enumerate(rows, 1):
            w.writerow(["" if p >= len(r) or r[p] is None else r[p] for p in pos])
            if n % 20000 == 0:
                print(f"    {n:,} rows, {time.time() - t0:.0f} s", flush=True)
    wb.close()
    tmp.replace(out)


def blank(s):
    return s.fillna("").astype(str).str.strip().str.lower().isin(BLANK)


def number(s):
    v = pd.to_numeric(s, errors="coerce")
    return v.mask(v <= -9000)


def half_digit(text):
    """Half of the last reported digit. Trailing zeros of whole numbers do not count."""
    t = text.strip().lower()
    if "e" in t:
        try:
            t = f"{float(t):f}".rstrip("0").rstrip(".")
        except ValueError:
            return np.nan
    if "." in t and t.split(".")[1].strip("0"):
        return 0.5 * 10.0 ** -len(t.split(".")[1].rstrip("0"))
    whole = t.split(".")[0].lstrip("+-")
    if not whole.isdigit() or not whole.strip("0"):
        return np.nan
    return 0.5 * 10.0 ** (len(whole) - len(whole.rstrip("0")))


def balance(df, ions):
    cat = sum(df[i].fillna(0) / MEQ[i][0] for i in ions if MEQ[i][1] > 0)
    an = sum(df[i].fillna(0) / MEQ[i][0] for i in ions if MEQ[i][1] < 0)
    return 100 * (cat - an) / (cat + an), cat + an


def peak_excess(cbe, width):
    """Share of samples within +-width of zero beyond what the two neighbouring windows predict."""
    x = cbe.dropna().to_numpy()
    if not len(x):
        return np.nan, np.nan
    here = (np.abs(x) <= width).mean()
    side = 0.5 * ((np.abs(x - 3 * width) <= width).mean() + (np.abs(x + 3 * width) <= width).mean())
    return here, here - side


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", default=str(USGS / "USGS_NPWGDv3_excel.xlsx"))
    ap.add_argument("--v23", default=str(USGS / "USGSPWDBv2.3c.csv"))
    ap.add_argument("--project", default=str(PROJECT))
    a = ap.parse_args()
    project, v3, v23 = Path(a.project), Path(a.v3), Path(a.v23)
    for p in (v3, v23):
        if not p.exists():
            sys.exit(f"File not found: {p}")
    cache, out = project / "data" / "cache", project / "results" / "01_data_check"
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(text=""):
        print(text)
        lines.append(str(text))

    print("Step 1 of 4: load version 3.0")
    small = cache / "usgs_v3_needed_columns.csv"
    excel_to_csv(v3, small)
    d = pd.read_csv(small, dtype=str, keep_default_na=False, low_memory=False)
    for c in KEEP:
        if c not in d:
            d[c] = ""
    for c in SEVEN + EXTRA + ["KNa"]:
        d[c] = number(d[c])
    d["IDUSGS"] = d["IDUSGS"].str.strip().str.replace(r"\.0$", "", regex=True)

    # ---------------------------------------------------------------- filters
    print("Step 2 of 4: filters")
    counts = [("All rows in version 3.0", len(d), 0)]

    def keep(mask, label):
        nonlocal d
        before = len(d)
        d = d[mask].copy()
        counts.append((label, len(d), before - len(d)))

    kind = (d["PLAYTYPE"] + " " + d["WELLTYPE"]).str.lower()
    keep(~kind.str.contains("geothermal|injection|groundwater"), "Remove geothermal, injection, groundwater")
    keep(~(blank(d["PLAYTYPE"]) & blank(d["WELLTYPE"])), "Remove undefined well type")
    keep(blank(d["TIMESERIES"]), "Remove time-series samples")
    only_kna = int((d["Na"].isna() & d["KNa"].notna()).sum())
    keep(d[SEVEN].notna().all(axis=1), "Keep only reports with all six ions and TDS")
    unit = d["UNITSORIG"].str.strip().str.lower()
    unit_counts = unit.replace("", "(blank)").value_counts()
    keep(unit.str.contains("mg/l|ppm|mg/kg", regex=True), "Remove unconfirmed units")
    zero = (d[SEVEN] == 0).any(axis=1)
    keep(~zero, "Set aside reports with a zero (second analysis)")
    keep((d[SEVEN] > 0).all(axis=1) & (d["TDS"] >= d[IONS].max(axis=1)), "Remove impossible values")
    keep(~blank(d["BASIN"]), "Remove reports with no basin")
    keep(~d.duplicated(subset=SEVEN + ["BASIN"]), "Remove exact duplicates")
    three = d[IONS].apply(lambda s: s.map(lambda x: float(f"{x:.3g}")))
    near = int(three.duplicated(keep=False).sum())
    pd.DataFrame(counts, columns=["step", "rows_left", "rows_removed"]).to_csv(out / "filter_counts.csv", index=False)

    # ---------------------------------------------------------------- sources
    print("Step 3 of 4: sources")
    ref, src, iddb = (~blank(d[c]) for c in ("REFERENCE", "SOURCE", "IDDB"))
    d["source_used"] = np.where(ref, "R: " + d["REFERENCE"].str.strip(),
                                np.where(src, "S: " + d["SOURCE"].str.strip(), "(none)"))
    named = d["source_used"] != "(none)"
    api = d["API"].str.replace(r"\D", "", regex=True).str[:10]
    well = np.where(api.str.len() >= 10, "A" + api, np.where(blank(d["WELLNAME"]), "", "W" + d["WELLNAME"] + d["COUNTY"]))
    d["well"] = well
    rows = []
    for b, g in d.groupby("BASIN"):
        n = g.loc[g["source_used"] != "(none)", "source_used"]
        rows.append(dict(basin=b, reports=len(g), named_share=round(len(n) / len(g), 3), sources=n.nunique(),
                         sources_with_10_reports=int((n.value_counts() >= 10).sum()),
                         largest_source_share=round(n.value_counts().iloc[0] / len(g), 3) if len(n) else 0,
                         input_datasets=g["IDDB"].nunique(), fields=g.loc[~blank(g["FIELD"]), "FIELD"].nunique(),
                         counties=g.loc[~blank(g["COUNTY"]), "COUNTY"].nunique(),
                         wells=g.loc[g["well"] != "", "well"].nunique()))
    B = pd.DataFrame(rows).sort_values("reports", ascending=False)
    B["big_enough"] = B["reports"] >= MIN_SAMPLES
    B["passes_rule"] = B["big_enough"] & (B["sources"] >= MIN_SOURCES)
    B.to_csv(out / "sources_by_basin.csv", index=False)
    top = d.loc[named, "source_used"].value_counts().head(25).rename_axis("source").reset_index(name="reports")
    top.to_csv(out / "largest_sources.csv", index=False)
    big = d["BASIN"].isin(B.loc[B["big_enough"], "basin"])

    # ---------------------------------------------------------------- sodium
    print("Step 4 of 4: charge balance and calculated sodium")
    d["cbe_six"], total = balance(d, IONS)
    d["cbe_all"], _ = balance(d, IONS + EXTRA)
    raw = pd.read_csv(v23, dtype=str, keep_default_na=False, encoding="latin-1", low_memory=False,
                      usecols=lambda c: c in set(["IDUSGS", "IDDB", "UNITS"] + IONS))
    raw["IDUSGS"] = raw["IDUSGS"].str.strip()
    raw = raw.drop_duplicates("IDUSGS")
    old_sets = set(raw["IDDB"].str.strip())
    m = d[["IDUSGS", "IDDB"] + IONS].merge(raw, on="IDUSGS", how="left", suffixes=("", "_raw"))
    m.index = d.index
    ratio = pd.DataFrame({i: m[i] / number(m[i + "_raw"]) for i in IONS})
    spread = ratio.max(axis=1) / ratio.min(axis=1)
    linked = ratio.notna().all(axis=1) & (spread < 1.02) & (m["IDDB"].str.strip() == m["IDDB_raw"].fillna("").str.strip())
    factor = ratio.median(axis=1)
    tol = pd.Series(0.0, index=d.index)
    for i in IONS:
        tol += m[i + "_raw"].fillna("").map(half_digit) * factor / MEQ[i][0]
    tol = (100 * tol / total).where(linked)
    d["rounding_tolerance"] = tol
    ppm = d["UNITSORIG"].str.lower().str.contains("ppm|mg/kg")

    res = []
    groups = {"all basins kept by size": big, "reported in mg/L": big & ~ppm, "converted from ppm": big & ppm}
    for name, mask in groups.items():
        g = d[mask]
        for kind_, col in (("six ions", "cbe_six"), ("six ions + K, Sr, Ba, CO3", "cbe_all")):
            for w in (0.05, 0.1, 0.25, 0.5):
                here, extra = peak_excess(g[col], w)
                res.append(dict(group=name, balance=kind_, test=f"fixed window {w}%", reports=len(g), observed=here, estimate=extra))
        j = g[g["rounding_tolerance"].le(0.5)]
        if len(j):
            t = j["rounding_tolerance"]
            hit = (j["cbe_six"].abs() <= t).mean()
            sh = 2 * t + 0.5
            chance = 0.5 * (((j["cbe_six"] - sh).abs() <= t).mean() + ((j["cbe_six"] + sh).abs() <= t).mean())
            res.append(dict(group=name, balance="six ions", test="rounding-aware", reports=len(j), observed=hit, estimate=hit - chance))
    C = pd.DataFrame(res).round(4)
    C.to_csv(out / "calculated_sodium.csv", index=False)

    s6 = d[IONS].sum(axis=1)
    s6b = s6 - d["HCO3"] * (1 - 0.4917)
    cb_ok = d["cbe_six"].abs() <= 5
    tds_ok = ((d["TDS"] / s6 - 1).abs() <= 0.10) | ((d["TDS"] / s6b - 1).abs() <= 0.10)
    per = d[big].assign(cb_ok=cb_ok, both_ok=cb_ok & tds_ok).groupby("BASIN").agg(
        reports=("cb_ok", "size"), pass_charge_balance=("cb_ok", "mean"), pass_standard_check=("both_ok", "mean"),
        median_cbe=("cbe_six", "median"), median_cbe_with_extra_ions=("cbe_all", "median")).round(3)
    per.to_csv(out / "standard_check_by_basin.csv")
    d["IDDB"] = d["IDDB"].str.strip()
    new = d[~d["IDDB"].isin(old_sets)]
    new.groupby(["BASIN", "IDDB"]).size().rename("reports").to_csv(out / "new_in_version_3.csv")

    # ---------------------------------------------------------------- report
    g = d[big]
    cannot = float((~g["rounding_tolerance"].le(0.5)).mean()) if len(g) else np.nan
    win = C[(C.group == "all basins kept by size") & C.test.str.startswith("fixed")]["estimate"].max()
    ra = C[(C.group == "all basins kept by size") & (C.test == "rounding-aware")]["estimate"]
    ra = float(ra.iloc[0]) if len(ra) else np.nan
    say("PAPER C - DATA CHECK")
    say("=" * 60)
    say("\n1. FILTERS (rows left / removed)")
    for lab, left, gone in counts:
        say(f"  {left:>8,}  {gone:>8,}  {lab}")
    say(f"  Reports in near-duplicate groups (same ions to 3 figures): {near:,}")
    say(f"  Set aside because only K+Na together was reported: {only_kna:,}")
    say("  Original units: " + ", ".join(f"{k} {v:,}" for k, v in unit_counts.head(6).items()))
    say("\n2. SOURCES (OPEN 2)")
    say(f"  Reports with REFERENCE filled: {ref.mean():.1%}   SOURCE filled: {src.mean():.1%}   either: {named.mean():.1%}")
    say(f"  Different named sources: {d.loc[named, 'source_used'].nunique():,}")
    if len(top):
        say(f"  Largest named source holds {top['reports'].iloc[0] / len(d):.1%} of all reports: {top['source'].iloc[0][:90]}")
    say(f"  Basins with at least {MIN_SAMPLES} reports: {int(B.big_enough.sum())};  also with {MIN_SOURCES} sources: {int(B.passes_rule.sum())};"
        f"  with 6 sources: {int((B.big_enough & (B.sources >= 6)).sum())}")
    say("\n  " + B[B.big_enough].drop(columns=["big_enough"]).to_string(index=False).replace("\n", "\n  "))
    say("\n3. CHARGE BALANCE (basins kept by size)")
    say(f"  Reports: {len(g):,}   within +-5%: {cb_ok[big].mean():.1%}   pass both standard checks: {(cb_ok & tds_ok)[big].mean():.1%}")
    say("\n4. CALCULATED SODIUM (OPEN 1)")
    say(f"  Linked to the original digits in version 2.3: {linked[big].mean():.1%}")
    say(f"  Cannot tell (coarse rounding or not linked): {cannot:.1%}")
    say(f"  Estimate from the peak at zero (largest window result): {win:.1%}")
    say(f"  Estimate from the rounding-aware test: {ra:.1%}")
    say("\n  " + C.to_string(index=False).replace("\n", "\n  "))
    say(f"\n5. NEW IN VERSION 3.0 (possible outside test): {len(new):,} reports from {new['IDDB'].nunique()} datasets")
    say("\nFiles written to: " + str(out))
    say("Send the text above, or data_check_report.txt, back to Claude.")
    (out / "data_check_report.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
