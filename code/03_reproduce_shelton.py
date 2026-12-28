"""
Paper C - script 3: reproduce the published basin classifier (Shelton et al., 2021)
  Part A  their files, their outlier removal, their split, their Random Forest settings
  Part B  the same model on our clean data: random split against split by block (scored on pilot blocks only)

Needs scripts 1 and 2 to have run. Finished models are saved, so a stopped run continues where it ended.
Run:  python 03_reproduce_shelton.py
"""
import argparse, json, math, sys, time
from pathlib import Path

try:
    import numpy as np, pandas as pd
    from scipy.spatial import cKDTree
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.metrics import balanced_accuracy_score
except ImportError as e:
    sys.exit(f"Missing package: {e.name}. Run:  python -m pip install numpy pandas scipy scikit-learn")

PROJECT = Path(__file__).resolve().parent.parent
SEVEN = ["TDS", "HCO3", "Ca", "Cl", "Mg", "Na", "SO4"]           # their order of outlier removal
NINE = SEVEN + ["PH", "SG"]
BASINS = ["Anadarko", "Appalachian", "Arkla", "Big Horn", "Central Kansas Uplift", "Chautauqua Platform", "Denver", "East Texas",
          "Gulf Coast", "Green River", "Illinois", "Michigan", "Permian", "Powder River", "Raton", "Sedgwick", "San Juan",
          "Southern Oklahoma", "Williston", "Wind River"]        # their order when the basins are joined
# name: (data, split rule, mtry, published accuracy %) - Tables 1 and 2 of the paper
PUBLISHED = {"seven inputs, gini": (7, "gini", 2, 66.55), "seven inputs, extratrees": (7, "extratrees", 6, 67.12),
             "nine inputs, gini": (9, "gini", 3, 72.97), "nine inputs, extratrees": (9, "extratrees", 5, 73.47)}
TREES, BATCH = 500, 25                                           # 500 is the ranger default; batches keep memory low


class RSample:
    """R's set.seed() and sample(n), R 3.6 or later, so that the published split is recreated."""

    def __init__(self, seed):
        s = seed
        for _ in range(50):
            s = (69069 * s + 1) & 0xFFFFFFFF
        key = []
        for _ in range(625):
            s = (69069 * s + 1) & 0xFFFFFFFF
            key.append(s)
        self.mt = np.random.MT19937()
        self.mt.state = {"bit_generator": "MT19937", "state": {"key": np.array(key[1:], dtype=np.uint32), "pos": 624}}

    def unif(self):
        u = int(self.mt.random_raw()) * 2.3283064365386963e-10
        return min(max(u, 2.328306437080797e-10), 1 - 2.328306437080797e-10)

    def index(self, n):
        bits = math.ceil(math.log2(n)) if n > 1 else 0
        while True:
            v, k = 0, 0
            while k <= bits:
                v = 65536 * v + int(self.unif() * 65536)
                k += 16
            v &= (1 << bits) - 1
            if v < n:
                return v

    def sample(self, n):
        x, y, m = list(range(n)), [], n
        for _ in range(n):
            j = self.index(m)
            y.append(x[j])
            m -= 1
            x[j] = x[m]
        return np.array(y)


def votes(rule, mtry, X, y, T, seed, K):
    """Share of trees voting for each class. y holds codes 0..K-1."""
    kind = ExtraTreesClassifier if rule == "extratrees" else RandomForestClassifier
    total = np.zeros((len(T), K))
    for b in range(TREES // BATCH):
        m = kind(BATCH, max_features=mtry, bootstrap=True, n_jobs=-1, random_state=seed * 1000 + b).fit(X, y)
        total[:, m.classes_] += m.predict_proba(T)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=str(PROJECT))
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    project = Path(a.project)
    theirs, ours = project / "data" / "Shelton-2021", project / "data" / "clean" / "paper_c_reports.csv"
    for f in (theirs / "PWGDBStep6_80percent.csv", theirs / "PWGDBStep6_60percent.csv", ours):
        if not f.exists():
            sys.exit(f"File not found: {f}")
    if RSample(42).sample(10).tolist() != [0, 4, 9, 7, 1, 3, 5, 8, 6, 2]:
        sys.exit("The R random numbers could not be recreated. Send this message to Claude.")
    out = project / "results" / "03_reproduce_shelton"
    out.mkdir(parents=True, exist_ok=True)
    saved = out / "finished_models.json"
    done = json.loads(saved.read_text()) if saved.exists() else {}
    lines, start = [], time.time()

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))

    def once(key, work):
        if key not in done:
            t = time.time()
            done[key] = work()
            tmp = saved.with_suffix(".tmp")
            tmp.write_text(json.dumps(done, indent=1))
            tmp.replace(saved)
            print(f"  finished: {key} ({time.time() - t:.0f} s)", flush=True)
        return done[key]

    # ------------------------------------------------------------- their data
    def no_outliers(file, cols):
        d = pd.read_csv(theirs / file, encoding="utf-8-sig", low_memory=False)
        parts = []
        for b in BASINS:
            g = d[d["BASIN"] == b]
            for c in cols:                                       # one after the other, as in their R code
                if len(g):
                    lo, hi = np.quantile(g[c], [.01, .99])
                    g = g[(g[c] >= lo) & (g[c] <= hi)]
            parts.append(g)
        return len(d), pd.concat(parts, ignore_index=True)

    say("PAPER C - REPRODUCTION OF SHELTON ET AL. (2021)")
    say("=" * 60)
    n7, d7 = no_outliers("PWGDBStep6_80percent.csv", SEVEN)
    n9, d9 = no_outliers("PWGDBStep6_60percent.csv", NINE)
    r = RSample(1734)                                            # their seed; seven inputs first, then nine
    d7, d9 = d7.iloc[r.sample(len(d7))], d9.iloc[r.sample(len(d9))]
    cut7, cut9 = round(len(d7) * .9), round(len(d9) * .8)
    sets = {7: (d7, cut7, SEVEN), 9: (d9, cut9, NINE)}
    say(f"\nA. THEIR DATA\n  Seven inputs: {n7:,} reports, {len(d7):,} after outlier removal, {cut7:,} train, {len(d7) - cut7:,} test, {d7.BASIN.nunique()} basins")
    say(f"  Nine inputs:  {n9:,} reports, {len(d9):,} after outlier removal, {cut9:,} train, {len(d9) - cut9:,} test, {d9.BASIN.nunique()} basins\n")

    rows = []
    for name, (k, rule, mtry, pub) in PUBLISHED.items():
        d, cut, cols = sets[k]
        y, names = pd.factorize(d["BASIN"], sort=True)
        X = d[cols].to_numpy(np.float32)

        def work(seed):
            p = votes(rule, mtry, X[:cut], y[:cut], X[cut:], seed, len(names)).argmax(1)
            return [float((p == y[cut:]).mean()), float(balanced_accuracy_score(y[cut:], p))]
        res = np.array([once(f"A | {name} | seed {s}", lambda s=s: work(s)) for s in range(1, a.seeds + 1)]) * 100
        major = 100 * (y[cut:] == np.bincount(y[:cut]).argmax()).mean()
        m = res[:, 0].mean()
        rows.append(dict(model=name, published=pub, ours=round(m, 2), lowest=round(res[:, 0].min(), 2), highest=round(res[:, 0].max(), 2),
                         difference=round(m - pub, 2), balanced_accuracy=round(res[:, 1].mean(), 2), always_largest_basin=round(major, 2),
                         within_2_points=bool(abs(m - pub) <= 2)))
    A = pd.DataFrame(rows)
    A.to_csv(out / "reproduction.csv", index=False)
    say("  Accuracy on their test set (%)")
    say("  " + A.to_string(index=False).replace("\n", "\n  "))
    best = A[A.model.str.contains("extratrees")]
    say(f"\n  Reproduction (both extratrees models within 2 points): {'PASS' if best.within_2_points.all() else 'FAIL'}")

    # ------------------------------------------------------------- our data
    c = pd.read_csv(ours, low_memory=False)
    y, names = pd.factorize(c["BASIN"], sort=True)
    X, K = c[SEVEN].to_numpy(np.float32), len(names)
    pilot = (c["part"] == -1).to_numpy()
    t = np.radians(c[["LATITUDE", "LONGITUDE"]].to_numpy())
    xyz = np.c_[np.cos(t[:, 0]) * np.cos(t[:, 1]), np.cos(t[:, 0]) * np.sin(t[:, 1]), np.sin(t[:, 0])]
    far = 6371 * cKDTree(xyz[~pilot]).query(xyz[pilot])[0] > 10

    def score(p):
        q = y[pilot]
        return dict(all=[float((p == q).mean()), float(balanced_accuracy_score(q, p))],
                    far=[float((p[far] == q[far]).mean()), float(np.mean([(p[far] == q[far])[q[far] == b].mean() for b in np.unique(q[far])]))])

    def by_block(seed):
        return score(votes("extratrees", 6, X[~pilot], y[~pilot], X[pilot], seed, K).argmax(1))

    def by_chance(seed):                                         # five random parts; only pilot reports are scored
        part = np.random.default_rng(seed).permutation(len(c)) % 5
        p = np.empty(len(c), int)
        for f in range(5):
            te = pilot & (part == f)
            p[te] = votes("extratrees", 6, X[part != f], y[part != f], X[te], seed * 10 + f, K).argmax(1)
        return score(p[pilot])

    say(f"\nB. OUR DATA: {len(c):,} reports, {K} basins. Scored on the same {pilot.sum():,} pilot reports; no main block is scored")
    R = {}
    for lab, work in (("random split", by_chance), ("split by block", by_block)):
        res = [once(f"B | {lab} | seed {s}", lambda s=s: work(s)) for s in range(1, a.seeds + 1)]
        R[lab] = {g: 100 * np.mean([x[g] for x in res], axis=0) for g in ("all", "far")}
    tab = pd.DataFrame([dict(reports=g, n=n, split=lab, accuracy=round(R[lab][k][0], 2), balanced_accuracy=round(R[lab][k][1], 2))
                        for g, k, n in (("all pilot", "all", int(pilot.sum())), ("over 10 km away", "far", int(far.sum()))) for lab in R])
    tab.to_csv(out / "random_against_block.csv", index=False)
    say("  " + tab.to_string(index=False).replace("\n", "\n  "))
    for g, k in (("all pilot reports", "all"), ("reports over 10 km away", "far")):
        x = R["random split"][k] - R["split by block"][k]
        say(f"  Drop from random split to split by block, {g}: accuracy {x[0]:.1f} points, balanced accuracy {x[1]:.1f} points")
    say(f"\nSoftware: Python {sys.version.split()[0]}, scikit-learn {__import__('sklearn').__version__}, numpy {np.__version__}. Time this run: {(time.time() - start) / 60:.0f} min")
    say(f"Files written to: {out}")
    (out / "reproduction_report.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
