"""
Paper C - script 4a: the accuracy gate
Trains the main classifier on the main blocks and scores it on the pilot blocks.
If 19 basins do not pass, the gate is run once more with the basin groups in code/basin_groups.csv.

Needs script 2. Finished steps are saved, so a stopped run continues where it ended.
Run:  python 04a_accuracy_gate.py
"""
import argparse, hashlib, itertools, json, sys, time
from pathlib import Path

try:
    import numpy as np, pandas as pd
    from scipy.spatial import cKDTree
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
except ImportError as e:
    sys.exit(f"Missing package: {e.name}. Run:  python -m pip install numpy pandas scipy scikit-learn")

PROJECT = Path(__file__).resolve().parent.parent
IONS = ["Na", "Ca", "Mg", "Cl", "SO4", "HCO3"]
LIMIT, SEEDS, TREES, TUNE_TREES, BATCH, BOOT = 0.35, 5, 500, 100, 25, 2000
GRID = list(itertools.product(["gini", "extratrees"], [2, 4, 6], [1, 5, 20], ["none", "balanced"]))


def votes(setting, X, y, T, seed, K, trees):
    rule, mtry, leaf, weight = setting
    kind = ExtraTreesClassifier if rule == "extratrees" else RandomForestClassifier
    w = None
    if weight == "balanced":
        n = np.bincount(y, minlength=K)
        w = (len(y) / (np.maximum(n, 1) * (n > 0).sum()))[y]
    total = np.zeros((len(T), K), np.float32)
    for b in range(trees // BATCH):
        m = kind(BATCH, max_features=mtry, min_samples_leaf=leaf, bootstrap=True, n_jobs=-1, random_state=seed * 1000 + b)
        m.fit(X, y, sample_weight=w)
        total[:, m.classes_] += m.predict_proba(T)
    return total


def balanced(right, y, w=None):
    """Mean share correct per class, over classes that are present."""
    w = np.ones(len(y)) if w is None else w
    n, s = np.bincount(y, w), np.bincount(y, w * right)
    return (s[n > 0] / n[n > 0]).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=str(PROJECT))
    ap.add_argument("--groups", default=str(Path(__file__).resolve().parent / "basin_groups.csv"))
    a = ap.parse_args()
    project = Path(a.project)
    source, groups = project / "data" / "clean" / "paper_c_reports.csv", Path(a.groups)
    for f in (source, groups):
        if not f.exists():
            sys.exit(f"File not found: {f}")
    out = project / "results" / "04a_accuracy_gate"
    out.mkdir(parents=True, exist_ok=True)
    stamp = hashlib.sha256(source.read_bytes() + groups.read_bytes()).hexdigest()
    saved = out / "finished_steps.json"
    done = json.loads(saved.read_text()) if saved.exists() else {"stamp": stamp}
    if done.get("stamp") != stamp:
        sys.exit("The data or basin_groups.csv changed after this gate was started. The gate must not be repeated with new groups. "
                 "Send this message to Claude.")
    lines, start = [], time.time()

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))

    def once(key, work):
        if key not in done:
            t = time.time()
            done[key] = work()
            tmp = saved.with_suffix(".tmp")
            tmp.write_text(json.dumps(done))
            tmp.replace(saved)
            print(f"  finished: {key} ({time.time() - t:.0f} s)", flush=True)
        return done[key]

    c = pd.read_csv(source, low_memory=False)
    g = pd.read_csv(groups, encoding="utf-8-sig")
    missing = sorted(set(c["BASIN"]) - set(g["basin"]))
    if missing or g["basin"].duplicated().any():
        sys.exit(f"basin_groups.csv must list every basin once. Missing: {missing}")
    L = np.log(c[IONS].to_numpy(float))
    X = np.c_[L - L.mean(1, keepdims=True), np.log(c["TDS"].to_numpy(float))].astype(np.float32)
    part, pilot = c["part"].to_numpy(), (c["part"] == -1).to_numpy()
    t = np.radians(c[["LATITUDE", "LONGITUDE"]].to_numpy())
    xyz = np.c_[np.cos(t[:, 0]) * np.cos(t[:, 1]), np.cos(t[:, 0]) * np.sin(t[:, 1]), np.sin(t[:, 0])]
    far = 6371 * cKDTree(xyz[~pilot]).query(xyz[pilot])[0] > 10
    block = pd.factorize(c.loc[pilot, "block"])[0]
    home = pd.factorize(c.loc[pilot, "BASIN"])[0]

    # resample whole pilot blocks inside each basin
    rng, owner = np.random.default_rng(20261220), np.array([home[block == b][0] for b in range(block.max() + 1)])
    W = np.zeros((BOOT, len(owner)))
    for b in np.unique(owner):
        idx = np.flatnonzero(owner == b)
        W[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), BOOT)

    def gate(label, name):
        y, names = pd.factorize(label, sort=True)
        K = len(names)
        need = LIMIT * (1 - 1 / K) + 1 / K

        def tune(s):                                             # inside the main blocks only; scores are not shown
            r = []
            for f in range(5):
                tr, te = ~pilot & (part != f), part == f
                p = votes(s, X[tr], y[tr], X[te], f + 1, K, TUNE_TREES).argmax(1)
                r.append(balanced(p == y[te], y[te]))
            return float(np.mean(r))
        score = [once(f"{name} | tuning {i + 1} of {len(GRID)}", lambda s=s: tune(s)) for i, s in enumerate(GRID)]
        best = GRID[int(np.argmax(score))]

        def by_block(seed):
            return votes(best, X[~pilot], y[~pilot], X[pilot], seed, K, TREES).argmax(1).tolist()

        def by_chance(seed):
            q, p = np.random.default_rng(seed).permutation(len(c)) % 5, np.empty(len(c), int)
            for f in range(5):
                te = pilot & (q == f)
                p[te] = votes(best, X[q != f], y[q != f], X[te], seed * 10 + f, K, TREES).argmax(1)
            return p[pilot].tolist()
        P = np.array([once(f"{name} | split by block | seed {s}", lambda s=s: by_block(s)) for s in range(1, SEEDS + 1)])
        Q = np.array([once(f"{name} | random split | seed {s}", lambda s=s: by_chance(s)) for s in (1, 2)])
        yp = y[pilot]
        hb, hr = (P == yp).mean(0), (Q == yp).mean(0)

        def line(sel):
            b, r = balanced(hb[sel], yp[sel]), balanced(hr[sel], yp[sel])
            B = np.array([[balanced(h[sel], yp[sel], W[i][block[sel]]) for h in (hb, hr)] for i in range(BOOT)])
            return b, r, np.percentile(B[:, 0], [2.5, 97.5]), np.percentile(B[:, 1] - B[:, 0], [2.5, 97.5]), hb[sel].mean(), hr[sel].mean()
        say(f"\n{name.upper()}  ({K} classes)")
        say(f"  Model: {best[0]}, {best[1]} inputs per split, at least {best[2]} reports per leaf, class weights {best[3]}")
        b, *_ = first = line(np.ones(len(yp), bool))
        skill = (b - 1 / K) / (1 - 1 / K)
        for lab, v in (("all pilot reports", first), ("over 10 km away", line(far))):
            say(f"  {lab}: balanced accuracy {v[0]:.1%} (95% interval {v[2][0]:.1%} to {v[2][1]:.1%}), accuracy {v[4]:.1%}")
            say(f"      random split {v[1]:.1%}, accuracy {v[5]:.1%}; drop in balanced accuracy {100 * (v[1] - v[0]):.1f} points "
                f"(95% interval {100 * v[3][0]:.1f} to {100 * v[3][1]:.1f})")
        seeds = [balanced(p == yp, yp) for p in P]
        say(f"  Range over {SEEDS} seeds: {min(seeds):.1%} to {max(seeds):.1%}")
        say(f"  GATE: needs {need:.1%}, reached {b:.1%}, skill {skill:.3f} against {LIMIT}: {'PASS' if skill >= LIMIT else 'FAIL'}")
        C = np.zeros((K, K))
        for p in P:
            np.add.at(C, (yp, p), 1 / SEEDS)
        C = pd.DataFrame(C / C.sum(1, keepdims=True), index=names, columns=names)
        tag = name.replace(" ", "_")
        C.round(3).to_csv(out / f"confusion_{tag}.csv")
        each = pd.DataFrame(dict(pilot_reports=np.bincount(yp, minlength=K), pilot_blocks=[len(np.unique(block[yp == k])) for k in range(K)],
                                 correct=np.diag(C).round(3)), index=names)
        off = C.to_numpy() * (1 - np.eye(K))
        each["most_often_taken_for"], each["share"] = names[off.argmax(1)], off.max(1).round(3)
        each.to_csv(out / f"by_class_{tag}.csv")
        say("  " + each.to_string().replace("\n", "\n  "))
        return bool(skill >= LIMIT)

    say("PAPER C - ACCURACY GATE")
    say("=" * 60)
    say(f"{len(c):,} reports. Training: {(~pilot).sum():,} in main blocks. Scoring: {pilot.sum():,} in {len(owner)} pilot blocks")
    use = None
    if gate(c["BASIN"], "single basins"):
        use = "single basins"
    else:
        merged = c["BASIN"].map(g.set_index("basin")["group"])
        if gate(merged, "basin groups"):
            use = "basin groups"
    say(f"\nRESULT: {'continue with ' + use if use else 'the gate failed twice. The study stops and is redesigned'}")
    (out / "decision.json").write_text(json.dumps(dict(classes=use, data_and_groups_sha256=stamp)))
    say(f"Time this run: {(time.time() - start) / 60:.0f} min. Files written to: {out}")
    (out / "gate_report.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
