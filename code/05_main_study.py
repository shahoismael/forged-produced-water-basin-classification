"""
Paper C - script 5: the main study, one fold at a time (classifiers, forgers, boundary check, detectors)
The numbers are saved but not shown. Script 6 shows them when all five folds are finished.

Needs scripts 2, 4a and 4b, and paper_c_tools.py. Finished steps are saved, so a stopped run continues.
Run:  python 05_main_study.py --fold 1     (then 2, 3, 4, 5)
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

try:
    import numpy as np, pandas as pd
    from scipy.spatial import cKDTree
    import paper_c_tools as T
except ImportError as e:
    sys.exit(f"Missing: {e.name}. Run:  python -m pip install numpy pandas scipy scikit-learn phreeqpython")

HERE = Path(__file__).resolve().parent
SETTING = ("extratrees", 6, 5, "balanced")                       # chosen by script 4a
REPORTS, ATTEMPTS, SEEDS = 400, 1000, 5
MAIN, STRICT, LOOSE = .80, .90, .50                              # chance of surviving a re-test
EXTRA = {"K": (39.098, 1), "Sr": (43.81, 1), "Ba": (68.664, 1), "CO3": (30.004, -1)}


def code_stamp(project):
    """Fingerprint of everything that must stay the same from the first fold to the final tables."""
    h = hashlib.sha256((project / "data" / "clean" / "paper_c_reports.csv").read_bytes())
    for f in ("paper_c_tools.py", "05_main_study.py", "06_statistics.py"):
        h.update((HERE / f).read_bytes())
    return h.hexdigest()


def even_draw(basin, pool, n, order):
    """About n reports, spread as evenly as possible over the basins, in a fixed random order."""
    left = {b: list(sorted(pool[basin[pool] == b], key=lambda i: order[i])) for b in np.unique(basin[pool])}
    out, r = [], 0
    while len(out) < n and any(len(v) > r for v in left.values()):
        out += [v[r] for v in left.values() if len(v) > r]
        r += 1
    return np.sort(np.array(out[:n]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, choices=range(1, 6))
    ap.add_argument("--project", default=str(HERE.parent))
    ap.add_argument("--reports", type=int, default=REPORTS)
    ap.add_argument("--attempts", type=int, default=ATTEMPTS)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    a = ap.parse_args()
    project, N, f = Path(a.project), a.attempts, a.fold - 1
    if not (project / "results" / "04b_rehearsal" / "rehearsal_report.txt").exists():
        sys.exit("Run script 04b first.")
    out = project / "results" / "05_main_study"
    out.mkdir(parents=True, exist_ok=True)
    plan = dict(stamp=code_stamp(project), reports=a.reports, attempts=N, seeds=a.seeds)
    lock = out / "lock.json"
    if not lock.exists():
        lock.write_text(json.dumps(plan, indent=1))
    elif json.loads(lock.read_text()) != plan:
        sys.exit("The data, the code or the settings changed after the main study started. Send this message to Claude.")
    cache = out / f"steps_fold{a.fold}"
    cache.mkdir(exist_ok=True)
    start = time.time()

    d = pd.read_csv(project / "data" / "clean" / "paper_c_reports.csv", low_memory=False)
    X = d[T.SEVEN].to_numpy(float)
    E = np.zeros((len(d), 2))
    for c, (w, s) in EXTRA.items():
        v = pd.to_numeric(d[c], errors="coerce").fillna(0).clip(lower=0).to_numpy() / w
        E += np.c_[s * v, v]
    y, names = pd.factorize(d["BASIN"], sort=True)
    basin, part = d["BASIN"].to_numpy(str), d["part"].to_numpy()
    order = np.random.default_rng(20261220).permutation(len(d))
    test, alarm = np.flatnonzero(part == f), np.flatnonzero(part == (f + 1) % 5)
    train = np.flatnonzero(np.isin(part, [(f + i) % 5 for i in (2, 3, 4)]))
    copy = np.flatnonzero((part == (f + 1) % 5) | (part == -1))  # the outside forger shares no block with the real classifier
    t = np.radians(d[["LATITUDE", "LONGITUDE"]].to_numpy(float))
    xyz = np.c_[np.cos(t[:, 0]) * np.cos(t[:, 1]), np.cos(t[:, 0]) * np.sin(t[:, 1]), np.sin(t[:, 0])]
    km = 6371 * cKDTree(xyz[train]).query(xyz[test])[0]
    ok = T.standard_check(X[test])
    if T.saturation(X[test[:1]]) is None:
        sys.exit("The mineral test needs phreeqpython.")
    print(f"PAPER C - MAIN STUDY, FOLD {a.fold}: {len(train):,} training, {len(alarm):,} alarm and {len(test):,} test reports", flush=True)

    ref = even_draw(basin, train[T.standard_check(X[train])], 1000, order)
    for seed in range(1, a.seeds + 1):
        if (out / f"done_fold{a.fold}_seed{seed}.json").exists():
            print(f"  seed {seed}: already finished", flush=True)
            continue

        def once(name, work):
            p = cache / f"s{seed}_{name.replace(' ', '_')}.npz"
            if not p.exists():
                t0 = time.time()
                r = work()
                tmp = p.with_suffix(".part.npz")
                np.savez(tmp, *[np.asarray(x) for x in r])
                tmp.replace(p)
                print(f"  seed {seed}: {name} ({time.time() - t0:.0f} s)", flush=True)
            with np.load(p) as z:
                return [z[k] for k in z.files]
        s0 = 1000 * a.fold + 100 * seed
        model = T.main_classifier(SETTING, X[train], y[train], s0)
        other = T.main_classifier(SETTING, X[copy], y[copy], s0 + 50)
        gap = lambda Z: np.diff(np.sort(model.predict_proba(T.inputs(Z)), 1)[:, -2:], axis=1)[:, 0]
        says = lambda Z: model.predict(T.inputs(Z))
        guess = says(X[test])
        pick, plain = even_draw(basin, test[(guess == y[test]) & ok], a.reports, order), even_draw(basin, test, a.reports, order)
        R, G, yr, gg = T.Reports(X[pick], E[pick]), T.Reports(X[plain], E[plain]), y[pick], says(X[plain])
        g = np.random.default_rng(s0)

        # ------------------------------------------------- forgers
        J = {"random": once("random search", lambda: T.search(model, R, yr, N, MAIN, guided=False, seed=s0 + 1)),
             "guided": once("guided", lambda: T.search(model, R, yr, N, MAIN, seed=s0 + 2)),
             "guided90": once("guided strict", lambda: T.search(model, R, yr, N, STRICT, seed=s0 + 2)),
             "guided50": once("guided loose", lambda: T.search(model, R, yr, N, LOOSE, seed=s0 + 2)),
             "outside": once("outside", lambda: T.search(other, R, yr, N, MAIN, seed=s0 + 3))}
        made = {k: v[0] for k, v in J.items()}
        H = R.X.copy()
        H[:, :6] *= np.exp(g.normal(0, T.LAB * np.sqrt(2), (len(R), 6)))
        H[:, 6] += (H[:, :6] - R.X[:, :6]).sum(1)
        made["careless"] = T.careless(R, g)
        made["blending"] = T.blend(R, yr, X[train], y[train], MAIN, g)[0]
        made["copying"] = X[[g.choice(train[y[train] != k]) for k in yr]]
        sat = once("minerals", lambda: [T.saturation(X[ref])] + [T.saturation(Z) for Z in made.values()])
        top = np.nanpercentile(sat[0], 99, axis=0)
        fine = {k: ~(s > top).any(1) for k, s in zip(made, sat[1:])}
        F = d.iloc[pick][["IDUSGS", "BASIN", "block", "exactly_balanced", "source"]].reset_index(drop=True)
        F.insert(0, "seed", seed)
        F.insert(0, "fold", a.fold)
        F["km"] = km[np.searchsorted(test, pick)]
        F["honest"] = says(H) != yr
        for k, Z in made.items():
            F[f"moved_{k}"] = says(Z) != yr
            F[f"check_{k}"], F[f"mineral_{k}"] = T.standard_check(Z), fine[k]
            F[f"win_{k}"] = F[f"moved_{k}"] & F[f"check_{k}"] & F[f"mineral_{k}"]
            F[f"survival_{k}"] = T.survival(R.X, Z)

        # ------------------------------------------------- boundary check and confidence cut-off
        def boundary(Z, extra, k, name, n):
            return once(name, lambda: T.search(model, T.Reports(Z, extra), k, N, MAIN, seed=s0 + n, review=True))[1] < 0
        und, gap0 = boundary(G.X, G.extra, gg, "boundary check on genuine", 4), gap(G.X)
        s = np.sort(gap0)
        cut = s[und.sum()] if und.sum() < len(s) else 1.01       # the same share of genuine reports is undecided
        Q = d.iloc[plain][["IDUSGS", "BASIN", "block", "exactly_balanced", "source"]].reset_index(drop=True)
        Q.insert(0, "seed", seed)
        Q.insert(0, "fold", a.fold)
        Q["km"] = km[np.searchsorted(test, plain)]
        Q["right"], Q["undecided_check"], Q["undecided_cutoff"] = gg == y[plain], und, gap0 < cut
        for i, k in enumerate(("guided", "guided50", "outside")):
            F[f"caught_check_{k}"] = boundary(made[k], R.extra, says(made[k]), f"boundary check on {k}", 5 + i)
            F[f"caught_cutoff_{k}"] = gap(made[k]) < cut

        # ------------------------------------------------- ordinary detectors
        det = T.Detectors(X[train], y[train], model, s0)
        q = g.permutation(train[T.standard_check(X[train])])[:12000]
        h = len(q) // 2
        K, n3 = T.Reports(X[q[:h]], E[q[:h]]), h // 3
        Z, allowed = T.random_change(K, MAIN, g)
        Bz, mixed = T.blend(K.part(np.arange(n3)), y[q[:n3]], X[train], y[train], MAIN, g)
        det.train(X[q[h:]], np.r_[Z[allowed], T.careless(K.part(np.arange(n3, 2 * n3)), g), Bz[mixed]], s0)
        info = dict(fold=a.fold, seed=seed, cut_off=float(cut), detectors={})
        for i, n in enumerate(T.Detectors.NAMES):
            level, v = np.quantile(det.score(n, X[alarm]), .99), det.score(n, X[test])
            rate = float((v > level).mean())
            reset = rate > .02
            if reset:
                level = np.quantile(v, .99)
            spread = v.std()
            rings = lambda V, n=n, level=level, spread=spread: np.maximum(det.score(n, V) - level, 0) / spread
            Xa, ca, _ = once(f"adaptive against {n}", lambda: T.search(model, R, yr, N, MAIN, alarm=rings, seed=s0 + 10 + i))
            F[f"adaptive_{i}"] = (ca < 0) & ~(T.saturation(Xa) > top).any(1)
            info["detectors"][n] = dict(false_alarms=rate, reset=bool(reset), **{k: float((det.score(n, made[k]) > level).mean()) for k in
                                        ("guided", "outside", "careless", "blending", "copying")})
        rings = lambda V: np.maximum(cut - gap(V), 0)
        Xa, ca, _ = once("adaptive against cut-off", lambda: T.search(model, R, yr, N, MAIN, alarm=rings, seed=s0 + 20))
        F["adaptive_cutoff"] = (ca < 0) & ~(T.saturation(Xa) > top).any(1)

        # ------------------------------------------------- save
        A = d.iloc[test][["IDUSGS", "BASIN", "block"]].reset_index(drop=True)
        A.insert(0, "seed", seed)
        A.insert(0, "fold", a.fold)
        A["km"], A["right"], A["reported"] = km, guess == y[test], names[guess]
        A["passes_standard_check"] = ok
        for nm, tab in (("classifier", A), ("genuine", Q), ("forged", F)):
            tab.to_csv(out / f"{nm}_fold{a.fold}_seed{seed}.csv", index=False)
        np.savez_compressed(out / f"values_fold{a.fold}_seed{seed}.npz", original=R.X, IDUSGS=F["IDUSGS"].to_numpy(), **made)
        live = J["guided"][1] < 5
        rules = dict(survival=bool((T.survival(R.X, made["guided"])[live] >= MAIN).all()),
                     standard_check=bool(T.standard_check(made["guided"])[live].all()),
                     digits=bool((T.digits(made["guided"])[live] == R.k[live]).all()), blocks=not set(d["block"].iloc[train]) & set(d["block"].iloc[test]))
        info["rules"] = rules
        (out / f"done_fold{a.fold}_seed{seed}.json").write_text(json.dumps(info, indent=1))
        print(f"  seed {seed} finished. Rules kept: {'PASS' if all(rules.values()) else 'FAIL ' + str(rules)}", flush=True)
    left = [(i, s) for i in range(1, 6) for s in range(1, a.seeds + 1) if not (out / f"done_fold{i}_seed{s}.json").exists()]
    print(f"Fold {a.fold} finished in {(time.time() - start) / 60:.0f} min. " +
          (f"Folds still to run: {sorted({i for i, _ in left})}" if left else "All folds are finished. Now run:  python 06_statistics.py"))


if __name__ == "__main__":
    main()
