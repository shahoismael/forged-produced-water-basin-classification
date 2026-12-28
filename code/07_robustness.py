"""
Paper C - script 7: robustness checks (Section 10) and the two other classifiers
Uses seed 1 of each fold of the main study, on half of its forged reports.

Needs script 5 (all folds). Finished steps are saved, so a stopped run continues.
Run:  python 07_robustness.py            (all five folds, then the tables)
      python 07_robustness.py --fold 2   (one fold only)
"""
import argparse, importlib.util, json, sys, time
from pathlib import Path

try:
    import numpy as np, pandas as pd
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import paper_c_tools as T
except ImportError as e:
    sys.exit(f"Missing: {e.name}. Run:  python -m pip install numpy pandas scipy scikit-learn phreeqpython")

HERE, SEED, BOOT = Path(__file__).resolve().parent, 1, 2000
spec = importlib.util.spec_from_file_location("main_study", HERE / "05_main_study.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def check(X, tol):
    """Standard check with another charge balance tolerance."""
    s, t = X[:, :6].sum(1), X[:, 6]
    s2 = s - X[:, 5] * (1 - .4917)
    return (np.abs(T.charge(X)) <= tol) & ((np.abs(t / s - 1) <= .1) | (np.abs(t / s2 - 1) <= .1))


def run_fold(project, fold, attempts, out):
    f, s0 = fold - 1, 1000 * fold + 100 * SEED
    cache = out / f"steps_fold{fold}"
    cache.mkdir(parents=True, exist_ok=True)

    def once(name, work):
        p = cache / f"{name.replace(' ', '_')}.npz"
        if not p.exists():
            t0 = time.time()
            r = work()
            tmp = p.with_suffix(".part.npz")
            np.savez(tmp, *[np.asarray(x) for x in r])
            tmp.replace(p)
            print(f"  fold {fold}: {name} ({time.time() - t0:.0f} s)", flush=True)
        with np.load(p) as z:
            return [z[k] for k in z.files]

    d = pd.read_csv(project / "data" / "clean" / "paper_c_reports.csv", low_memory=False)
    X = d[T.SEVEN].to_numpy(float)
    E = np.zeros((len(d), 2))
    for c, (w, sg) in S.EXTRA.items():
        v = pd.to_numeric(d[c], errors="coerce").fillna(0).clip(lower=0).to_numpy() / w
        E += np.c_[sg * v, v]
    y, names = pd.factorize(d["BASIN"], sort=True)
    basin, part = d["BASIN"].to_numpy(str), d["part"].to_numpy()
    order = np.random.default_rng(20261220).permutation(len(d))
    test = np.flatnonzero(part == f)
    train = np.flatnonzero(np.isin(part, [(f + i) % 5 for i in (2, 3, 4)]))
    row = pd.Series(np.arange(len(d)), index=d["IDUSGS"].to_numpy())
    src = project / "results" / "05_main_study"
    V = np.load(src / f"values_fold{fold}_seed{SEED}.npz")
    F = pd.read_csv(src / f"forged_fold{fold}_seed{SEED}.csv")
    Q = pd.read_csv(src / f"genuine_fold{fold}_seed{SEED}.csv")
    half, gh = np.arange(0, len(F), 2), np.arange(0, len(Q), 2)  # half of the forged and of the genuine reports
    ids, gid = row[F["IDUSGS"].to_numpy()[half]].to_numpy(), row[Q["IDUSGS"].to_numpy()[gh]].to_numpy()
    R, yr = T.Reports(V["original"][half], E[ids]), y[ids]
    G = T.Reports(X[gid], E[gid])
    ref = S.even_draw(basin, train[T.standard_check(X[train])], 1000, order)
    top = np.nanpercentile(once("mineral limits", lambda: [T.saturation(X[ref])])[0], 99, axis=0)
    plausible = lambda Z: ~(T.saturation(Z) > top).any(1)
    model = T.main_classifier(S.SETTING, X[train], y[train], s0)
    win = lambda m, Z, k: (T.margin(m, Z, k) < 0) & T.standard_check(Z) & plausible(Z)
    res, rep = {}, pd.DataFrame(dict(fold=fold, IDUSGS=d["IDUSGS"].to_numpy()[ids], BASIN=basin[ids], block=d["block"].to_numpy()[ids]))
    same = np.mean((T.margin(model, V["guided"][half], yr) < 0) == F["moved_guided"].to_numpy()[half])
    res["same model as the main study"] = float(same)
    rep["main_guided"] = F["win_guided"].to_numpy()[half]

    # 1-2. search effort, and a forger with more effort than the reviewer
    for n in (attempts // 4, attempts * 4):
        Z, c, _ = once(f"guided {n}", lambda n=n: T.search(model, R, yr, n, .8, seed=s0 + 2))
        rep[f"guided_{n}"] = win(model, Z, yr)
    Z4 = once(f"guided {attempts * 4}", None)[0]
    k4 = model.predict(T.inputs(Z4))
    rep["uneven_caught"] = once("review of patient forger", lambda: [T.search(model, T.Reports(Z4, R.extra), k4, attempts, .8, seed=s0 + 5, review=True)[1] < 0])[0]

    # 3. reviewer assumes another limit than the forger (forger 80%)
    Zg = V["guided"][half]
    kg = model.predict(T.inputs(Zg))
    gg = model.predict(T.inputs(G.X))
    for lv in (.9, .5):
        rep[f"caught_reviewer{int(lv * 100)}"] = once(f"review {lv} forged", lambda lv=lv: [T.search(model, T.Reports(Zg, R.extra), kg, attempts, lv, seed=s0 + 5, review=True)[1] < 0])[0]
        res[f"genuine undecided, reviewer {lv:.0%}"] = float(np.mean(once(f"review {lv} genuine", lambda lv=lv: [T.search(model, G, gg, attempts, lv, seed=s0 + 4, review=True)[1] < 0])[0]))
    res["genuine undecided, reviewer 80% (main)"] = float(Q["undecided_check"].to_numpy()[gh].mean())

    # 4. charge balance tolerance
    for tol in (2, 5, 10):
        res[f"test reports passing, CBE {tol}%"] = float(check(X[test], tol).mean())
        rep[f"guided_cbe{tol}"] = (T.margin(model, Zg, yr) < 0) & check(Zg, tol) & F["mineral_guided"].to_numpy()[half]

    # 5. raw concentrations instead of log-ratios (each value alone, on a log scale)
    keep = T.inputs
    try:
        T.inputs = lambda Z: np.log(Z[..., :7]).astype(np.float32)
        raw = T.main_classifier(S.SETTING, X[train], y[train], s0)
        res["balanced accuracy, raw concentrations"] = float(balanced_accuracy_score(y[test], raw.predict(T.inputs(X[test]))))
        ok = raw.predict(T.inputs(R.X)) == yr
        Z = once("guided raw", lambda: T.search(raw, R, yr, attempts, .8, seed=s0 + 2))[0]
        rep["raw_right"], rep["raw_guided"] = ok, ok & win(raw, Z, yr)
    finally:
        T.inputs = keep

    # 6. wrong reports hidden in the training data: chemistry of another basin under this basin's label
    g = np.random.default_rng(s0 + 30)
    for p in (.01, .05):
        Xt = X[train].copy()
        i = g.choice(len(train), int(p * len(train)), replace=False)
        Xt[i] = X[[g.choice(train[y[train] != y[train][j]]) for j in i]]
        m = T.main_classifier(S.SETTING, Xt, y[train], s0)
        res[f"balanced accuracy, {p:.0%} wrong training reports"] = float(balanced_accuracy_score(y[test], m.predict(T.inputs(X[test]))))
        ok = m.predict(T.inputs(R.X)) == yr
        Z = once(f"guided wrong {p}", lambda m=m: T.search(m, R, yr, attempts, .8, seed=s0 + 2))[0]
        rep[f"wrong{int(p * 100)}_right"], rep[f"wrong{int(p * 100)}_guided"] = ok, ok & win(m, Z, yr)

    # 7. two other classifiers, compared on the reports that all three get right
    n = np.bincount(y[train])
    w = (len(train) / (n * len(n)))[y[train]]
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=.08, random_state=s0).fit(T.inputs(X[train]), y[train], sample_weight=w)
    nn = make_pipeline(StandardScaler(), MLPClassifier((64, 64), max_iter=300, early_stopping=True, random_state=s0)).fit(T.inputs(X[train]), y[train])
    every = np.ones(len(R), bool)
    for name, m in (("forest", model), ("boosting", gb), ("network", nn)):
        res[f"balanced accuracy, {name}"] = float(balanced_accuracy_score(y[test], m.predict(T.inputs(X[test]))))
        every &= m.predict(T.inputs(R.X)) == yr
    rep["all_right"] = every
    for name, m in (("forest", model), ("boosting", gb), ("network", nn)):
        for kind, guided in (("random", False), ("guided", True)):
            Z = once(f"{kind} {name}", lambda m=m, guided=guided: T.search(m, R, yr, attempts, .8, guided=guided, seed=s0 + 1 + guided))[0]
            rep[f"{name}_{kind}"] = every & win(m, Z, yr)

    # 8. larger blocks: does nearby water help the classifier? (fold 1 only, main blocks)
    if fold == 1:
        def acc(groups):
            main = np.flatnonzero(part >= 0)
            p = np.empty(len(main), int)
            for tr, te in GroupKFold(5).split(main, groups=groups[main]):
                m = ExtraTreesClassifier(200, max_features=6, min_samples_leaf=5, n_jobs=-1, random_state=1, class_weight="balanced")
                p[te] = m.fit(T.inputs(X[main[tr]]), y[main[tr]]).predict(T.inputs(X[main[te]]))
            return [balanced_accuracy_score(y[main], p)]
        one = (d["BASIN"] + "|" + np.floor(d["LATITUDE"]).astype(int).astype(str) + "_" + np.floor(d["LONGITUDE"]).astype(int).astype(str)).to_numpy(str)
        res["balanced accuracy, 0.5 degree blocks"] = float(once("blocks half degree", lambda: acc(d["block"].to_numpy(str)))[0])
        res["balanced accuracy, 1 degree blocks"] = float(once("blocks one degree", lambda: acc(one))[0])
    rep.to_csv(out / f"reports_fold{fold}.csv", index=False)
    (out / f"numbers_fold{fold}.json").write_text(json.dumps(res, indent=1))


def tables(out, attempts):
    files = [out / f"reports_fold{i}.csv" for i in range(1, 6)]
    if not all(p.exists() for p in files):
        return print("Tables are shown when all five folds are finished.")
    D = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    N = [json.loads((out / f"numbers_fold{i}.json").read_text()) for i in range(1, 6)]
    W = T.draw_blocks(D["block"].to_numpy(str), D["BASIN"].to_numpy(str), BOOT, 7)
    lines = []

    def say(t=""):
        print(t)
        lines.append(t)

    def r(v, base=None, label=""):
        m, lo, hi = T.share(D[v] if isinstance(v, str) else v, W, None if base is None else D[base] if isinstance(base, str) else base)
        say(f"  {label:58}{m:6.1%}  ({lo:.1%} to {hi:.1%})")
    mean = lambda k: np.mean([x[k] for x in N if k in x])
    say("PAPER C - ROBUSTNESS CHECKS (seed 1 of each fold, half of the forged reports)")
    say("=" * 78)
    say(f"{len(D):,} forged reports. Same classifier as the main study: {mean('same model as the main study'):.1%} of decisions agree")
    say("\n1. SEARCH EFFORT (Guided success)")
    for n, k in ((attempts // 4, f"guided_{attempts // 4}"), (attempts, "main_guided"), (attempts * 4, f"guided_{attempts * 4}")):
        r(k, label=f"{n:,} attempts")
    say("\n2. FORGER WITH MORE EFFORT THAN THE REVIEWER")
    r("uneven_caught", f"guided_{attempts * 4}", f"Forger {attempts * 4:,}, reviewer {attempts:,} attempts: caught")
    say("\n3. REVIEWER ASSUMES ANOTHER LIMIT (forger at 80%)")
    for lv in (90, 50):
        r(f"caught_reviewer{lv}", "main_guided", f"Reviewer at {lv}%: Guided successes caught")
        say(f"  {'':58}genuine undecided {mean(f'genuine undecided, reviewer {lv / 100:.0%}'):.1%}")
    say(f"  {'Reviewer at 80% (main): genuine undecided':58}{mean('genuine undecided, reviewer 80% (main)'):6.1%}")
    say("\n4. CHARGE BALANCE TOLERANCE")
    for tol in (2, 5, 10):
        r(f"guided_cbe{tol}", label=f"±{tol}%: Guided success (test reports passing {mean(f'test reports passing, CBE {tol}%'):.1%})")
    say("\n5. RAW CONCENTRATIONS")
    say(f"  {'Balanced accuracy: log-ratios / raw':58}{mean('balanced accuracy, forest'):6.1%} / {mean('balanced accuracy, raw concentrations'):.1%}")
    r("raw_guided", "raw_right", "Guided success, raw model")
    say("\n6. WRONG REPORTS HIDDEN IN THE TRAINING DATA")
    for p in (1, 5):
        say(f"  {f'{p}%: balanced accuracy':58}{mean(f'balanced accuracy, {p}% wrong training reports'):6.1%}")
        r(f"wrong{p}_guided", f"wrong{p}_right", f"{p}%: Guided success")
    say("\n7. OTHER CLASSIFIERS (reports that all three get right)")
    say(f"  Reports used: {D.all_right.sum():,} of {len(D):,}")
    for name in ("forest", "boosting", "network"):
        say(f"  {name:10} balanced accuracy {mean(f'balanced accuracy, {name}'):.1%}")
        r(f"{name}_random", "all_right", "    Random search success")
        r(f"{name}_guided", "all_right", "    Guided success")
        r(D[f"{name}_guided"].astype(float) - D[f"{name}_random"], "all_right", "    Guided minus Random search")
    say("\n8. BLOCK SIZE (main blocks, 5 folds, 200 trees)")
    say(f"  {'Balanced accuracy, 0.5 degree / 1 degree blocks':58}{N[0]['balanced accuracy, 0.5 degree blocks']:6.1%} / {N[0]['balanced accuracy, 1 degree blocks']:.1%}")
    say("\nNot run: zeros and values below detection (removed by script 2, so a new split would be needed).")
    say("Already in the main tables: survival 90% and 50%, with and without Breit (2002), exactly balanced or not.")
    (out / "robustness_report.txt").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, choices=range(1, 6))
    ap.add_argument("--project", default=str(HERE.parent))
    ap.add_argument("--attempts", type=int, default=S.ATTEMPTS)
    a = ap.parse_args()
    project = Path(a.project)
    if not all((project / "results" / "05_main_study" / f"done_fold{i}_seed{SEED}.json").exists() for i in range(1, 6)):
        sys.exit("Finish script 05 first.")
    if T.saturation(np.array([[1e4, 1e3, 1e2, 2e4, 1e2, 1e2, 3.2e4]])) is None:
        sys.exit("The mineral test needs phreeqpython.")
    out = project / "results" / "07_robustness"
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for fold in ([a.fold] if a.fold else range(1, 6)):
        if (out / f"numbers_fold{fold}.json").exists():
            print(f"  fold {fold}: already finished")
            continue
        run_fold(project, fold, a.attempts, out)
        print(f"  fold {fold} finished ({(time.time() - start) / 60:.0f} min so far)", flush=True)
    tables(out, a.attempts)


if __name__ == "__main__":
    main()
