"""
Paper C - script 9: extra checks asked for by the internal review (28 December 2026)
Written after the main results were known. Every result is exploratory. The main study is not changed.

  1 rates weighted by the real number of reports in each basin      5 forger aimed at a nearby basin
  2 other laboratory errors and other re-test rules                 6 how far away the new basin is
  3 forger who knows the reviewer's check (all three checks)        7 simple check: chance that random laboratory error moves the basin
  4 outside forger trained on the same public data                  8 USGS quality criteria, and the published model settings

Uses seed 1 of each fold. Needs scripts 5 and 6. Finished steps are saved, so a stopped run continues.
Run:  python 09_review_checks.py            (all five folds, then the tables)
      python 09_review_checks.py --fold 2   (one fold only)
"""
import argparse, importlib.util, json, sys, time
from pathlib import Path

try:
    import numpy as np, pandas as pd
    from scipy.spatial import cKDTree
    from sklearn.metrics import balanced_accuracy_score
    import paper_c_tools as T
except ImportError as e:
    sys.exit(f"Missing: {e.name}. Run:  python -m pip install numpy pandas scipy scikit-learn phreeqpython")

HERE, SEED, BOOT, CANDIDATES, DRAWS = Path(__file__).resolve().parent, 1, 2000, 20, 200
CASES = {"e30": (.20, .03), "e45": (.20, .045), "e63": (.20, .063),      # re-test rule, laboratory error. Main study: 0.20 and 0.054
         "r10": (.10, .027), "r15": (.15, .0405), "r30": (.30, .081)}    # stricter or looser rule, error in the same proportion
NEAR = 250                                                       # km: a basin this close to the sample is a believable origin
spec = importlib.util.spec_from_file_location("main_study", HERE / "05_main_study.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def evolve(model, R, cost, attempts, level, seed, keep=0, people=20, batch=200):
    """The guided search of the main study with another goal. cost(P, i): lower is better, below 0 is a success.
    keep: also return that many successful attempts of each report, half the best and half drawn at random."""
    best, low, pool = np.empty((len(R), 7)), np.empty(len(R)), np.full((len(R), keep, 7), np.nan)
    for a in range(0, len(R), batch):
        i = np.arange(a, min(a + batch, len(R)))
        r, g, n, row, seen = R.part(i), np.random.default_rng([seed, a]), len(i), np.arange(len(i)), []

        def score(d):
            X, ok = T.forge(r, d, level)
            Z = np.where(ok[..., None], X, r.X[:, None, :])
            P = model.predict_proba(T.inputs(Z.reshape(-1, 7)))
            c = np.where(ok, cost(P, np.repeat(i, d.shape[1])).reshape(ok.shape), 5.0)
            if keep:
                seen.append((X, c))
            return X, c
        d = g.uniform(-T.STEP, T.STEP, (n, people, 5))
        X, c = score(d)
        for _ in range(attempts // people - 1):
            p, q = g.integers(0, people, (2, n, people))
            top = d[row, c.argmin(1)][:, None]
            v = d + .6 * (top - d) + .6 * (d[row[:, None], p] - d[row[:, None], q])
            v = np.clip(np.where(g.random(v.shape) < .9, v, d), -T.STEP, T.STEP)
            X2, c2 = score(v)
            t = c2 < c
            d, X, c = np.where(t[..., None], v, d), np.where(t[..., None], X2, X), np.where(t, c2, c)
        j = c.argmin(1)
        best[i], low[i] = np.where((c[row, j] >= 5)[:, None], r.X, X[row, j]), c[row, j]
        if keep:
            A, C = np.concatenate([x for x, _ in seen], 1), np.concatenate([x for _, x in seen], 1)
            for k in range(n):
                w = np.flatnonzero(C[k] < 0)
                w = w[np.argsort(C[k, w], kind="stable")]
                rest = w[keep // 2:]
                w = np.r_[w[:keep // 2], g.permutation(rest)[:keep - keep // 2]]
                pool[i[k], :len(w)] = A[k, w]
    return best, low, pool


def top_two(P):
    s = np.sort(P, 1)
    return s[:, -1] - s[:, -2]


def run_fold(project, fold, attempts, out):
    f, s0 = fold - 1, 1000 * fold + 100 * SEED
    cache = out / f"steps_fold{fold}"
    cache.mkdir(parents=True, exist_ok=True)

    def once(name, work):
        p = cache / f"{name.replace(' ', '_')}.npz"
        if not p.exists():
            t0, r = time.time(), work()
            tmp = p.with_suffix(".part.npz")
            np.savez(tmp, *[np.asarray(x) for x in r])
            tmp.replace(p)
            print(f"  fold {fold}: {name} ({time.time() - t0:.0f} s)", flush=True)
        with np.load(p) as z:
            return [z[k] for k in z.files]

    d = pd.read_csv(project / "data" / "clean" / "paper_c_reports.csv", low_memory=False)
    X, E = d[T.SEVEN].to_numpy(float), np.zeros((len(d), 2))
    for c, (w, sg) in S.EXTRA.items():
        v = pd.to_numeric(d[c], errors="coerce").fillna(0).clip(lower=0).to_numpy() / w
        E += np.c_[sg * v, v]
    y, names = pd.factorize(d["BASIN"], sort=True)
    basin, part = d["BASIN"].to_numpy(str), d["part"].to_numpy()
    order = np.random.default_rng(20261220).permutation(len(d))
    test, train = np.flatnonzero(part == f), np.flatnonzero(np.isin(part, [(f + i) % 5 for i in (2, 3, 4)]))
    row = pd.Series(np.arange(len(d)), index=d["IDUSGS"].to_numpy())
    src = project / "results" / "05_main_study"
    V = np.load(src / f"values_fold{fold}_seed{SEED}.npz")
    F, Q = pd.read_csv(src / f"forged_fold{fold}_seed{SEED}.csv"), pd.read_csv(src / f"genuine_fold{fold}_seed{SEED}.csv")
    cut = json.loads((src / f"done_fold{fold}_seed{SEED}.json").read_text())["cut_off"]
    all_ids, gen_ids = row[F["IDUSGS"].to_numpy()].to_numpy(), row[Q["IDUSGS"].to_numpy()].to_numpy()
    half, gh = np.arange(len(F)), np.arange(len(Q))
    ids, gid = all_ids[half], gen_ids[gh]
    R, yr, G = T.Reports(V["original"][half], E[ids]), y[ids], T.Reports(X[gid], E[gid])
    model = T.main_classifier(S.SETTING, X[train], y[train], s0)
    says = lambda Z, m=model: m.predict(T.inputs(Z))
    if np.mean((says(V["guided"]) != y[all_ids]) == F["moved_guided"].to_numpy()) < .999:
        sys.exit("The classifier of the main study could not be rebuilt. Send this message to Claude.")
    ref = S.even_draw(basin, train[T.standard_check(X[train])], 1000, order)
    top = np.nanpercentile(once("mineral limits", lambda: [T.saturation(X[ref])])[0], 99, axis=0)
    good = lambda Z: T.standard_check(Z) & ~(T.saturation(Z) > top).any(1)
    rep, res = pd.DataFrame(dict(fold=fold, IDUSGS=d["IDUSGS"].to_numpy()[ids], BASIN=basin[ids], block=d["block"].to_numpy()[ids])), {}
    rep["main_guided"], rep["main_guided50"] = F["win_guided"].to_numpy()[half], F["win_guided50"].to_numpy()[half]
    rep["main_left_check"] = rep["main_guided50"] & ~F["caught_check_guided50"].to_numpy()[half]
    rep["main_left_cutoff"] = rep["main_guided50"] & ~F["caught_cutoff_guided50"].to_numpy()[half]
    rep["main_outside"], rep["main_honest"] = F["win_outside"].to_numpy()[half], F["honest"].to_numpy()[half]

    # 2. other laboratory errors and re-test rules; the 80% chance stays the same
    keep = T.LAB, T.LIMIT
    try:
        for n, (rule, e) in CASES.items():
            T.LAB, T.LIMIT = e, np.log((1 + rule / 2) / (1 - rule / 2))
            Z = once(f"guided {n}", lambda: T.search(model, R, yr, attempts, .8, seed=s0 + 2))[0]
            rep[f"guided_{n}"] = (says(Z) != yr) & good(Z)
            H = R.X.copy()
            H[:, :6] *= np.exp(np.random.default_rng(s0 + 30).normal(0, e * np.sqrt(2), (len(R), 6)))
            H[:, 6] += (H[:, :6] - R.X[:, :6]).sum(1)
            rep[f"honest_{n}"] = says(H) != yr
            u = once(f"genuine {n}", lambda: [T.search(model, G, says(G.X), attempts, .8, seed=s0 + 4, review=True)[1] < 0])[0]
            res[f"genuine undecided, {n}"] = float(u.mean())
    finally:
        T.LAB, T.LIMIT = keep

    # simple check: chance that random laboratory error alone moves the basin
    def chance(Z, seed):
        g, k, n = np.random.default_rng(seed), says(Z), np.zeros(len(Z))
        for _ in range(DRAWS // 20):                             # 20 draws at a time, to save time
            H = np.repeat(Z, 20, 0)
            old = H[:, :6].sum(1)
            H[:, :6] *= np.exp(g.normal(0, T.LAB * np.sqrt(2), (len(H), 6)))
            H[:, 6] = np.maximum(H[:, 6] + H[:, :6].sum(1) - old, H[:, :6].max(1))
            n += (says(H) != np.repeat(k, 20)).reshape(len(Z), 20).sum(1)
        return n / DRAWS
    Gx = X[gen_ids]
    q = once("chance genuine", lambda: [chance(Gx, s0 + 70)])[0]
    tie = lambda Z: 1e-6 * (1 - top_two(model.predict_proba(T.inputs(Z))))
    s = np.sort(q + tie(Gx))[::-1]
    level = s[int(Q["undecided_check"].sum()) - 1]               # the same number of genuine reports is undecided

    # 3. forger at the 50% limit who knows the defence. He looks for points far from every boundary, tries the
    #    reviewer's own check on up to 20 of them, and submits the first that passes. The reviewer uses other random numbers.
    def away(P, i):
        g = top_two(P)
        return np.where(P.argmax(1) == yr[i], g, -g)
    Z0, c, pool = once("informed candidates", lambda: evolve(model, R, away, attempts, .5, s0 + 40, keep=CANDIDATES))

    def choose():
        sent, open_ = Z0.copy(), np.ones(len(R), bool)
        for k in range(CANDIDATES):
            i = np.flatnonzero(open_ & np.isfinite(pool[:, k]).all(1))
            if not len(i):
                continue
            z = pool[i, k]
            ok = T.search(model, T.Reports(z, R.extra[i]), says(z), attempts, .8, seed=s0 + 50 + k, review=True)[1] >= 0
            sent[i[ok]], open_[i[ok]] = z[ok], False
        return [sent]
    sent = once("informed choice", choose)[0]
    win = (says(sent) != yr) & good(sent)
    caught = once("review of informed forger", lambda: [T.search(model, T.Reports(sent, R.extra), says(sent), attempts, .8, seed=s0 + 90, review=True)[1] < 0])[0]
    rep["informed_win"], rep["informed_caught"], rep["informed_left"] = win, caught, win & ~caught

    def choose_simple():
        sent, low = Z0.copy(), np.full(len(R), np.inf)
        for k in range(CANDIDATES):
            i = np.flatnonzero((low >= level) & np.isfinite(pool[:, k]).all(1))
            if not len(i):
                continue
            z = pool[i, k]
            v = chance(z, s0 + 110 + k) + tie(z)
            w = v < low[i]
            sent[i[w]], low[i[w]] = z[w], v[w]
        return [sent]
    sent = once("informed choice simple", choose_simple)[0]
    win = (says(sent) != yr) & good(sent)
    caught = once("simple check of informed forger", lambda: [chance(sent, s0 + 190)])[0] + tie(sent) >= level
    rep["informed_simple_win"], rep["informed_simple_caught"], rep["informed_simple_left"] = win, caught, win & ~caught
    rings = lambda Z: np.maximum(cut - top_two(model.predict_proba(T.inputs(Z))), 0)
    Z, c = once("informed against cut-off", lambda: T.search(model, R, yr, attempts, .5, alarm=rings, seed=s0 + 20))[:2]
    rep["cutoff_left"] = (c < 0) & good(Z)

    # 4. outside forger whose copy is trained on the same public reports as the real classifier
    twin = T.main_classifier(S.SETTING, X[train], y[train], s0 + 77)
    Z = once("outside same data", lambda: T.search(twin, R, yr, attempts, .8, seed=s0 + 3))[0]
    rep["twin"] = (says(Z) != yr) & good(Z)

    # 5-6. distance from the original sample to the nearest report of the new basin
    t = np.radians(d[["LATITUDE", "LONGITUDE"]].to_numpy(float))
    xyz = np.c_[np.cos(t[:, 0]) * np.cos(t[:, 1]), np.cos(t[:, 0]) * np.sin(t[:, 1]), np.sin(t[:, 0])]
    km = np.stack([2 * 6371 * np.arcsin(np.clip(cKDTree(xyz[y == k]).query(xyz[all_ids])[0] / 2, 0, 1)) for k in range(len(names))], 1)
    own = km.copy()
    own[np.arange(len(all_ids)), y[all_ids]] = np.inf
    goal = own.argmin(1)[half]

    def aim(P, i):
        t_, P = P[np.arange(len(P)), goal[i]].copy(), P.copy()
        P[np.arange(len(P)), goal[i]] = -1
        return P.max(1) - t_
    Z = once("aimed at nearest basin", lambda: evolve(model, R, aim, attempts, .8, s0 + 60))[0]
    rep["aimed"] = (says(Z) == goal) & good(Z)
    close = own[half] <= NEAR

    def believable(P, i):
        return np.where(close[i], -1, P).max(1) - np.where(close[i], P, -1).max(1)
    Z = once("aimed at any nearby basin", lambda: evolve(model, R, believable, attempts, .8, s0 + 61))[0]
    rep["near_exists"], rep["aimed_near"] = close.any(1), close[np.arange(len(R)), says(Z)] & good(Z)
    new = says(V["guided"])
    far = pd.DataFrame(dict(fold=fold, BASIN=basin[all_ids], block=d["block"].to_numpy()[all_ids], win=F["win_guided"], new_basin=names[new],
                            km=km[np.arange(len(new)), new], nearest=new == own.argmin(1)))
    far.to_csv(out / f"destinations_fold{fold}.csv", index=False)

    # 7. the simple check on genuine and forged reports
    gen = Q[["fold", "BASIN", "block", "right", "undecided_check", "undecided_cutoff"]].copy()
    gen["chance"], gen["undecided_chance"] = q, q + tie(Gx) >= level
    gen.to_csv(out / f"genuine_fold{fold}.csv", index=False)
    C = F[["fold", "BASIN", "block"] + [f"{a}_{b}" for b in ("guided50", "guided", "outside") for a in ("win", "caught_check", "caught_cutoff")]].copy()
    for j, k in enumerate(("guided50", "guided", "outside")):
        C[f"caught_chance_{k}"] = once(f"chance {k}", lambda k=k, j=j: [chance(V[k], s0 + 71 + j)])[0] + tie(V[k]) >= level
    C.to_csv(out / f"forged_fold{fold}.csv", index=False)

    # 8. USGS quality criteria (Hitchon and Brulotte, 1994). pH is not in the cleaned file
    num = {c: pd.to_numeric(d[c], errors="coerce").fillna(0).to_numpy() for c in ("K", "Mg", "Ca", "Cl", "Na")}
    bad = (num["Mg"] > num["Ca"]) | (num["K"] > num["Cl"]) | (num["K"] > 5 * num["Na"]) | (d["cbe_all"].abs().to_numpy() > 15)
    tr = train[~bad[train]]
    clean = T.main_classifier(S.SETTING, X[tr], y[tr], s0)
    te = test[~bad[test]]
    res["balanced accuracy, all"] = float(balanced_accuracy_score(y[test], says(X[test])))
    res["balanced accuracy, culled test"] = float(balanced_accuracy_score(y[te], says(X[te])))
    res["balanced accuracy, culled train and test"] = float(balanced_accuracy_score(y[te], says(X[te], clean)))
    rep["clean_base"] = ~bad[ids] & (says(R.X, clean) == yr)
    Z = once("guided culled", lambda: T.search(clean, R, yr, attempts, .8, seed=s0 + 2))[0]
    rep["clean_guided"] = rep["clean_base"] & (says(Z, clean) != yr) & good(Z)

    # the settings published by Shelton et al.: seven values as reported, one report per leaf, no class weights
    kept = T.inputs
    try:
        T.inputs = lambda Z: np.log(Z[..., :7]).astype(np.float32)
        published = T.main_classifier(("extratrees", 6, 1, "none"), X[train], y[train], s0)
        res["balanced accuracy, published settings"] = float(balanced_accuracy_score(y[test], published.predict(T.inputs(X[test]))))
        res["accuracy, published settings"] = float((published.predict(T.inputs(X[test])) == y[test]).mean())
        base = published.predict(T.inputs(R.X)) == yr
        Z = once("guided published settings", lambda: T.search(published, R, yr, attempts, .8, seed=s0 + 2))[0]
        rep["published_base"], rep["published_guided"] = base, base & (published.predict(T.inputs(Z)) != yr) & good(Z)
    finally:
        T.inputs = kept
    rep.to_csv(out / f"reports_fold{fold}.csv", index=False)
    (out / f"numbers_fold{fold}.json").write_text(json.dumps(res, indent=1))


def weighted(project, say):
    """Main rates with each basin counted by its real share, and p-values from more bootstrap samples."""
    src = project / "results" / "05_main_study"
    load = lambda n: pd.concat([pd.read_csv(src / f"{n}_fold{i}_seed{s}.csv") for i in range(1, 6) for s in range(1, 6)], ignore_index=True)
    A, Q, F = load("classifier"), load("genuine"), load("forged")
    can = (A["right"] & A["passes_standard_check"]).groupby(A["BASIN"]).sum()
    B = pd.concat([x[["block", "BASIN"]] for x in (A, Q, F)]).drop_duplicates().reset_index(drop=True)
    place, W = pd.Series(range(len(B)), index=B["block"]), T.draw_blocks(B["block"].to_numpy(str), B["BASIN"].to_numpy(str), BOOT, 20261220)

    def rate(D, share, v, base=None):
        w = (share / D.groupby("BASIN").size()).reindex(D["BASIN"]).to_numpy(float)
        b = w * (1 if base is None else np.asarray(base, float))
        j, v = place[D["block"]].to_numpy(), np.asarray(v, float)
        num, den = np.bincount(j, v * b, len(B)), np.bincount(j, b, len(B))
        return num.sum() / den.sum(), *np.nanpercentile((W @ num) / (W @ den), [2.5, 97.5])
    say("\n1. RATES WEIGHTED BY THE REAL NUMBER OF REPORTS (the main study counts every basin about equally)")
    real, size = can.astype(float), A.groupby("BASIN").size().astype(float)
    show = lambda n, r: say(f"  {n:58}{r[0]:6.1%}  ({r[1]:.1%} to {r[2]:.1%})")
    for n, v in (("Honest re-test", F.honest), ("Random search", F.win_random), ("Guided", F.win_guided), ("Guided, 90% limit", F.win_guided90),
                 ("Guided, 50% limit", F.win_guided50), ("Outside", F.win_outside), ("Careless", F.win_careless), ("Blending", F.win_blending), ("Copying", F.win_copying)):
        show(n, rate(F, real, v))
    show("Genuine undecided, boundary check", rate(Q, size, Q.undecided_check))
    show("Genuine undecided, cut-off", rate(Q, size, Q.undecided_cutoff))
    show("Genuine right, decided by check", rate(Q, size, Q.right, ~Q.undecided_check))
    show("Genuine right, decided by cut-off", rate(Q, size, Q.right, ~Q.undecided_cutoff))
    for k in ("guided50", "guided", "outside"):
        show(f"{k}: caught by check", rate(F, real, F[f"caught_check_{k}"], F[f"win_{k}"]))
        show(f"{k}: caught by cut-off", rate(F, real, F[f"caught_cutoff_{k}"], F[f"win_{k}"]))
    say("\n   Main tests with 100,000 bootstrap samples")
    j = place[F["block"]].to_numpy()
    H = []
    for v, b in ((F.win_guided.astype(float) - F.win_random, np.ones(len(F))), (F.caught_check_guided50.astype(float) - F.caught_cutoff_guided50, F.win_guided50.astype(float))):
        H.append((np.bincount(j, v * b, len(B)), np.bincount(j, b, len(B))))
    low, high = np.zeros(2), np.zeros(2)
    for i in range(20):
        w = T.draw_blocks(B["block"].to_numpy(str), B["BASIN"].to_numpy(str), 5000, 1000 + i)
        for k, (num, den) in enumerate(H):
            x = (w @ num) / (w @ den)
            low[k], high[k] = low[k] + (x <= 0).sum(), high[k] + (x >= 0).sum()
    p = [min(1, 2 * (1 + min(a, b)) / 100001) for a, b in zip(low, high)]
    say(f"  H1 p = {p[0]:.5f}, H2 p = {p[1]:.5f}; after Holm {min(1, 2 * min(p)):.5f} and {max(min(1, 2 * min(p)), max(p)):.5f}. Smallest possible after Holm: 0.00004")


def tables(project, out):
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(t)
    say("PAPER C - CHECKS ASKED FOR BY THE INTERNAL REVIEW (exploratory, seed 1 of each fold)")
    say("=" * 86)
    weighted(project, say)
    get = lambda n: pd.concat([pd.read_csv(out / f"{n}_fold{i}.csv") for i in range(1, 6)], ignore_index=True)
    D, N = get("reports"), [json.loads((out / f"numbers_fold{i}.json").read_text()) for i in range(1, 6)]
    mean = lambda k: np.mean([x[k] for x in N])
    weight = lambda D: T.draw_blocks(D["block"].to_numpy(str), D["BASIN"].to_numpy(str), BOOT, 7)

    def table(D):
        W = weight(D)

        def r(label, v, base=None):
            m, lo, hi = T.share(D[v] if isinstance(v, str) else v, W, None if base is None else D[base] if isinstance(base, str) else base)
            say(f"  {label:58}{m:6.1%}  ({lo:.1%} to {hi:.1%})")
        return r
    r = table(D)
    say(f"\n2. LABORATORY ERROR AND RE-TEST RULE ({len(D):,} forged reports; the 80% chance stays the same)")
    rows = [("rule 20%, error 0.054 (main)", "main_guided", "main_honest", None)] + [(f"rule {q:.0%}, error {e}", f"guided_{n}", f"honest_{n}", n) for n, (q, e) in CASES.items()]
    for lab, a, b, n in rows:
        r(f"{lab}: guided", a)
        r(f"{lab}: honest re-test", b)
        say(f"  {f'{lab}: genuine undecided':58}{get('genuine').undecided_check.mean() if n is None else mean(f'genuine undecided, {n}'):6.1%}")
    say("\n3. FORGER AT THE 50% LIMIT WHO KNOWS THE DEFENCE")
    r("Unaware forger: success before any check", "main_guided50")
    r("Unaware forger: success left after boundary check", "main_left_check")
    r("Unaware forger: success left after cut-off", "main_left_cutoff")
    r("Knows the boundary check: success before the check", "informed_win")
    r("Knows the boundary check: caught", "informed_caught", "informed_win")
    r("Knows the boundary check: success left", "informed_left")
    r("Knows the simple check: success before the check", "informed_simple_win")
    r("Knows the simple check: caught", "informed_simple_caught", "informed_simple_win")
    r("Knows the simple check: success left", "informed_simple_left")
    r("Knows the cut-off: success left", "cutoff_left")
    r("Difference, cut-off minus boundary check", D.cutoff_left.astype(float) - D.informed_left)
    r("Difference, simple check minus boundary check", D.informed_simple_left.astype(float) - D.informed_left)
    say("\n4. OUTSIDE FORGER")
    r("Copy trained on other blocks (main study)", "main_outside")
    r("Copy trained on the same public reports", "twin")
    r("Guided, with access to the classifier", "main_guided")
    say("\n5. FORGER AIMED AT A NEARBY BASIN")
    r("Success, the nearest other basin", "aimed")
    r(f"Reports with another basin within {NEAR} km", "near_exists")
    r(f"Success, any other basin within {NEAR} km", "aimed_near")
    r("Same, among reports that have such a basin", "aimed_near", "near_exists")
    M = get("destinations")
    w = M[M.win]
    say(f"\n6. WHERE THE GUIDED FORGERIES POINT ({len(w):,} successful of {len(M):,})")
    r = table(M)
    say(f"  Distance to the nearest report of the new basin: middle value {w.km.median():.0f} km, middle half {w.km.quantile(.25):.0f} to {w.km.quantile(.75):.0f} km")
    r("Successful and pointing to the nearest other basin", M.win & M.nearest)
    for k in (100, 250, 500):
        r(f"Successful and new basin within {k} km", M.win & (M.km <= k))
    say("\n7. SIMPLE CHECK: chance that random laboratory error moves the basin")
    G, C = get("genuine"), get("forged")
    r = table(G)
    for n, c in (("boundary check", "undecided_check"), ("cut-off", "undecided_cutoff"), ("simple check", "undecided_chance")):
        r(f"Genuine undecided, {n}", c)
        r(f"Genuine right among decided, {n}", "right", ~G[c])
    for k in (.05, .2):
        r(f"Genuine reports with a chance above {k:.0%}", G.chance > k)
    say(f"  {'Genuine reports: mean chance':58}{G.chance.mean():6.1%}")
    r = table(C)
    for k in ("guided50", "guided", "outside"):
        for n, c in (("boundary check", "check"), ("cut-off", "cutoff"), ("simple check", "chance")):
            r(f"{k}: caught by {n}", f"caught_{c}_{k}", f"win_{k}")
    d = pd.read_csv(project / "data" / "clean" / "paper_c_reports.csv", low_memory=False)
    n = {c: pd.to_numeric(d[c], errors="coerce").fillna(0) for c in ("K", "Mg", "Ca", "Cl", "Na")}
    crit = {"Mg above Ca": n["Mg"] > n["Ca"], "K above Cl": n["K"] > n["Cl"], "K above 5 x Na": n["K"] > 5 * n["Na"], "charge balance beyond 15%": d["cbe_all"].abs() > 15}
    say("\n8. USGS QUALITY CRITERIA (pH not included)")
    for k, v in crit.items():
        say(f"  {k:58}{v.sum():6,} of {len(d):,} ({v.mean():.1%})")
    v = np.any(list(crit.values()), 0)
    say(f"  {'Any criterion':58}{v.sum():6,} ({v.mean():.1%})")
    for k in ("all", "culled test", "culled train and test"):
        say(f"  {f'Balanced accuracy, {k} (mean of folds)':58}{mean(f'balanced accuracy, {k}'):6.1%}")
    r = table(D)
    r("Guided success, all culled", "clean_guided", "clean_base")
    say(f"  {'Published settings: balanced accuracy / accuracy':58}{mean('balanced accuracy, published settings'):6.1%} / {mean('accuracy, published settings'):.1%}")
    r("Published settings: guided success", "published_guided", "published_base")
    (out / "review_checks_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nFiles written to: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=str(HERE.parent))
    ap.add_argument("--fold", type=int, choices=range(1, 6))
    ap.add_argument("--attempts", type=int, default=S.ATTEMPTS)
    a = ap.parse_args()
    project, start = Path(a.project), time.time()
    if T.saturation(np.array([[1e4, 1e3, 1e2, 2e4, 1e2, 1e2, 3.2e4]])) is None:
        sys.exit("The mineral test needs phreeqpython.")
    out = project / "results" / "09_review_checks"
    out.mkdir(parents=True, exist_ok=True)
    for fold in ([a.fold] if a.fold else range(1, 6)):
        if (out / f"numbers_fold{fold}.json").exists():
            print(f"  fold {fold}: already finished")
            continue
        run_fold(project, fold, a.attempts, out)
        print(f"  fold {fold} finished ({(time.time() - start) / 60:.0f} min so far)", flush=True)
    if all((out / f"numbers_fold{i}.json").exists() for i in range(1, 6)):
        tables(project, out)
    else:
        print("Tables are shown when all five folds are finished.")


if __name__ == "__main__":
    main()
