"""
Paper C - script 4b: full rehearsal on the pilot blocks
Every later step is run once: classifier, forgers, boundary check, detectors, adaptive forger, mineral test.
These numbers test the rules. They are NOT results and do not go into the paper.

Needs scripts 2 and 4a and the file paper_c_tools.py. Finished steps are saved, so a stopped run continues.
Run:  python 04b_rehearsal.py
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

try:
    import numpy as np, pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    import paper_c_tools as T
except ImportError as e:
    sys.exit(f"Missing: {e.name}. Run:  python -m pip install numpy pandas scipy scikit-learn phreeqpython")

PROJECT = Path(__file__).resolve().parent.parent
SETTING = ("extratrees", 6, 5, "balanced")                       # chosen by script 4a inside the main blocks
REPORTS, ATTEMPTS, LEVEL, SEED, BOOT, SMALL = 400, 1000, .80, 1, 2000, 100
EXTRA = {"K": (39.098, 1), "Sr": (43.81, 1), "Ba": (68.664, 1), "CO3": (30.004, -1)}


def even_draw(basin, pool, n, rng):
    """About n reports, spread as evenly as possible over the basins."""
    left = {b: list(rng.permutation(pool[basin[pool] == b])) for b in np.unique(basin[pool])}
    out = []
    while len(out) < n and any(left.values()):
        for b in left:
            if left[b] and len(out) < n:
                out.append(left[b].pop())
    return np.sort(np.array(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=str(PROJECT))
    ap.add_argument("--reports", type=int, default=REPORTS)
    ap.add_argument("--attempts", type=int, default=ATTEMPTS)
    a = ap.parse_args()
    project, N = Path(a.project), a.attempts
    source, gate = project / "data" / "clean" / "paper_c_reports.csv", project / "results" / "04a_accuracy_gate" / "decision.json"
    if not source.exists() or not gate.exists():
        sys.exit("Run scripts 02 and 04a first.")
    if json.loads(gate.read_text())["classes"] != "single basins":
        sys.exit("This script expects the gate result 'single basins'. Send this message to Claude.")
    out = project / "results" / "04b_rehearsal"
    out.mkdir(parents=True, exist_ok=True)
    stamp = hashlib.sha256(source.read_bytes() + Path(T.__file__).read_bytes() + Path(__file__).read_bytes() + f"{a.reports} {N}".encode()).hexdigest()[:12]
    cache = out / f"steps_{stamp}"
    cache.mkdir(exist_ok=True)
    lines, start, spent = [], time.time(), {}

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))

    def once(name, work):
        f = cache / (name.replace(" ", "_") + ".npz")
        if not f.exists():
            t = time.time()
            r = work()
            tmp = f.with_suffix(".part.npz")
            np.savez(tmp, *[np.asarray(x) for x in r], took=time.time() - t)
            tmp.replace(f)
            print(f"  finished: {name} ({time.time() - t:.0f} s)", flush=True)
        with np.load(f) as z:
            spent[name] = float(z["took"])
            return [z[k] for k in z.files if k != "took"]

    d = pd.read_csv(source, low_memory=False)
    X = d[T.SEVEN].to_numpy(float)
    E = np.zeros((len(d), 2))
    for c, (w, s) in EXTRA.items():
        v = pd.to_numeric(d[c], errors="coerce").fillna(0).clip(lower=0).to_numpy() / w
        E += np.c_[s * v, v]
    y, names = pd.factorize(d["BASIN"], sort=True)
    basin, block, part = d["BASIN"].to_numpy(str), d["block"].to_numpy(str), d["part"].to_numpy()
    rng = np.random.default_rng(20261220)
    train, alarm, copy, pilot = [np.flatnonzero(np.isin(part, p)) for p in ([0, 1, 2], [3], [3, 4], [-1])]

    say("PAPER C - REHEARSAL ON PILOT BLOCKS (a test of the rules, not a result)")
    say("=" * 72)
    print("  training the two classifiers", flush=True)
    model = T.main_classifier(SETTING, X[train], y[train], SEED)
    other = T.main_classifier(SETTING, X[copy], y[copy], SEED + 100)

    # --------------------------------------------------------- which reports
    P = model.predict_proba(T.inputs(X[pilot]))
    guess, ok = P.argmax(1), T.standard_check(X[pilot])
    right = guess == y[pilot]
    can = pilot[right & ok]
    pick = even_draw(basin, can, a.reports, rng)                 # reports to forge
    plain = even_draw(basin, pilot, a.reports, rng)              # genuine reports, right or wrong
    R, G = T.Reports(X[pick], E[pick]), T.Reports(X[plain], E[plain])
    yr, gg = y[pick], model.predict(T.inputs(G.X))
    wr, wg = T.draw_blocks(block[pick], basin[pick], BOOT, 1), T.draw_blocks(block[plain], basin[plain], BOOT, 2)
    say(f"\n1. REPORTS\n  Classifier on {len(pilot):,} pilot reports: balanced accuracy {balanced_accuracy_score(y[pilot], guess):.1%}, accuracy {right.mean():.1%}")
    say(f"  Pass the standard check: {ok.mean():.1%}. Right and passing, so they can be forged: {len(can):,} ({len(can) / len(pilot):.1%})")
    n_can = pd.Series(basin[can]).value_counts().reindex(names, fill_value=0)
    say("  Can be forged, by basin: " + ", ".join(f"{b} {n}" for b, n in n_can.items()))
    say(f"  Used: {len(pick)} reports to forge, {len(plain)} genuine reports, from {len(np.unique(block[pick]))} and {len(np.unique(block[plain]))} blocks")

    # --------------------------------------------------------- forgers
    J = {}
    J["Random search"] = once("random search", lambda: T.search(model, R, yr, N, LEVEL, guided=False, seed=1))
    J["Guided"] = once("guided", lambda: T.search(model, R, yr, N, LEVEL, seed=2))
    Xo, co, ao = once("outside", lambda: T.search(other, R, yr, N, LEVEL, seed=3))
    J["Outside"] = [Xo, np.where(co < 5, T.margin(model, Xo, yr), 5), ao]
    moved = {k: v[1] < 0 for k, v in J.items()}
    g = np.random.default_rng(11)
    H = R.X.copy()
    H[:, :6] *= np.exp(g.normal(0, T.LAB * np.sqrt(2), (len(R), 6)))
    H[:, 6] += (H[:, :6] - R.X[:, :6]).sum(1)
    honest = model.predict(T.inputs(H)) != yr
    C = T.careless(R, g)
    B, mixed = T.blend(R, yr, X[train], y[train], LEVEL, g)
    D = X[[g.choice(train[y[train] != k]) for k in yr]]
    moved["Careless"], moved["Blending"], moved["Copying"] = [(model.predict(T.inputs(Z)) != yr) for Z in (C, B, D)]
    made = {"Random search": J["Random search"][0], "Guided": J["Guided"][0], "Outside": Xo, "Careless": C, "Blending": B, "Copying": D}

    # --------------------------------------------------------- minerals
    ref = even_draw(basin, pilot[ok], 1000, rng)
    sat = once("minerals", lambda: [T.saturation(X[ref])] + [T.saturation(Z) for Z in (R.X, *[made[k] for k in made])]
               if T.saturation(X[ref[:1]]) is not None else [np.zeros(0)])
    tested = sat[0].size > 0
    if tested:
        top = np.nanpercentile(sat[0], 99, axis=0)
        bad = {k: (sat[i + 2] > top).any(1) for i, k in enumerate(made)}
        bad0 = (sat[1] > top).any(1)
    else:
        (cache / "minerals.npz").unlink(missing_ok=True)
        bad = {k: np.zeros(len(R), bool) for k in made}
    win = {k: moved[k] & T.standard_check(made[k]) & ~bad[k] for k in made}

    say(f"\n2. FORGERS ({len(R)} reports, {N:,} attempts, at least {LEVEL:.0%} chance of surviving a re-test)")
    f = lambda t: f"{t[0]:6.1%}  ({t[1]:.1%} to {t[2]:.1%})"
    say(f"  {'':16}points to another basin, passes the checks   survives a re-test   fails standard check   implausible minerals")
    say(f"  {'Honest re-test':16}{f(T.share(honest, wr))}")
    for k, Z in made.items():
        s = T.survival(R.X, Z)
        say(f"  {k:16}{f(T.share(win[k], wr)):43}{np.mean(s >= LEVEL):8.1%}{(~T.standard_check(Z)).mean():22.1%}{(f'{bad[k].mean():.1%}' if tested else 'not run'):>22}")
    diff = win["Guided"].astype(float) - win["Random search"]
    t = T.share(diff, wr)
    say(f"  H1, Guided minus Random search: {100 * t[0]:.1f} points ({100 * t[1]:.1f} to {100 * t[2]:.1f})")
    if tested:
        say(f"  Mineral test: limits for halite, gypsum, anhydrite {np.round(top, 2).tolist()}. Originals above a limit: {bad0.mean():.1%}. Not computed: {np.isnan(sat[0]).any(1).mean():.1%}")
    say(f"  Attempts allowed after rounding and checks: Random {float(J['Random search'][2]):.1%}, Guided {float(J['Guided'][2]):.1%}")
    stuck = J["Guided"][1] >= 5
    say(f"  Reports with no allowed attempt: {stuck.mean():.1%}")

    # --------------------------------------------------------- boundary check
    def boundary(Z, extra, k, name, seed):
        return once(name, lambda: T.search(model, T.Reports(Z, extra), k, N, LEVEL, seed=seed, review=True))[1] < 0

    def gap(Z):
        Q = np.sort(model.predict_proba(T.inputs(Z)), 1)
        return Q[:, -1] - Q[:, -2]
    und = boundary(G.X, G.extra, gg, "boundary check on genuine", 4)
    k = int(und.sum())
    gg_gap = np.sort(gap(G.X))
    cut = gg_gap[k] if k < len(gg_gap) else 1.01                 # same share of genuine reports undecided
    say(f"\n3. BOUNDARY CHECK")
    say(f"  Genuine reports undecided: {f(T.share(und, wg))}   the confidence cut-off ({cut:.3f}) gives {np.mean(gap(G.X) < cut):.1%}")
    good = gg == y[plain]
    far = gap(G.X) >= cut
    say(f"  Accuracy on these reports: all {good.mean():.1%}, decided by the check {good[~und].mean() if (~und).any() else np.nan:.1%}, decided by the cut-off {good[far].mean() if far.any() else np.nan:.1%}")
    catches = {}
    for q, (n, s) in {"Guided": ("boundary check on guided", 5), "Outside": ("boundary check on outside", 6)}.items():
        Z = made[q]
        u = boundary(Z, R.extra, model.predict(T.inputs(Z)), n, s)
        c = gap(Z) < cut
        catches[q] = u
        if win[q].any():
            say(f"  Successful {q} reports caught: check {f(T.share(u, wr, win[q]))}, cut-off {f(T.share(c, wr, win[q]))}")
            t = T.share(u.astype(float) - c, wr, win[q])
            say(f"      {'H2, ' if q == 'Guided' else ''}check minus cut-off: {100 * t[0]:.1f} points ({100 * t[1]:.1f} to {100 * t[2]:.1f})")

    # --------------------------------------------------------- ordinary detectors
    print("  training the detectors", flush=True)
    det = T.Detectors(X[train], y[train], model, SEED)
    q = rng.permutation(train[T.standard_check(X[train])])[:12000]
    Q, half = T.Reports(X[q[:6000]], E[q[:6000]]), q[6000:]
    Z, fine = T.random_change(Q, LEVEL, g)
    Bq, mq = T.blend(Q.part(np.arange(2000)), y[q[:2000]], X[train], y[train], LEVEL, g)
    det.train(X[half], np.r_[Z[fine], T.careless(Q.part(np.arange(2000, 4000)), g), Bq[mq]], SEED)
    say("\n4. ORDINARY DETECTORS")
    say(f"  {'':22}false alarms   level reset   Careless   Blending   Copying    Guided   Adaptive success   reduction")
    base = win["Guided"].mean()
    for i, n in enumerate(T.Detectors.NAMES):
        level = np.quantile(det.score(n, X[alarm]), .99)
        s = det.score(n, X[pilot])
        rate, reset = (s > level).mean(), False
        if rate > .02:
            level, reset = np.quantile(s, .99), True
        spread = s.std()
        rings = lambda V, n=n, level=level, spread=spread: np.maximum(det.score(n, V) - level, 0) / spread
        Xa, ca, _ = once(f"adaptive against {n}", lambda: T.search(model, R, yr, N, LEVEL, alarm=rings, seed=7 + i))
        s2 = (T.saturation(Xa) > top).any(1) if tested else np.zeros(len(R), bool)
        wa = (ca < 0) & ~s2
        hit = [np.mean(det.score(n, made[m]) > level) for m in ("Careless", "Blending", "Copying", "Guided")]
        say(f"  {n:22}{rate:8.1%}{('yes, best case' if reset else 'no'):>18}" + "".join(f"{h:10.1%}" for h in hit) + f"{wa.mean():15.1%}{1 - wa.mean() / base if base else np.nan:15.1%}")
    rings = lambda V: np.maximum(cut - gap(V), 0)
    Xa, ca, _ = once("adaptive against cut-off", lambda: T.search(model, R, yr, N, LEVEL, alarm=rings, seed=12))
    s2 = (T.saturation(Xa) > top).any(1) if tested else np.zeros(len(R), bool)
    wa = (ca < 0) & ~s2
    say(f"  {'confidence cut-off':22}{'':66}{wa.mean():15.1%}{1 - wa.mean() / base if base else np.nan:15.1%}")

    # --------------------------------------------------------- trace test
    xg, xr = J["Guided"][0][~stuck], R.part(np.flatnonzero(~stuck))
    look = lambda V: np.c_[T.digits(V), np.abs(T.charge(V)), np.abs(T.charge(V, xr.extra)), V[:, 6] / V[:, :6].sum(1)]
    Z, lab, grp = np.r_[look(xr.X), look(xg)], np.r_[np.zeros(len(xg)), np.ones(len(xg))], np.tile(np.arange(len(xg)), 2)
    auc = []
    for cols in (slice(0, 7), slice(0, 10)):
        p = cross_val_predict(HistGradientBoostingClassifier(max_iter=100, random_state=1), Z[:, cols], lab, groups=grp, cv=GroupKFold(5), method="predict_proba")[:, 1]
        auc.append(roc_auc_score(lab, p))
    trace = .45 <= auc[0] <= .55
    say(f"\n5. TRACE TEST\n  Digits only: AUC {auc[0]:.3f}. Digits, balance and TDS ratio: AUC {auc[1]:.3f} (0.50 means no trace)")

    # --------------------------------------------------------- effort and limit
    few = np.sort(rng.permutation(len(R))[:SMALL])
    r, yf = R.part(few), yr[few]
    say(f"\n6. SEARCH EFFORT AND LIMIT ({len(few)} reports, basin changed)")
    e = {}
    for m in (N // 4, N, N * 4):
        e[m] = once(f"effort {m}", lambda: T.search(model, r, yf, m, LEVEL, seed=20))[1] < 0
        say(f"  {m:>6,} attempts: {e[m].mean():.0%}")
    for lv in (.90, .50):
        say(f"  survival at least {lv:.0%}: {(once(f'limit {lv}', lambda: T.search(model, r, yf, N, lv, seed=21))[1] < 0).mean():.0%}")

    # --------------------------------------------------------- verdict
    live = ~stuck
    Zg = J["Guided"][0]
    tests = {"Every forged report keeps the survival limit": (T.survival(R.X, Zg)[live] >= LEVEL).all(),
             "Every forged report passes the standard check": T.standard_check(Zg)[live].all(),
             "Every forged report keeps its number of digits": (T.digits(Zg)[live] == R.k[live]).all(),
             "No trace of the forging code (digits)": trace,
             "The mineral test ran": tested,
             "At least 100 reports can be forged": len(can) >= 100,
             "Some genuine reports are decided and some are not": 0 < und.mean() < 1,
             f"Search effort is enough ({N * 4:,} attempts add under 5 points)": e[N * 4].mean() - e[N].mean() < .05}
    say("\n7. CHECKS")
    for n, v in tests.items():
        say(f"  {'PASS' if v else 'FAIL'}  {n}")
    say(f"\nComputing time of all steps: {sum(spent.values()) / 60:.0f} min. This run: {(time.time() - start) / 60:.0f} min")
    pd.DataFrame(dict(IDUSGS=d["IDUSGS"].to_numpy()[pick], basin=basin[pick], block=block[pick], honest=honest, stuck=stuck,
                      **{k.replace(" ", "_"): v for k, v in win.items()}, guided_undecided=catches["Guided"])).to_csv(out / "by_report.csv", index=False)
    say(f"Files written to: {out}")
    (out / "rehearsal_report.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
