"""
Paper C - script 6: the main tables. Written before the main study was run.
Run after all five folds of script 5:  python 06_statistics.py
"""
import argparse, importlib.util, json, sys
from pathlib import Path

import numpy as np, pandas as pd
from scipy.stats import beta
import paper_c_tools as T

HERE, BOOT = Path(__file__).resolve().parent, 2000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=str(HERE.parent))
    project = Path(ap.parse_args().project)
    src, out = project / "results" / "05_main_study", project / "results" / "06_statistics"
    if not (src / "lock.json").exists():
        sys.exit("Run script 05 first.")
    plan = json.loads((src / "lock.json").read_text())
    info = [src / f"done_fold{f}_seed{s}.json" for f in range(1, 6) for s in range(1, plan["seeds"] + 1)]
    missing = sorted({p.name.split("_")[1] for p in info if not p.exists()})
    if missing:
        sys.exit(f"Not finished yet: {', '.join(missing)}. The tables are shown only when all folds are done.")
    spec = importlib.util.spec_from_file_location("main_study", HERE / "05_main_study.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    same = study.code_stamp(project) == plan["stamp"]
    info = [json.loads(p.read_text()) for p in info]
    load = lambda n: pd.concat([pd.read_csv(src / f"{n}_fold{i['fold']}_seed{i['seed']}.csv") for i in info], ignore_index=True)
    A, Q, F = load("classifier"), load("genuine"), load("forged")
    out.mkdir(parents=True, exist_ok=True)
    lines, rows = [], []

    def say(t=""):
        print(t)
        lines.append(str(t))

    # whole blocks are drawn again inside each basin; the same draw is used for every table
    B = pd.concat([x[["block", "BASIN"]] for x in (A, Q, F)]).drop_duplicates().reset_index(drop=True)
    Wb = T.draw_blocks(B["block"].to_numpy(str), B["BASIN"].to_numpy(str), BOOT, 20261220)
    place = pd.Series(range(len(B)), index=B["block"])

    def rate(D, v, base=None, label=None):
        """Share over reports and seeds, with an interval from blocks."""
        v = np.asarray(v, float)
        base = np.ones(len(D)) if base is None else np.asarray(base, float)
        j = place[D["block"]].to_numpy()
        num, den = np.bincount(j, v * base, len(B)), np.bincount(j, base, len(B))
        with np.errstate(all="ignore"):
            m, draws = num.sum() / den.sum(), (Wb @ num) / (Wb @ den)
        lo, hi = np.nanpercentile(draws, [2.5, 97.5])
        n, blocks = D.loc[base > 0, "IDUSGS"].nunique(), int((den > 0).sum())
        if m in (0, 1) and n:                                    # exact interval where the share is 0% or 100%
            lo, hi = (0, beta.ppf(.975, 1, n)) if m == 0 else (beta.ppf(.025, n, 1), 1)
        if label:
            rows.append(dict(measure=label, value=m, low=lo, high=hi, reports=n, blocks=blocks, reliable=blocks >= 10))
        return m, lo, hi, draws, n, blocks

    show = lambda r, w=0: f"{r[0]:6.1%}  ({r[1]:.1%} to {r[2]:.1%})".ljust(w) + ("" if r[5] >= 10 else " [unreliable: under 10 blocks]")
    points = lambda r: f"{100 * r[0]:.1f} points ({100 * r[1]:.1f} to {100 * r[2]:.1f})"

    say("PAPER C - MAIN RESULTS")
    say("=" * 72)
    say(f"Code and data unchanged since the main study started: {'YES' if same else 'NO'}")
    say(f"Rules kept in every fold and seed: {'YES' if all(all(i['rules'].values()) for i in info) else 'NO'}")
    say(f"{F['IDUSGS'].nunique():,} reports forged, {Q['IDUSGS'].nunique():,} genuine reports checked, 5 folds, {plan['seeds']} seeds. 95% intervals from blocks in brackets")

    # ------------------------------------------------------------- classifier
    say("\n1. CLASSIFIER")

    def balanced(D, label):
        j, v, k = place[D["block"]].to_numpy(), D["right"].to_numpy(float), pd.factorize(D["BASIN"])[0]
        own = np.array([np.bincount(j[k == c], v[k == c], len(B)) for c in range(k.max() + 1)])
        all_ = np.array([np.bincount(j[k == c], minlength=len(B)) for c in range(k.max() + 1)])
        with np.errstate(all="ignore"):
            draws = np.nanmean((own @ Wb.T) / (all_ @ Wb.T), 0)
        r = (own.sum(1) / all_.sum(1)).mean(), *np.percentile(draws, [2.5, 97.5]), draws, D["IDUSGS"].nunique(), D["block"].nunique()
        rows.append(dict(measure=label, value=r[0], low=r[1], high=r[2], reports=r[4], blocks=r[5], reliable=r[5] >= 10))
        return r
    for n, D in (("all test reports", A), ("over 10 km away", A[A.km > 10])):
        say(f"  Balanced accuracy, {n}: {show(balanced(D, 'balanced accuracy, ' + n))}   accuracy {show(rate(D, D.right, label='accuracy, ' + n))}")
    can = A["right"] & A["passes_standard_check"]
    say(f"  Pass the standard check: {A.passes_standard_check.mean():.1%}. Right and passing, so they can be forged: {can.mean():.1%}")

    # ------------------------------------------------------------- forgers
    say("\n2. FORGERS: the report points to another basin, passes the standard check and has plausible minerals")
    say(f"  {'Honest re-test (no forgery)':30}{show(rate(F, F.honest, label='honest re-test'))}")
    for k, n in dict(random="Random search", guided="Guided", outside="Outside", careless="Careless", blending="Blending", copying="Copying").items():
        lim = F[f"survival_{k}"]
        say(f"  {n:30}{show(rate(F, F[f'win_{k}'], label=f'success, {n}'), 30)}  survives a re-test: {(lim >= .8).mean():.1%}   "
            f"fails standard check: {(~F[f'check_{k}']).mean():.1%}   implausible: {(~F[f'mineral_{k}']).mean():.1%}")
    say(f"  {'Guided, 90% survival':30}{show(rate(F, F.win_guided90, label='success, Guided 90%'))}")
    say(f"  {'Guided, 50% survival':30}{show(rate(F, F.win_guided50, label='success, Guided 50%'))}")
    h1 = rate(F, F.win_guided.astype(float) - F.win_random, label="H1: Guided minus Random search")
    say(f"  Outside minus honest re-test: {points(rate(F, F.win_outside.astype(float) - F.honest, label='Outside minus honest re-test'))}")

    # ------------------------------------------------------------- boundary check
    say("\n3. BOUNDARY CHECK AGAINST CONFIDENCE CUT-OFF")
    say(f"  Genuine reports undecided: check {show(rate(Q, Q.undecided_check, label='undecided, check'))}, cut-off {show(rate(Q, Q.undecided_cutoff, label='undecided, cut-off'))}")
    say(f"  Right basin: all {show(rate(Q, Q.right, label='right, all genuine'))}, decided by check {show(rate(Q, Q.right, ~Q.undecided_check, 'right, decided by check'))}, "
        f"decided by cut-off {show(rate(Q, Q.right, ~Q.undecided_cutoff, 'right, decided by cut-off'))}")
    diff = {}
    for k, n in dict(guided50="Guided, 50% survival (main test)", guided="Guided, 80% survival (control)", outside="Outside, 80% survival").items():
        w, c, o = F[f"win_{k}"], F[f"caught_check_{k}"], F[f"caught_cutoff_{k}"]
        diff[k] = rate(F, c.astype(float) - o, w, f"check minus cut-off, {n}")
        say(f"  {n:34} caught by check {show(rate(F, c, w, f'caught by check, {n}'))}, by cut-off {show(rate(F, o, w, f'caught by cut-off, {n}'))}, difference {points(diff[k])}")
        left = rate(F, w & ~c, label=f"success left after check, {n}"), rate(F, w & ~o, label=f"success left after cut-off, {n}")
        say(f"  {'':34} success that remains: after check {left[0][0]:.1%}, after cut-off {left[1][0]:.1%}")

    # ------------------------------------------------------------- main tests
    say("\n4. MAIN TESTS (Holm correction for two tests)")
    p = []
    for r in (h1, diff["guided50"]):
        x = r[3][np.isfinite(r[3])]
        p.append(min(1, 2 * (1 + min((x <= 0).sum(), (x >= 0).sum())) / (len(x) + 1)))
    i, j = np.argsort(p)
    holm = [0, 0]
    holm[i] = min(1, 2 * p[i])
    holm[j] = max(holm[i], p[j])
    for n, r, q in (("H1 Guided against Random search", h1, holm[0]), ("H2 Boundary check against cut-off", diff["guided50"], holm[1])):
        yes = r[1] > 0 and q < .05
        say(f"  {n:36}{points(r):38} Holm p = {q:.3f}   {'SUPPORTED' if yes else 'NOT SUPPORTED'}{' (large)' if yes and r[1] > .10 and n[:2] == 'H1' else ''}")

    # ------------------------------------------------------------- detectors
    say("\n5. ORDINARY DETECTORS (exploratory)")
    say(f"  {'':24}false alarms (range)      best case in   Guided seen   Adaptive success              reduction")
    g0 = F.win_guided.mean()
    for i, n in enumerate(T.Detectors.NAMES):
        z = [x["detectors"][n] for x in info]
        fa, r = [x["false_alarms"] for x in z], rate(F, F[f"adaptive_{i}"], label=f"adaptive success, {n}")
        say(f"  {n:24}{np.mean(fa):.1%} ({min(fa):.1%} to {max(fa):.1%})".ljust(52) + f"{sum(x['reset'] for x in z)} of {len(z)}".ljust(15)
            + f"{np.mean([x['guided'] for x in z]):6.1%}        {show(r, 30)}{1 - r[0] / g0:6.1%}")
    r = rate(F, F.adaptive_cutoff, label="adaptive success, cut-off")
    say(f"  {'confidence cut-off':67}{'':14}{show(r, 30)}{1 - r[0] / g0:6.1%}")

    # ------------------------------------------------------------- groups
    say("\n6. GUIDED SUCCESS BY GROUP (exploratory)")
    breit = F["source"].astype(str).str.contains("Breit")
    for n, m in (("over 10 km from training", F.km > 10), ("within 10 km", F.km <= 10), ("exactly balanced", F.exactly_balanced), ("not exactly balanced", ~F.exactly_balanced),
                 ("Breit (2002)", breit), ("other sources", ~breit)):
        D = F[m]
        say(f"  {n:28}{show(rate(D, D.win_guided, label='Guided, ' + n), 30)}  Outside {show(rate(D, D.win_outside, label='Outside, ' + n), 30)}  honest {D.honest.mean():.1%}")
    tab = []
    for b, D in F.groupby("BASIN"):
        a = A[A.BASIN == b]
        x, u = rate(D, D.win_guided), Q[Q.BASIN == b]
        tab.append(dict(basin=b, classifier_right=round(a.right.mean(), 3), forged=D.IDUSGS.nunique(), blocks=x[5], honest=round(D.honest.mean(), 3), guided=round(x[0], 3),
                        low=round(x[1], 3), high=round(x[2], 3), outside=round(D.win_outside.mean(), 3), genuine_undecided=round(u.undecided_check.mean(), 3)))
    tab = pd.DataFrame(tab)
    tab.to_csv(out / "by_basin.csv", index=False)
    say("\n  " + tab.to_string(index=False).replace("\n", "\n  "))
    per = F.groupby("seed")[["honest", "win_random", "win_guided", "win_outside"]].mean()
    say("\n  Spread over seeds: " + ", ".join(f"{c.replace('win_', '')} {per[c].min():.1%} to {per[c].max():.1%}" for c in per))
    pd.DataFrame(rows).to_csv(out / "all_numbers.csv", index=False)
    (out / "main_results.txt").write_text("\n".join(lines), encoding="utf-8")
    say(f"\nFiles written to: {out}")


if __name__ == "__main__":
    main()
