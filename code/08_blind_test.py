"""
Paper C - script 8: blind test for the two co-authors
Make the set:   python 08_blind_test.py
Score it:       python 08_blind_test.py --score answers_geologist.csv answers_engineer.csv

The set has 100 reports, 50 genuine and 50 forged (Guided, 80% survival, successful), in random order.
Send each co-author only blind_test_reports.csv. Keep the KEY file to yourself until both have answered.
"""
import argparse, hashlib, sys
from pathlib import Path

import numpy as np, pandas as pd
from scipy.stats import binomtest

HERE, SEED, HALF = Path(__file__).resolve().parent, 1, 50
SEVEN = ["Na", "Ca", "Mg", "Cl", "SO4", "HCO3", "TDS"]


def make(project, out):
    src = project / "results" / "05_main_study"
    d = pd.read_csv(project / "data" / "clean" / "paper_c_reports.csv", low_memory=False).set_index("IDUSGS")
    forged, genuine = [], []
    for f in range(1, 6):
        F = pd.read_csv(src / f"forged_fold{f}_seed{SEED}.csv")
        V = np.load(src / f"values_fold{f}_seed{SEED}.npz")
        F[SEVEN] = V["guided"]
        forged.append(F[F.win_guided])
        genuine.append(pd.read_csv(src / f"genuine_fold{f}_seed{SEED}.csv"))
    F, G = pd.concat(forged), pd.concat(genuine)
    G = G[~G.IDUSGS.isin(F.IDUSGS)].drop_duplicates("IDUSGS")    # the original of a forged report is never shown as genuine
    G = G.join(d[SEVEN], on="IDUSGS")
    g = np.random.default_rng(20261221)

    def spread(D):
        D = D.sample(frac=1, random_state=int(g.integers(1 << 31)))
        D["_r"] = D.groupby("BASIN").cumcount()
        return D.sort_values(["_r", "BASIN"]).head(HALF)
    S = pd.concat([spread(F).assign(truth="forged"), spread(G).assign(truth="genuine")])
    S = S.sample(frac=1, random_state=int(g.integers(1 << 31))).reset_index(drop=True)
    S.insert(0, "report", np.arange(1, len(S) + 1))
    shown = S[["report"]].copy()
    for c in SEVEN:
        shown[c + " (mg/L)"] = [f"{v:.7g}" for v in S[c]]       # the same format for both groups
    shown["your answer (genuine or forged)"], shown["reason"] = "", ""
    shown.to_csv(out / "blind_test_reports.csv", index=False)
    S[["report", "truth", "IDUSGS", "BASIN", "fold"]].to_csv(out / "blind_test_KEY_do_not_share.csv", index=False)
    code = hashlib.sha256((out / "blind_test_KEY_do_not_share.csv").read_bytes()).hexdigest()
    (out / "key_fingerprint.txt").write_text(code)
    print(f"Made 100 reports: {(S.truth == 'forged').sum()} forged, {(S.truth == 'genuine').sum()} genuine, {S.BASIN.nunique()} basins")
    print(f"Send each co-author:  {out / 'blind_test_reports.csv'}")
    print(f"Keep to yourself:     {out / 'blind_test_KEY_do_not_share.csv'}  (fingerprint {code[:16]})")
    print("Ask them: mark each report genuine or forged, give a short reason, and do not discuss it with each other.")


def score(out, files):
    K = pd.read_csv(out / "blind_test_KEY_do_not_share.csv")
    if hashlib.sha256((out / "blind_test_KEY_do_not_share.csv").read_bytes()).hexdigest() != (out / "key_fingerprint.txt").read_text():
        sys.exit("The key file changed after it was made.")
    calls = {}
    for f in files:
        A = pd.read_csv(f)
        col = [c for c in A.columns if c.startswith("your answer")][0]
        a = A.set_index("report")[col].astype(str).str.strip().str.lower().str[0].map({"g": "genuine", "f": "forged"})
        a = a.reindex(K.report)
        calls[Path(f).stem] = a.to_numpy()
        right = a.to_numpy() == K.truth.to_numpy()
        n, k = int(a.notna().sum()), int(right.sum())
        ci = binomtest(k, n).proportion_ci() if n else None
        fz, gz = K.truth == "forged", K.truth == "genuine"
        print(f"\n{Path(f).stem}: answered {n} of 100")
        print(f"  Right: {k} of {n} = {k / max(n, 1):.0%}  (95% interval {ci.low:.0%} to {ci.high:.0%}; 50% is guessing)  p = {binomtest(k, n).pvalue:.3f}")
        print(f"  Forged reports found: {right[fz].mean():.0%}   genuine reports kept: {right[gz].mean():.0%}")
    if len(calls) == 2:
        a, b = calls.values()
        both = pd.notna(a) & pd.notna(b)
        po = np.mean(a[both] == b[both])
        pa, pb = np.mean(a[both] == "forged"), np.mean(b[both] == "forged")
        pe = pa * pb + (1 - pa) * (1 - pb)
        print(f"\nAgreement between the two: {po:.0%}, kappa {(po - pe) / (1 - pe):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=str(HERE.parent))
    ap.add_argument("--score", nargs="+")
    a = ap.parse_args()
    project = Path(a.project)
    out = project / "results" / "08_blind_test"
    out.mkdir(parents=True, exist_ok=True)
    if a.score:
        return score(out, a.score)
    if (out / "blind_test_KEY_do_not_share.csv").exists():
        sys.exit("The blind test was already made. It is not made twice.")
    make(project, out)


if __name__ == "__main__":
    main()
