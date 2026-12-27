#!/usr/bin/env python3
"""ablation.py -- DFOH-lite: feature-set ablation, feature importance, availability and drift.

Reads the repo's feature files from <db>/features/{positive,negative}/ and does, for whatever
days exist (1 day works too, with a weaker random-pair split):

  A. Ablation over ALL non-empty subsets of the feature categories (aspath, bidirectionality,
     peeringdb, topological): TPR / FPR / ROC-AUC / PR-AUC, time-ordered train/test split.
  B. Feature importance of the full model: impurity + permutation (per feature and per category).
  C. Availability: share of missing values per feature/day/label (NaN, and -1.0 for peeringdb).
  D. Stability: per-day distribution drift (KS vs first day), importance-rank stability across
     folds, and topology growth (nodes/edges/new edges per day) from merged_topology/.

Label convention (same as the repo): label 1 = existing/legit link, label 0 = fake link.
"Positive" for detection = label 0, so TPR = fake links detected, FPR = legit links flagged.

Usage:
    python3 ablation.py                       # defaults to ~/BGP_Project/db
    python3 ablation.py --mode rolling --seeds 3
Outputs go to ~/BGP_Project/results/ (csv files + summary.txt).
"""
import argparse
import itertools
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

warnings.filterwarnings("ignore")

CATS = ["aspath", "bidirectionality", "peeringdb", "topological"]
SENTINEL = {"peeringdb": -1.0}          # cosine distance of non-negative vectors is >= 0, so -1 = "no data"
KEYCOLS = ["as1", "as2", "label"]
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def table(df, **kw):
    return df.to_string(float_format=lambda x: f"{x:.3f}", **kw)


# ------------------------------------------------------------------ loading
def discover(db, method):
    avail = {}
    for c in CATS:
        pdir = db / "features" / "positive" / f"{c}_{method}"
        ndir = db / "features" / "negative" / c
        if not pdir.exists() or not ndir.exists():
            continue
        dp = {f.name[:10] for f in pdir.glob("*_positive.txt")}
        dn = {f.name[:10] for f in ndir.glob("*_negative.txt")}
        if dp & dn:
            avail[c] = sorted(dp & dn)
    return avail


def read_raw(db, method, cat, day):
    fp = db / "features" / "positive" / f"{cat}_{method}" / f"{day}_positive.txt"
    fn = db / "features" / "negative" / cat / f"{day}_negative.txt"
    pos = pd.read_csv(fp, sep=" ", index_col=False).drop_duplicates(subset=["as1", "as2"])
    neg = pd.read_csv(fn, sep=" ", index_col=False).drop_duplicates(subset=["as1", "as2"])
    pos["label"], neg["label"] = 1, 0
    return pd.concat([neg, pos], ignore_index=True)


def merge_day(frames, cats):
    X = None
    for c in cats:
        X = frames[c] if X is None else X.merge(frames[c], how="inner", on=KEYCOLS)
    return X


def parse_days(spec, days):
    if not spec:
        return days
    if ":" in spec:
        a, b = spec.split(":")
        return [d for d in days if a <= d <= b]
    want = set(spec.split(","))
    return [d for d in days if d in want]


# ------------------------------------------------------------------ splits
def make_folds(days, mode, train_frac, gap, min_train):
    n = len(days)
    folds = []
    if n >= 2 + gap:
        if mode == "rolling":
            for t in range(min_train, n - gap):
                folds.append((days[:t], [days[t + gap]], f"roll_{days[t + gap]}"))
        else:
            n_tr = max(1, min(int(round(train_frac * n)), n - gap - 1))
            folds.append((days[:n_tr], days[n_tr + gap:], "single"))
    return folds


def split_fold(df, fold, seed=0):
    """Returns (train_df, test_df, n_removed_from_test, note)."""
    if fold == "random":
        gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
        tr, te = next(gss.split(df, groups=df["pair"]))
        return df.iloc[tr], df.iloc[te], 0, "random split grouped by AS pair (only 1 usable day)"
    tr_days, te_days, name = fold
    tr, te = df[df.day.isin(tr_days)], df[df.day.isin(te_days)]
    keep = ~te.pair.isin(set(tr.pair))
    return tr, te[keep], int((~keep).sum()), f"train {tr_days[0]}..{tr_days[-1]} ({len(tr_days)} d), test {te_days[0]}..{te_days[-1]} ({len(te_days)} d)"


# ------------------------------------------------------------------ models
def new_rf(seed, w, jobs):
    # same hyper-parameters as core/inference/main/ml.py (no inner 90/10 split here)
    return RandomForestClassifier(n_estimators=100, max_depth=12, max_features="log2",
                                  min_samples_split=2, class_weight={0: w, 1: 1},
                                  random_state=seed, n_jobs=jobs)


def p_fake(clf, X):
    return clf.predict_proba(X)[:, list(clf.classes_).index(0)]


def metrics(y, p0):
    y0 = (y.values == 0)
    pred0 = p0 >= 0.5
    return dict(tpr=pred0[y0].mean(), fpr=pred0[~y0].mean(),
                auc=roc_auc_score(y0, p0), ap=average_precision_score(y0, p0))


def perm_drop(clf, X, y0, cols, rng, n_rep, base):
    d = []
    for _ in range(n_rep):
        Xp = X.copy()
        Xp[cols] = X[cols].values[rng.permutation(len(X))]
        d.append(base - roc_auc_score(y0, p_fake(clf, Xp)))
    return float(np.mean(d)), float(np.std(d))


# ------------------------------------------------------------------ side analyses
def availability(raw, days, cats, colmap):
    rows = []
    for d in days:
        for c in cats:
            f = raw[d][c]
            for col in colmap[c]:
                for lab, g in f.groupby("label"):
                    v = g[col]
                    rows.append(dict(day=d, cat=c, feature=col, label=int(lab), n=len(v),
                                     nan_rate=float(v.isna().mean()),
                                     sentinel_rate=float((v == SENTINEL[c]).mean()) if c in SENTINEL else 0.0))
    a = pd.DataFrame(rows)
    a["missing_rate"] = a.nan_rate + a.sentinel_rate
    return a


def drift(df, days, feats, colcat):
    rows = []
    base = df[df.day == days[0]]
    for d in days[1:]:
        cur = df[df.day == d]
        for lab in (0, 1):
            b, c = base[base.label == lab], cur[cur.label == lab]
            if len(b) < 5 or len(c) < 5:
                continue
            for f in feats:
                rows.append(dict(day=d, label=lab, feature=f, cat=colcat[f],
                                 ks=ks_2samp(b[f], c[f]).statistic))
    return pd.DataFrame(rows)


def topo_growth(db, days):
    rows, prev = [], None
    for d in days:
        fn = db / "merged_topology" / f"{d}.txt"
        if not fn.exists():
            continue
        t = pd.read_csv(fn, sep=" ", header=None, usecols=[0, 1], dtype=str, on_bad_lines="skip")
        t = t[pd.to_numeric(t[0], errors="coerce").notna() & pd.to_numeric(t[1], errors="coerce").notna()]
        edges = {(a, b) if a < b else (b, a) for a, b in zip(t[0], t[1])}
        nodes = {x for e in edges for x in e}
        rows.append(dict(day=d, nodes=len(nodes), edges=len(edges),
                         edges_added=len(edges - prev) if prev is not None else np.nan,
                         edges_removed=len(prev - edges) if prev is not None else np.nan))
        prev = edges
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def main():
    home = Path.home()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=str(home / "BGP_Project" / "db"))
    ap.add_argument("--method", default="clusters")
    ap.add_argument("--out", default=str(home / "BGP_Project" / "results"))
    ap.add_argument("--cats", default=None, help="comma list; default = every category found")
    ap.add_argument("--days", default=None, help="comma list or START:END")
    ap.add_argument("--mode", choices=["single", "rolling"], default="single")
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--gap", type=int, default=1, help="number of sampled days skipped between train and test")
    ap.add_argument("--min-train", type=int, default=1, help="rolling: first fold trains on this many days")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--fpr-weight", type=float, default=1.0)
    ap.add_argument("--nan-fill", type=float, default=1.0, help="repo behaviour: fillna(1.0)")
    ap.add_argument("--perm-repeats", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()

    db, out = Path(a.db).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log("ablation.py", time.strftime("%Y-%m-%d %H:%M:%S"), "| db:", db)

    # ---- discover
    avail = discover(db, a.method)
    if not avail:
        log("No feature files found under", db / "features")
        return
    for c, d in avail.items():
        log(f"  category {c}: {len(d)} days ({d[0]}..{d[-1]})")
    cats = a.cats.split(",") if a.cats else [c for c in CATS if c in avail]
    cats = [c for c in cats if c in avail]
    missing_cats = [c for c in CATS if c not in cats]
    if missing_cats:
        log(f"  NOT used (no files or not requested): {missing_cats}")
    days = sorted(set.intersection(*[set(avail[c]) for c in cats]))
    days = parse_days(a.days, days)
    if len(days) < max(len(v) for v in avail.values()):
        short = [c for c in cats if len(avail[c]) < max(len(v) for v in avail.values())]
        log(f"  note: using only the {len(days)} days that exist for ALL used categories; "
            f"to keep more days, leave out the short one(s) with e.g. --cats "
            f"{','.join(c for c in cats if c not in short)}  (short: {short})")
    if not days:
        log("No common days across categories.")
        return
    log(f"categories: {cats} | days used: {len(days)} ({days[0]}..{days[-1]})")

    # ---- load
    raw = {d: {c: read_raw(db, a.method, c, d) for c in cats} for d in days}
    colmap = {c: [x for x in raw[days[0]][c].columns if x not in KEYCOLS] for c in cats}
    colcat = {f: c for c, fs in colmap.items() for f in fs}
    feats = [f for c in cats for f in colmap[c]]
    parts = []
    for d in days:
        m = merge_day(raw[d], cats)
        m["day"] = d
        parts.append(m)
    df = pd.concat(parts, ignore_index=True)
    df[feats] = df[feats].fillna(a.nan_fill)
    df["as1"], df["as2"] = df["as1"].astype("int64"), df["as2"].astype("int64")
    lo, hi = np.minimum(df.as1, df.as2), np.maximum(df.as1, df.as2)
    df["pair"] = lo.astype(str) + "-" + hi.astype(str)
    log(f"rows after merging categories: {len(df)} (fake={int((df.label == 0).sum())}, legit={int((df.label == 1).sum())}); "
        f"features={len(feats)}")

    # ---- C/D: availability, drift, topology growth
    av = availability(raw, days, cats, colmap)
    av.to_csv(out / "availability.csv", index=False)
    log("\n== C. AVAILABILITY: mean missing rate per category and label (NaN + sentinel) ==")
    piv = av.groupby(["cat", "label"]).missing_rate.mean().unstack()
    piv.columns = ["fake(0)", "legit(1)"][:len(piv.columns)] if len(piv.columns) == 2 else piv.columns
    log(table(piv))
    worst = av.groupby(["cat", "feature", "label"]).missing_rate.mean().sort_values(ascending=False).head(6)
    log("most-missing features:\n" + worst.to_string(float_format=lambda x: f"{x:.3f}"))
    if len(days) > 1:
        log("missing rate per day (legit links only):")
        log(table(av[av.label == 1].groupby(["day", "cat"]).missing_rate.mean().unstack()))

    log("\n== D. STABILITY ==")
    if len(days) > 1:
        dr = drift(df, days, feats, colcat)
        dr.to_csv(out / "drift.csv", index=False)
        log("mean KS distance vs first day, per category (0 = same distribution):")
        log(table(dr.groupby(["day", "cat"]).ks.mean().unstack()))
    else:
        log("drift: needs >= 2 days (skipped)")
    tg = topo_growth(db, sorted(avail[cats[0]]))
    if len(tg):
        tg.to_csv(out / "topology_growth.csv", index=False)
        log("topology growth (merged_topology):")
        log(table(tg, index=False))
    else:
        log("topology growth: no merged_topology files found")

    # ---- folds
    folds = make_folds(days, a.mode, a.train_frac, a.gap, a.min_train)
    if not folds:
        log(f"\nOnly {len(days)} usable day(s): falling back to a random split grouped by AS pair. "
            "This is optimistic (no time ordering) - get more days for the real experiment.")
        folds = ["random"]
    log(f"\nfolds: {len(folds)} (mode={a.mode})")

    subsets = [s for k in range(1, len(cats) + 1) for s in itertools.combinations(cats, k)]
    rows, imp_rows = [], []
    res = None
    for fi, fold in enumerate(folds):
        tr, te, removed, note = split_fold(df, fold, seed=fi)
        log(f"fold {fi}: {note}; train={len(tr)} test={len(te)} (removed {removed} test rows whose AS pair is in train)")
        if tr.label.nunique() < 2 or te.label.nunique() < 2 or len(te) < 20:
            log("  skipped: need both classes in train and test (and >= 20 test rows)")
            continue
        for sub in subsets:
            cols = [f for c in sub for f in colmap[c]]
            for s in range(a.seeds):
                clf = new_rf(s, a.fpr_weight, a.jobs).fit(tr[cols], tr.label)
                m = metrics(te.label, p_fake(clf, te[cols]))
                rows.append(dict(fold=fi, subset="+".join(sub), n_cats=len(sub), seed=s,
                                 n_train=len(tr), n_test=len(te), **m))
        # importance for the full model
        rng = np.random.default_rng(0)
        imp_acc = np.zeros(len(feats))
        clf0 = None
        for s in range(a.seeds):
            clf = new_rf(s, a.fpr_weight, a.jobs).fit(tr[feats], tr.label)
            imp_acc += clf.feature_importances_ / a.seeds
            clf0 = clf if s == 0 else clf0
        y0 = (te.label.values == 0)
        base = roc_auc_score(y0, p_fake(clf0, te[feats]))
        for f, imp in zip(feats, imp_acc):
            mean, std = perm_drop(clf0, te[feats], y0, [f], rng, a.perm_repeats, base)
            imp_rows.append(dict(fold=fi, level="feature", name=f, cat=colcat[f], impurity=imp,
                                 perm_auc_drop=mean, perm_std=std))
        for c in cats:
            mean, std = perm_drop(clf0, te[feats], y0, colmap[c], rng, a.perm_repeats, base)
            imp_rows.append(dict(fold=fi, level="category", name=c, cat=c, impurity=float(sum(
                imp for f, imp in zip(feats, imp_acc) if colcat[f] == c)), perm_auc_drop=mean, perm_std=std))

    if not rows:
        log("No fold could be evaluated.")
    else:
        res = pd.DataFrame(rows)
        res.to_csv(out / "ablation_results.csv", index=False)
        agg = res.groupby("subset").agg(n_cats=("n_cats", "first"), TPR=("tpr", "mean"), FPR=("fpr", "mean"),
                                        AUC=("auc", "mean"), AUC_std=("auc", "std"), PR_AUC=("ap", "mean"))
        agg = agg.sort_values(["n_cats", "AUC"], ascending=[False, False])
        log("\n== A. ABLATION (mean over folds and seeds; fake links = positive class) ==")
        log(table(agg))
        full = "+".join(cats)
        if len(cats) > 1 and full in agg.index:
            log(f"\nleave-one-out (AUC of full set minus AUC without the category; bigger = more useful):")
            for c in cats:
                rest = "+".join([x for x in cats if x != c])
                if rest in agg.index:
                    log(f"  without {c:17s}: dAUC = {agg.loc[full, 'AUC'] - agg.loc[rest, 'AUC']:+.3f}   "
                        f"dTPR = {agg.loc[full, 'TPR'] - agg.loc[rest, 'TPR']:+.3f}   "
                        f"dFPR = {agg.loc[full, 'FPR'] - agg.loc[rest, 'FPR']:+.3f}")
            log("single-category AUC: " + ", ".join(f"{c}={agg.loc[c, 'AUC']:.3f}" for c in cats if c in agg.index))

    if imp_rows:
        imp = pd.DataFrame(imp_rows)
        imp.to_csv(out / "importance.csv", index=False)
        log("\n== B. IMPORTANCE of the full model (permutation = AUC drop on the test set) ==")
        ci = imp[imp.level == "category"].groupby("name")[["impurity", "perm_auc_drop", "perm_std"]].mean()
        log("per category:\n" + table(ci.sort_values("perm_auc_drop", ascending=False)))
        fi_ = imp[imp.level == "feature"].groupby(["cat", "name"])[["impurity", "perm_auc_drop"]].mean()
        log("per feature (top 12 by permutation):\n" +
            table(fi_.sort_values("perm_auc_drop", ascending=False).head(12)))
        nf = imp.fold.nunique()
        if nf > 1:
            pf = imp[imp.level == "feature"].pivot_table(index="name", columns="fold", values="perm_auc_drop")
            cors = [spearmanr(pf[i], pf[j])[0] for i, j in zip(pf.columns[:-1], pf.columns[1:])]
            log(f"importance-rank stability across consecutive folds (Spearman): mean={np.nanmean(cors):.3f}")
            if res is not None:
                ts = res.groupby("fold").auc.mean()
                log("AUC per fold (time order):\n" + table(ts.to_frame("AUC")))

    log(f"\nfiles written to {out}  ({time.time() - t0:.0f}s)")
    (out / "summary.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
