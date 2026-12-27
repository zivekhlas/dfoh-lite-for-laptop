#!/usr/bin/env python3
"""PeeringDB features are built from each AS's NEIGHBOURS in merged_topology. Sampled real links are
in that graph; fake and newly seen links are not. Recompute with every scored link added to the graph,
then compare before/after. Needs db_new0728 and db_celer. Resumable; db is only read."""
import glob, os, shutil, subprocess, sys
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

ROOT = os.path.expanduser("~/BGP_Project")
DB, FIX = f"{ROOT}/db", f"{ROOT}/db_fix"
CORE = f"{ROOT}/repository/forged_origin_hijacks_detection-main/core"
POS, NEG = "sampling/positive/sampling_clusters", "sampling/negative/sampling"
days = sorted(os.path.basename(f)[:10] for f in glob.glob(f"{DB}/features/positive/peeringdb_clusters/2022-07-*"))
HOLD = "2022-07-28"


def links(fn):
    with open(fn) as f:
        return {tuple(sorted(map(int, l.split(",")[0].split()))) for l in f if l.strip()}


def graph(fn):
    with open(fn) as f:
        return {tuple(sorted(map(int, l.split()[:2]))) for l in f if l.strip() and l[0] != "#"}


def recompute(name, src, day):
    """PeeringDB features of src's sampled links, with those links added to src's graph."""
    w = f"{FIX}/{name}"
    if os.path.exists(f"{w}/ok"):
        return w
    for d in ("merged_topology", "peeringdb", POS, NEG, "features/positive", "features/negative"):
        os.makedirs(f"{w}/{d}", exist_ok=True)
    pos, neg = f"{src}/{POS}/{day}_positive.txt", f"{src}/{NEG}/{day}_negative.txt"
    shutil.copy(pos, f"{w}/{POS}/{day}_positive.txt")
    shutil.copy(neg, f"{w}/{NEG}/{day}_negative.txt")
    g = graph(f"{src}/merged_topology/{day}.txt")
    scored = links(pos) | (links(neg) if src == DB else set())
    print(f"[{name}] adding {len(scored - g)} links to the graph; running peeringdb", flush=True)
    with open(f"{w}/merged_topology/{day}.txt", "w") as f:
        f.writelines(f"{x} {y}\n" for x, y in sorted(g | scored))
    for s in glob.glob(f"{DB}/peeringdb/2022-07-01_*"):
        shutil.copy(s, f"{w}/peeringdb/{day}_" + os.path.basename(s)[11:])
    with open(f"{w}/peeringdb.log", "w") as lf:
        rc = subprocess.run([sys.executable, "orchestrator.py", "--date", day, "--db_dir", w, "--method",
                             "clusters", "--daily_sampling", "1", "--override", "1"],
                            cwd=f"{CORE}/peeringdb/main", stdout=lf, stderr=subprocess.STDOUT).returncode
    out = f"{w}/features/negative/peeringdb/{day}_negative.txt"
    if rc or not os.path.exists(out):
        print(open(f"{w}/peeringdb.log", errors="replace").read()[-2500:])
        sys.exit(f"FAILED: {name}")
    open(f"{w}/ok", "w").close()
    return w


def table(base, day, side, pdb):
    """aspath + topological from base, peeringdb from pdb."""
    merged = None
    for cat in ("aspath", "topological", "peeringdb"):
        root = pdb if cat == "peeringdb" else base
        sub = f"{cat}_clusters" if side == "positive" else cat
        df = pd.read_csv(f"{root}/features/{side}/{sub}/{day}_{side}.txt", sep=" ", index_col=False)
        df = df.drop_duplicates(["as1", "as2"])
        merged = df if merged is None else merged.merge(df, on=["as1", "as2"])
    return merged.fillna(1.0)


fixed = {d: recompute(d, DB, d) for d in days}
new_fix = recompute("new0728", f"{ROOT}/db_new0728", HOLD)
celer_fix = recompute("celer", f"{ROOT}/db_celer", "2022-08-17")

print("\n=== share of links already present in the feature graph ===")
for d in (days[0], HOLD):
    g = graph(f"{DB}/merged_topology/{d}.txt")
    for k, folder in (("positive", POS), ("negative", NEG)):
        s = links(f"{DB}/{folder}/{d}_{k}.txt")
        print(f"{d} sampled {'real' if k == 'positive' else 'fake'}: {len(s & g) / len(s):.0%}")


def evaluate(use_fix_train, use_fix_test):
    parts = []
    for d in days:
        if d >= HOLD:
            continue
        pdb = fixed[d] if use_fix_train else DB
        parts += [table(DB, d, "positive", pdb).assign(label=1), table(DB, d, "negative", pdb).assign(label=0)]
    train = pd.concat(parts, ignore_index=True)
    feats = [c for c in train.columns if c not in ("as1", "as2", "label")]
    clf = RandomForestClassifier(n_estimators=100, max_depth=12, max_features="log2",
                                 random_state=0, n_jobs=2).fit(train[feats], train.label)
    fake_col = list(clf.classes_).index(0)
    score = lambda t: clf.predict_proba(t[feats])[:, fake_col]
    hp = fixed[HOLD] if use_fix_test else DB
    pr, pf = score(table(DB, HOLD, "positive", hp)), score(table(DB, HOLD, "negative", hp))
    base_new = f"{ROOT}/db_new0728"
    pn = score(table(base_new, HOLD, "positive", new_fix if use_fix_test else base_new))
    base_c = f"{ROOT}/db_celer"
    ct = table(base_c, "2022-08-17", "positive", celer_fix if use_fix_test else base_c)
    pc = score(ct)
    attack = pc[((ct.as1 == 14618) & (ct.as2 == 209243)).to_numpy()]
    return {"TPR(fake)": (pf > .5).mean(), "FPR(old real)": (pr > .5).mean(),
            "AUC": roc_auc_score([1] * len(pf) + [0] * len(pr), list(pf) + list(pr)),
            "new 07-28 flagged": (pn > .5).mean(), "new 08-17 flagged": (pc > .5).mean(),
            "attack p_fake": float(attack[0]) if len(attack) else float("nan")}


res = pd.DataFrame({"before": evaluate(False, False), "only test fixed": evaluate(False, True),
                    "both fixed": evaluate(True, True)})
print("\n=== results ===")
print(res.round(3).to_string())
res.to_csv(f"{ROOT}/results/fix_graph.csv")
