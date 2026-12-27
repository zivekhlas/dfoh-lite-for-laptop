#!/usr/bin/env python3
"""Score the Celer Bridge hijack link (2022-08-17) with a model trained on July only.
Works in ~/BGP_Project/db_celer; the July db is only read. Re-run to resume."""
import glob, os, random, shutil, subprocess, sys
from datetime import datetime, timedelta
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = os.path.expanduser("~/BGP_Project")
sys.path.insert(0, ROOT)
from run_days import fetch, clean, log          # same download and cleaning rules

DB, W, CORE = f"{ROOT}/db", f"{ROOT}/db_celer", f"{ROOT}/repository/forged_origin_hijacks_detection-main/core"
DAY, N_OTHER = "2022-08-17", 500
CATS = ["peeringdb", "aspath", "topological"]   # bidirectionality would use future data
# observed by our VP 203.119.104.1 at 19:40 UTC (see celer.log)
ATTACK_PATH = [4608, 4826, 1299, 209243, 14618]
TARGETS = {(14618, 209243): "forged link (Amazon - attacker)", (1299, 209243): "attacker - AS1299"}

for d in ("merged_topology", "paths", "cone", "peeringdb", "aspath_models_clusters", "features/positive",
          "features/negative", "sampling/positive/sampling_clusters", "sampling/negative/sampling", "logs"):
    os.makedirs(f"{W}/{d}", exist_ok=True)


def key(x, y):
    return (min(x, y), max(x, y))


# 1. history = everything seen in July plus the 1 August RIB (all before the attack)
history = set()
for fn in (f"{DB}/merged_topology/2022-07-28.txt", f"{DB}/topology/2022-08-01_ribs.txt"):
    with open(fn) as f:
        for line in f:
            p = line.split()
            if len(p) >= 2 and not line.startswith("#"):
                history.add(key(int(p[0]), int(p[1])))
for t in TARGETS:
    log("target", t, "already in history!" if t in history else "is new")
with open(f"{W}/merged_topology/{DAY}.txt", "w") as f:
    f.writelines(f"{x} {y}\n" for x, y in sorted(history))

# 2. inputs the repo scripts expect (July snapshots reused)
shutil.copy(f"{DB}/paths/2022-08-01_paths.txt", f"{W}/paths/2022-08-01_paths.txt")
shutil.copy(f"{DB}/cone/2022-07-01.txt", f"{W}/cone/2022-08-01.txt")
for src in glob.glob(f"{DB}/peeringdb/2022-07-01_*"):
    shutil.copy(src, f"{W}/peeringdb/{DAY}_" + os.path.basename(src)[11:])
for src in glob.glob(f"{DB}/aspath_models_clusters/2022-07-28_model_*.pkl"):
    shutil.copy(src, f"{W}/aspath_models_clusters/{DAY}_" + os.path.basename(src)[11:])

# 3. candidates: the two target links plus other links first seen on the attack day
pos = f"{W}/sampling/positive/sampling_clusters/{DAY}_positive.txt"
if not os.path.exists(pos):
    import pybgpkit_parser as b
    vps = {}
    for line in open(f"{ROOT}/mrt_test/vps.txt"):
        p = line.split()
        if len(p) == 2 and not line.startswith("#"):
            vps.setdefault(p[0], set()).add(p[1])
    ixps = {int(x) for x in open(f"{DB}/peeringdb/2022-07-01_ixplist.txt").read().split() if x.isdigit()}
    new, d0 = {}, datetime.strptime(DAY, "%Y-%m-%d")
    os.makedirs(f"{ROOT}/mrt_raw", exist_ok=True)
    for coll in sorted(vps):
        log("updates", coll)
        for h in range(24):
            t = d0 + timedelta(hours=h)
            out = f"{ROOT}/mrt_raw/{coll}_upd_{t:%Y%m%d%H%M}.gz"
            fetch(f"https://data.ris.ripe.net/{coll}/{t:%Y.%m}/updates.{t:%Y%m%d.%H%M}.gz", out)
            for e in b.Parser(url=out):
                if e.peer_ip in vps[coll]:
                    path = clean(e.as_path, ixps)
                    if path:
                        for x, y in zip(path, path[1:]):
                            if key(x, y) not in history:
                                new.setdefault(key(x, y), path)
            os.remove(out)
    others = sorted(k for k in new if k not in TARGETS)
    log(f"{len(others)} other new links on {DAY}; sampling {min(N_OTHER, len(others))}")
    with open(f"{W}/other_total.txt", "w") as f:
        f.write(str(len(others)))
    chosen = {t: ATTACK_PATH for t in TARGETS}
    for k in random.Random(1).sample(others, min(N_OTHER, len(others))):
        chosen[k] = new[k]
    with open(pos + ".tmp", "w") as f:
        f.writelines(f"{x} {y},{' '.join(map(str, p))}\n" for (x, y), p in chosen.items())
    os.replace(pos + ".tmp", pos)
# the scripts need a second (negative) file: a few lines are enough
with open(pos) as f, open(f"{W}/sampling/negative/sampling/{DAY}_negative.txt", "w") as g:
    g.writelines(f.readlines()[:3])

# 4. features, with the same repo code as for training
STAGES = {
    "peeringdb": ("peeringdb", "orchestrator.py", ["--daily_sampling", "1", "--override", "1"]),
    "aspath": ("aspathpattern", "aspath_feat.py",
               ["--daily_sampling", "1", "--override", "1", "--overide_model", "0", "--nbdays", "1"]),
    "topological": ("topological", "topo_feat.py", ["--daily_sampling", "1", "--overide", "1", "--nb_threads", "2"]),
}
for cat, (folder, script, extra) in STAGES.items():
    out = f"{W}/features/positive/{cat}_clusters/{DAY}_positive.txt"
    ok = f"{W}/logs/{cat}.ok"
    if os.path.exists(ok):
        continue
    log(cat, "running")
    lf = f"{W}/logs/{cat}.log"
    with open(lf, "w") as logf:
        rc = subprocess.run([sys.executable, script, "--date", DAY, "--db_dir", W, "--method", "clusters"] + extra,
                            cwd=f"{CORE}/{folder}/main", stdout=logf, stderr=subprocess.STDOUT).returncode
    if rc or not os.path.exists(out) or os.path.getsize(out) < 20:
        print(open(lf, errors="replace").read()[-3000:])
        sys.exit(f"FAILED: {cat} (rc={rc}); send the text above")
    open(ok, "w").close()


# 5. train on July, score the candidates
def table(db, day, side):
    merged = None
    for cat in CATS:
        sub = f"{cat}_clusters" if side == "positive" else cat
        df = pd.read_csv(f"{db}/features/{side}/{sub}/{day}_{side}.txt", sep=" ", index_col=False)
        df = df.drop_duplicates(["as1", "as2"])
        merged = df if merged is None else merged.merge(df, on=["as1", "as2"])
    return merged.fillna(1.0)


parts = []
for fn in sorted(glob.glob(f"{DB}/features/positive/peeringdb_clusters/2022-07-*_positive.txt")):
    day = os.path.basename(fn)[:10]
    for side, label in (("positive", 1), ("negative", 0)):     # 1 = real, 0 = fake
        parts.append(table(DB, day, side).assign(label=label))
train = pd.concat(parts, ignore_index=True)
test = table(W, DAY, "positive")
feats = [c for c in train.columns if c not in ("as1", "as2", "label")]
p = 0
for seed in range(5):
    clf = RandomForestClassifier(n_estimators=100, max_depth=12, max_features="log2",
                                 random_state=seed, n_jobs=2).fit(train[feats], train.label)
    p = p + clf.predict_proba(test[feats])[:, list(clf.classes_).index(0)] / 5
test = test.assign(p_fake=p)
test.to_csv(f"{W}/scores.csv", index=False)

is_target = pd.Series([key(a, b_) in TARGETS for a, b_ in zip(test.as1, test.as2)], index=test.index)
print(f"\ntrained on {len(train)} July rows, {len(feats)} features")
for t, name in TARGETS.items():
    row = test[(test.as1 == t[0]) & (test.as2 == t[1])]
    if row.empty:
        print(f"{name} {t}: MISSING from the feature table")
        continue
    v = row.p_fake.iloc[0]
    print(f"{name} {t}: p_fake={v:.3f} -> {'FLAGGED' if v > .5 else 'not flagged'}; "
          f"{(test.p_fake[~is_target] >= v).mean():.1%} of other new links score at least as high")
rest = test[~is_target]
total = open(f"{W}/other_total.txt").read()
print(f"other new links: {(rest.p_fake > .5).mean():.1%} flagged ({len(rest)} scored of {total})")
