#!/usr/bin/env python3
"""Does the model depend on PeeringDB missingness?
Same time split as ablation.py (rolling, 1-day gap, train pairs removed from test).
'complete' = only links where every PeeringDB feature exists, so missingness cannot help."""
import glob, os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

DB = os.path.expanduser("~/BGP_Project/db/features")
CATS = ["aspath", "bidirectionality", "peeringdb", "topological"]
days = sorted(os.path.basename(f)[:10] for f in glob.glob(f"{DB}/positive/peeringdb_clusters/*.txt"))


def load(day):
    parts, pcols = [], []
    for label, side, suffix in ((1, "positive", "_clusters"), (0, "negative", "")):   # 1=real, 0=fake
        merged = None
        for cat in CATS:
            df = pd.read_csv(f"{DB}/{side}/{cat}{suffix}/{day}_{side}.txt", sep=" ", index_col=False)
            df = df.drop_duplicates(["as1", "as2"])
            if cat == "peeringdb":
                pcols = [c for c in df.columns if c not in ("as1", "as2")]
            merged = df if merged is None else merged.merge(df, on=["as1", "as2"])
        merged["label"] = label
        parts.append(merged)
    out = pd.concat(parts, ignore_index=True).fillna(1.0)
    out["complete"] = (out[pcols] != -1).all(axis=1)
    return out, pcols


data, pcols = {}, []
for d in days:
    data[d], pcols = load(d)

rows = []
for i in range(len(days) - 2):
    train, test = pd.concat([data[d] for d in days[: i + 1]]), data[days[i + 2]]
    seen = set(zip(train.as1, train.as2))
    test = test[[p not in seen for p in zip(test.as1, test.as2)]]
    feats = [c for c in train.columns if c not in ("as1", "as2", "label", "complete")]
    for subset in ("all links", "complete"):
        tr, te = (train, test) if subset == "all links" else (train[train.complete], test[test.complete])
        for model, cols in (("full", feats), ("no peeringdb", [c for c in feats if c not in pcols])):
            clf = RandomForestClassifier(n_estimators=100, max_depth=12, max_features="log2",
                                         random_state=0, n_jobs=2).fit(tr[cols], tr.label)
            fake = (te.label == 0).to_numpy()
            p = clf.predict_proba(te[cols])[:, list(clf.classes_).index(0)]
            rows.append(dict(links=subset, model=model, day=days[i + 2], n_fake=int(fake.sum()),
                             n_real=int((~fake).sum()), TPR=(p[fake] > .5).mean(),
                             FPR=(p[~fake] > .5).mean(), AUC=roc_auc_score(fake, p)))

res = pd.DataFrame(rows)
print(res.groupby(["links", "model"])[["n_fake", "n_real", "TPR", "FPR", "AUC"]].mean().round(3))
res.to_csv(os.path.expanduser("~/BGP_Project/results/missing_test.csv"), index=False)
