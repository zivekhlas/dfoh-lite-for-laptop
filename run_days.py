#!/usr/bin/env python3
"""DFOH-lite multi-day driver (July 2022). Resumable: finished steps are skipped.
  python3 run_days.py 2022-07-04              # pilot: one day
  python3 run_days.py                         # all days
"""
import collections, glob, os, shutil, subprocess, sys, time
from datetime import datetime, timedelta

ROOT = os.path.expanduser("~/BGP_Project")
DB, MRT, DONE, LOGS = f"{ROOT}/db", f"{ROOT}/mrt_raw", f"{ROOT}/logs/done", f"{ROOT}/logs"
CORE = f"{ROOT}/repository/forged_origin_hijacks_detection-main/core"
ALL = [f"2022-07-{d:02d}" for d in (4, 7, 11, 14, 18, 21, 25, 28)]
SIZE, STEP = 2000, 60
CATS = ("peeringdb", "aspath", "bidirectionality", "topological")


def log(*x):
    print(time.strftime("[%H:%M:%S]"), *x, flush=True)


def done(name):
    return os.path.exists(f"{DONE}/{name}")


def mark(name, t0):
    open(f"{DONE}/{name}", "w").close()
    with open(f"{LOGS}/driver_timing.csv", "a") as f:
        f.write(f"{name},{time.time() - t0:.0f}\n")
    log(name, f"ok ({time.time() - t0:.0f}s)")


def clean(raw, ixps):
    if not raw or "{" in raw:
        return None
    try:
        toks = [int(x) for x in raw.split()]
    except ValueError:
        return None
    path = []
    for a in toks:
        if 64496 < a < 131071 or a > 4200000000 or a in ixps or (path and path[-1] == a):
            continue
        path.append(a)
    return path if len(path) > 1 and len(set(path)) == len(path) else None


def fetch(url, out):
    ok = lambda: os.path.exists(out) and subprocess.run(["gzip", "-t", out], capture_output=True).returncode == 0
    for _ in range(5):
        if ok():
            return
        rc = subprocess.run(["wget", "-c", "-q", "-T", "60", "-O", out, url]).returncode
        if ok():
            return
        if rc == 0:
            os.remove(out)          # complete but corrupt
        time.sleep(5)
    if not ok():
        sys.exit(f"could not download {url}; run again to resume")


def build_updates(day):
    if done(f"{day}.updates"):
        return
    import pybgpkit_parser as b
    t0 = time.time()
    vps = collections.defaultdict(set)
    for line in open(f"{ROOT}/mrt_test/vps.txt"):
        p = line.split()
        if len(p) == 2 and not line.startswith("#"):
            vps[p[0]].add(p[1])
    ixps = {int(x) for x in open(f"{DB}/peeringdb/2022-07-01_ixplist.txt").read().split() if x.isdigit()}
    d0, edges = datetime.strptime(day, "%Y-%m-%d"), set()
    for coll in sorted(vps):
        log(day, "updates", coll)
        for m in range(0, 1440, STEP):
            t = d0 + timedelta(minutes=m)
            out = f"{MRT}/{coll}_upd_{t:%Y%m%d%H%M}.gz"
            fetch(f"https://data.ris.ripe.net/{coll}/{t:%Y.%m}/updates.{t:%Y%m%d.%H%M}.gz", out)
            for e in b.Parser(url=out):
                if e.peer_ip in vps[coll]:
                    p = clean(e.as_path, ixps)
                    if p:
                        edges.update((x, y, e.peer_ip) for x, y in zip(p, p[1:]))
            os.remove(out)
    if not edges:
        sys.exit(f"{day}: no update edges, stopping")
    with open(f"{DB}/topology/{day}_updates.txt", "w") as f:
        for x, y, v in sorted(edges):
            f.write(f"{x} {y} {v}\n")
    mark(f"{day}.updates", t0)


def build_merged(day):
    """July RIB + updates of every listed day up to `day`; also copies the PeeringDB snapshot."""
    edges = set()
    files = [f"{DB}/topology/2022-07-01_ribs.txt"] + [f"{DB}/topology/{d}_updates.txt" for d in ALL if d <= day]
    for fn in files:
        with open(fn) as f:
            for line in f:
                p = line.split()
                if len(p) >= 2 and not line.startswith("#"):
                    x, y = int(p[0]), int(p[1])
                    edges.add((min(x, y), max(x, y)))
    os.makedirs(f"{DB}/merged_topology", exist_ok=True)
    with open(f"{DB}/merged_topology/{day}.txt", "w") as f:
        for x, y in sorted(edges):
            f.write(f"{x} {y}\n")
    for src in glob.glob(f"{DB}/peeringdb/2022-07-01_*"):
        dst = f"{DB}/peeringdb/{day}_" + os.path.basename(src)[11:]
        if not os.path.exists(dst):
            shutil.copy(src, dst)
    log(day, f"merged_topology: {len(edges)} edges")


def run(day, name, folder, script, wanted, outputs):
    """Run a repo script, passing only the flags its --help lists."""
    if done(f"{day}.{name}"):
        return
    cwd = f"{CORE}/{folder}/main"
    h = subprocess.run([sys.executable, script, "--help"], cwd=cwd, capture_output=True, text=True).stdout
    if "--date" not in h:
        sys.exit(f"{name}: could not read --help of {script}")
    cmd = [sys.executable, script]
    for flag, val in wanted.items():
        if f"--{flag} " in h:
            cmd += [f"--{flag}", str(val)]
    log(day, name, "running")
    t0 = time.time()
    lf = f"{LOGS}/{day}.{name}.log"
    with open(lf, "w") as out:
        rc = subprocess.run(cmd, cwd=cwd, stdout=out, stderr=subprocess.STDOUT).returncode
    bad = [p for p in outputs if not os.path.exists(p) or os.path.getmtime(p) < t0 - 2 or os.path.getsize(p) < 20]
    if rc or bad:
        print(open(lf, errors="replace").read()[-3000:])
        sys.exit(f"FAILED {day} {name} rc={rc} missing={bad}\ncommand: {' '.join(cmd)}")
    mark(f"{day}.{name}", t0)


def main():
    days = sys.argv[1:] or ALL
    if any(d not in ALL for d in days):
        sys.exit(f"days must be among {ALL}")
    for p in (MRT, DONE, f"{DB}/topology"):
        os.makedirs(p, exist_ok=True)
    for d in ALL:                       # all updates first: bidirectionality reads later days
        build_updates(d)
    for d in days:
        build_merged(d)
        common = dict(date=d, db_dir=DB, daily_sampling=1, method="clusters", override=1, overide=1, nb_threads=2)
        samples = [f"{DB}/sampling/{k}/{s}/{d}_{k}.txt" for k, s in (
            ("positive", "sampling_clusters"), ("positive", "sampling_aspath_clusters"),
            ("negative", "sampling"), ("negative", "sampling_aspath"))]
        run(d, "sampling", "sampling", "sampler.py",
            dict(date=d, db_dir=DB, method="clusters", size=SIZE, overide=1), samples)
        for cat in CATS:
            script = {"aspath": "aspath_feat.py", "topological": "topo_feat.py"}.get(cat, "orchestrator.py")
            folder = "aspathpattern" if cat == "aspath" else cat
            extra = {"aspath": dict(nbdays=1, overide_model=1),
                     "topological": dict(feat_exclude="pagerank,eigenvector_centrality,square_clustering,number_of_cliques,simrank_similarity")}.get(cat, {})
            run(d, cat, folder, script, {**common, **extra},
                [f"{DB}/features/positive/{cat}_clusters/{d}_positive.txt",
                 f"{DB}/features/negative/{cat}/{d}_negative.txt"])
    log("ALL DONE:", ", ".join(days))


if __name__ == "__main__":
    main()
