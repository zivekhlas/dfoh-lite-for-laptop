#!/usr/bin/env python3
"""Rebuild the monthly RIB + paths files from fully downloaded, verified MRT files.
Run inside the venv, in tmux. Safe to re-run: downloads resume, old outputs are kept as *.bad"""
import collections, glob, hashlib, os, subprocess, sys, time
import pybgpkit_parser as b

ROOT = os.path.expanduser("~/BGP_Project")
DB, MRT = f"{ROOT}/db", f"{ROOT}/mrt_raw"
MONTHS = sys.argv[1:] or ["2022-07-01", "2022-08-01"]

vps = collections.defaultdict(set)
for line in open(f"{ROOT}/mrt_test/vps.txt"):
    p = line.split()
    if len(p) == 2 and not line.startswith("#"):
        vps[p[0]].add(p[1])


def fetch(coll, day):
    ym, ymd = day[:7].replace("-", "."), day.replace("-", "")
    url = f"https://data.ris.ripe.net/{coll}/{ym}/bview.{ymd}.0000.gz"
    out = f"{MRT}/{coll}_{ymd}.gz"
    for attempt in range(1, 6):
        if os.path.exists(out) and subprocess.run(["gzip", "-t", out]).returncode == 0:
            return out
        print(f"[download] {url} (try {attempt})", flush=True)
        if subprocess.run(["wget", "-c", "-q", "--show-progress", "-O", out, url]).returncode == 0 \
                and subprocess.run(["gzip", "-t", out]).returncode != 0:
            os.remove(out)  # download finished but the file is corrupt: start over
        time.sleep(10)
    sys.exit(f"could not download {url}; run the script again to resume")


def clean(raw, ixps):
    """Same rules as the repo's cleaning.py."""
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


os.makedirs(MRT, exist_ok=True)
for day in MONTHS:
    lists = sorted(f for f in glob.glob(f"{DB}/peeringdb/*_ixplist.txt")
                   if os.path.basename(f)[:10] <= day)
    if not lists:
        sys.exit(f"no ixplist dated <= {day}")
    ixps = {int(x) for x in open(lists[-1]).read().split() if x.isdigit()}
    files = {c: fetch(c, day) for c in sorted(vps)}   # all downloads first

    edges, hashes = set(), set()
    ptmp = f"{DB}/paths/{day}_paths.txt.tmp"
    with open(ptmp, "w") as pf:
        for coll, fn in files.items():
            t0, n = time.time(), 0
            print(f"[parse] {coll} {day} ...", flush=True)
            for e in b.Parser(url=fn):
                n += 1
                if e.peer_ip not in vps[coll]:
                    continue
                p = clean(e.as_path, ixps)
                if p is None:
                    continue
                edges.update((x, y, e.peer_ip) for x, y in zip(p, p[1:]))
                s = " ".join(map(str, p))
                h = hashlib.blake2b(s.encode(), digest_size=8).digest()
                if h not in hashes:
                    hashes.add(h)
                    pf.write(s + "\n")
            print(f"[parse] {coll}: {n} records in {time.time() - t0:.0f}s", flush=True)

    per_vp = collections.Counter(v for _, _, v in edges)
    print(f"\n[{day}] edges per VP:")
    for coll in sorted(vps):
        for ip in sorted(vps[coll]):
            flag = "   <-- LOW" if per_vp[ip] < 25000 else ""
            print(f"  {coll} {ip:18s} {per_vp[ip]}{flag}")

    rib = f"{DB}/topology/{day}_ribs.txt"
    with open(rib + ".tmp", "w") as f:
        for x, y, v in sorted(edges):
            f.write(f"{x} {y} {v}\n")
    for tmp, final in ((rib + ".tmp", rib), (ptmp, f"{DB}/paths/{day}_paths.txt")):
        if os.path.exists(final) and not os.path.exists(final + ".bad"):
            os.rename(final, final + ".bad")
        os.replace(tmp, final)
    print(f"[{day}] done: {len(edges)} edges, {len(hashes)} paths\n", flush=True)
