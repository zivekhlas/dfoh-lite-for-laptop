# DFOH-lite

A laptop-sized study of DFOH (forged-origin BGP hijack detection, NSDI '24): feature ablation, importance and stability, using public RIPE RIS MRT data.

## Layout
| File | Purpose |
|---|---|
| `rebuild_ribs.py` | Download, verify and parse the monthly RIBs |
| `run_days.py` | Updates, sampling and features for eight days of July 2022 |
| `ablation.py` | Time-ordered ablation and importance |
| `missing_test.py` | Effect of missing PeeringDB data |
| `detect_celer.py`, `new_links.py` | Real incident and newly seen links |
| `fix_graph.py` | Removes the graph asymmetry in PeeringDB features |
| `mrt_test/vps.txt` | The 21 vantage points |
| `DEVIATIONS.md` | Differences from the original system and limitations |

## Important: label convention
In the upstream files `positive/` means **fake** links and `negative/` means **real** links. The analysis scripts here assume the opposite: AUC is correct, but TPR/FPR, `p_fake` and missing rates in their output are swapped (TPR = 1 - printed FPR, FPR = 1 - printed TPR, p_fake = 1 - printed p_fake).

## Main result (PeeringDB graph fix, train 07-04..07-25, test 07-28, without bidirectionality)
TPR 0.819, FPR 0.040, AUC 0.962. The Celer Bridge link (2022-08-17) is flagged, as are about 13% of 500 other new links of that day.

## Running
1. Project root must be `~/BGP_Project`.
2. Download the upstream DFOH repository (GPL-3.0, not included here) into `repository/forged_origin_hijacks_detection-main`.
3. `python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt`
4. CAIDA (customer cone) and PeeringDB files must be prepared in `db/` first; this repository does not automate that step. Data is not included.
5. `python3 rebuild_ribs.py`, then `python3 run_days.py`, then `python3 ablation.py --mode rolling`.
