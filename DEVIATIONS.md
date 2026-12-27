# DEVIATIONS: DFOH-lite vs. the original DFOH

This document lists how DFOH-lite differs from DFOH (NSDI '24) and its public repository, why, and how each choice may affect the results. Reference values attributed to the paper should be checked against it before submission.

## 1. Scope and hardware

- Target machine: Intel i5-4210U laptop, 12 GB RAM, HDD, Ubuntu on WSL2 (about 8 GB available to WSL).
- Evaluation period: eight sampled days in July 2022 (04, 07, 11, 14, 18, 21, 25, 28), not a continuous deployment.
- The stages run natively in a Python virtual environment through a custom driver (`run_days.py`), without the Docker pipeline or PostgreSQL.
- The goal is feature ablation, importance and stability analysis, not a full reproduction of the paper's detection results.

## 2. Data collection

| Item | Original DFOH | DFOH-lite | Possible effect |
|---|---|---|---|
| BGP source | Repository collectors query the bgproutes.io API; the paper uses RIS and RouteViews data | RIPE RIS MRT files from rrc00, rrc01 and rrc03 (the API had no 2022 data) | Narrower, Europe-heavy view |
| Vantage points | 287 in the paper | 21 fixed IPv4 peers, 7 per collector, chosen by route count | Fewer observed links, especially peering and backup links |
| RIBs | Longer history | Month-start RIBs for 2022-07-01 and 2022-08-01 | The August RIB is used only by the bidirectionality stage |
| Updates | All updates, daily | Only the eight target days, one 5-minute file per hour (1 of every 12) | Short-lived links are missed |
| History window | About 300 days | July RIB plus updates of target days up to the current day | Legitimate links may look new |
| IRR | Used | Empty files | No IRR-derived links |
| PeeringDB | Snapshot per day | 2022-07-01 snapshot copied to all days | No PeeringDB change over time |
| Customer cone | CAIDA | CAIDA 2022-07-01 | Fixed for the whole period |

Path cleaning removes private/reserved and IXP ASNs and collapses prepending. Paths containing AS_SETs or loops are discarded.

**Data quality incident.** The first July and August RIBs were silently truncated for some collectors. They were detected through per-VP edge counts, downloaded again, verified with `gzip -t` and rebuilt. All results below come from the rebuilt files (about 105,000 to 120,000 edges per VP).

## 3. Topology and sampling

- The daily graph (`merged_topology`) is the July RIB plus the cumulative updates of the target days. Edges are never removed.
- 2,000 real and 2,000 synthetic fake links per day (16,000 per class in total), far fewer than in the paper.
- The repository sampler (`clusters` method) is used.
- No history of previously flagged links exists, so no suspicious edges are excluded before sampling.

## 4. Features

- Four categories, 28 model inputs: PeeringDB, AS-path pattern, topological, bidirectionality.
- Topological features excluded for cost: `pagerank`, `eigenvector_centrality`, `square_clustering`, `number_of_cliques`, `simrank_similarity`.
- AS-path models are trained with `nbdays=1`.
- Missing PeeringDB values are encoded as -1 and kept. Remaining NaN values are filled with 1.0, as in the repository.

### Known issues in the bidirectionality stage (inherited from the repository code)

- It reads the **following month's RIB** and updates of later days, so it uses future information.
- `nb_vps` takes the list of vantage points from the **current** RIS and RouteViews web pages, not from 2022 and not from our 21 VPs. It is therefore not exactly reproducible.
- Removing the category changes AUC by less than 0.001, so these issues have little effect on the reported results.

## 5. Model and evaluation

- Random Forest with the repository's settings: 100 trees, maximum depth 12, `max_features="log2"`, equal class weights.
- Trained on all training rows (the repository discards a random 10%).
- Rolling, time-ordered evaluation: train on days 1..i, skip one sampled day, test on the next. This gives six folds.
- Test links whose AS pair appears in training are removed.
- Positive class for TPR and FPR: **fake** links. In the repository's files, `positive/` holds **fake** links and `negative/` holds real links.

## 6. Results to read together with these deviations

| Model | TPR | FPR | AUC |
|---|---|---|---|
| All four categories | 0.945 | 0.028 | 0.991 |
| AS-path + PeeringDB | 0.941 | 0.032 | 0.988 |

- **Graph asymmetry (important).** The table above was computed while real links were in the PeeringDB feature graph and fake links were not. With every scored link in the graph (`fix_graph.py`, train 07-04..07-25, test 07-28, three categories): TPR 0.819, FPR 0.040, AUC 0.962.
- **Last fold.** TPR on 2022-07-28 is about 0.91, against 0.95 to 0.96 in earlier folds. The cause is unknown.
- **Real incident.** The Celer Bridge link (14618-209243, 2022-08-17) gets p_fake 0.986 after the graph fix and is flagged; about 13% of 500 other new links of that day are flagged too.
- **Topology growth.** Edges grow from 197,657 to 212,091. This reflects accumulation of observations, not measured Internet growth.
- **Drift.** The KS distance of topological features from the first day is about 0.14 to 0.17 on all later days: a step, not a gradual trend. The cause is unknown.

## 7. Limitations and work not done

- Fake links are synthetic; only one real incident was tested, so detection of real hijacks is not established.
- Sensitivity to the number of VPs, history length and update sampling rate has not been tested.
- Results cover one month only.
- Runtime is about 1.7 hours per day of features, mostly topological (about 1.5 hours). One unusually long run (2022-07-21, about 8 hours) is probably due to the laptop sleeping and should not be used as a timing measurement.

## 8. Correction history
An earlier analysis read the label convention backwards. TPR, FPR, p_fake and missing rates here are corrected (AUC was unaffected). `ablation.py`, `missing_test.py`, `detect_celer.py`, `new_links.py` and `fix_graph.py` still print the swapped meaning. PeeringDB values are missing for about 35% of fake links and 6% of real links.
