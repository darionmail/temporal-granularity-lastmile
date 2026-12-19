# Revision experiments (Algorithms, algorithms-4734969, R1)

Run after the main pipeline (repository README). Inputs: aggregated BU-day loads (`timing_input_bu_loads.xz`,
produced from the analytic file), `deliv.pkl` and the road matrices. Python 3.13, NumPy 2.5, pandas 3.0,
SciPy 1.18 (HiGHS: 10 s limit, 0.1% relative gap); random seed 42 (same sequence as the main experiment).

| Step | Command | Output | Paper |
|---|---|---|---|
| V1 | `python sym2.py <Depot> loads.xz` | `sym_<Depot>.csv`, `assign_sym_<Depot>.csv.gz`: FIX, PEN, PEN-LP, DWS, DWS-H, DCS, DCS-H | 5.4, Tables 13–14 |
| V2 | `python sym5.py <Depot> loads.xz` | integer hotspot splitting on all depot-days (solver log, assignments) | 4.3, 5.4 |
| V3 | `python sym6.py <Depot> loads.xz` | flagged depot-days re-solved with the minimal-sharing constraint | 4.3, 5.4 |
| V4 | `python merge_final.py` | `final_int_metrics.csv`, `assign_final_<Depot>.csv.gz` (V2 on non-flagged + V3 on flagged days; metrics recomputed in date order) | 5.4, Tables 13–14 |
| V5 | `python road_times_on_dist_baseline.py` | driving times along shortest-distance paths (baseline speeds) | 4.4 |
| V6 | `python route_sym.py <Depot>`, `python route_final.py <Depot>` | road km and minutes per district route | 5.4, Appendix D |
| V7 | `python familiarity.py deliv.pkl` | `familiarity_results.csv` (Table S4) | 6.4 |

`engine.py` holds the capacitated k-means and assignment functions (identical to `src/engine.py`);
`sym3_helpers.py` provides the data loader and BU geometry used by V2–V3 (its own continuous-share
variant is not reported in the paper). Depot coordinates come from the private `depots_private.csv`
and are not distributed. PEN-S and DWS-HS in the paper are `PEN-SI<λ m>` and `DWS-HSI` in the outputs.
