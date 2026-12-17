# Revision experiments (Algorithms, algorithms-4734969, R1)

Run after the main pipeline (see the repository README); scripts read aggregated BU-day loads
(`timing_input_bu_loads.xz`, produced from the analytic file) and the road matrices.

| Step | Script | Output | Paper |
|---|---|---|---|
| V1 | `sym2.py <Depot> <loads.xz>` | `sym_<Depot>.csv`, `assign_sym_<Depot>.csv.gz`: FIX, PEN, PEN-LP, DWS, DWS-H, DCS, DCS-H | 5.4, Tables 13-14 |
| V2 | `sym3.py <Depot> <loads.xz>` | `sym3_<Depot>.csv`, `assign_sym3_<Depot>.csv.gz`: PEN-H/PEN-S for λ = 0-5 km, DWS-HS (hotspot splitting) | 4.3, 5.4, Figure 4 |
| V3 | `road_times_on_dist_baseline.py` | driving time along shortest-distance paths (baseline speeds only) | 4.4 |
| V4 | `route_sym.py <Depot>`, `route_sym3.py <Depot>` | `road_sym*_<Depot>.csv`: road km and minutes per district route | 5.4, Appendix D |

`engine.py` is the capacitated k-means / assignment module used by V1-V2 (identical to the
corresponding functions of `src/engine.py`). Depot coordinates are read from
the private `depots_private.csv` and are not distributed.
