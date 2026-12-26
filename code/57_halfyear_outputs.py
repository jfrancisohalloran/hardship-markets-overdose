"""Put the half-year arrival dates behind every table and figure of change after arrival.

The saved results in out/ for the years panel of the multilevel models, the stacked design and the hardship-by-interstate model
used the frame's older annual dates. code/55 reran them on the half-year dates. This builds a second output
folder, out_h/, that the paper's build reads: every file of out/ is linked into it, except four that are rewritten:

  multilevel_us_variance.csv, multilevel_us_removed.csv, multilevel_us_coefs.csv   years panel replaced by the half-year refits
  distress_after_supply_results.csv   two runs added for synthetic opioids: "half-year clock, stacked" and
                                      "half-year clock, distress by connectivity"; and the rows on the older annual dates given
                                      five decimals (code/126)

The windows panel and every other run are unchanged. out/ keeps the older results.

  python3.13 -I code/57_halfyear_outputs.py <out dir> <out_h dir>
"""
import pathlib
import sys

import pandas as pd

o, h = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
h.mkdir(exist_ok=True)
REPLACED = {"multilevel_us_variance.csv", "multilevel_us_removed.csv", "multilevel_us_coefs.csv", "distress_after_supply_results.csv"}
for f in o.iterdir():
    t = h / f.name
    if f.name in REPLACED or f.name.startswith("."):
        continue
    if t.is_symlink() or t.exists():
        t.unlink()
    t.symlink_to(f)

m = pd.read_csv(o / "multilevel_years_halfyear.csv", dtype={"cell": str})
# 2026-11-19: the cluster runs of code/63 and code/65, copied into out_ref/.
# With a third argument, every file found there is linked into out_h/ as ref_<name> for code/44, and code/63's calendar-slope fits
# (cal_ctl, cal_distress, cal_connect) join the years panel; its post_ctl and cal_both reproduce the saved fits exactly, so they are not added.
REF = {"multilevel_years_calendar.csv", "noeffect_all_designs_summary.csv", "shapley_lasting.csv", "division_variance.csv", "county/corners_halfyear.csv",
       "county/index_2010_arrival_halfyear.csv", "idx10_h/index_2010_multilevel.csv", "mlsim_imp_summary.csv",
       # 2026-11-20: the strengthening round's outputs for Tables S39-S41
       "strengthen/a_summary.csv", "strengthen/check_a/chk_jk_sa.csv", "strengthen/c_models.csv", "strengthen/c_by_year.csv",
       "strengthen/d_lims_between.csv", "strengthen/d_lims_dates.csv", "strengthen/b_arrival_halfyear.csv",
       # 2026-11-20: the registered Massachusetts test, Table S42
       "strengthen/f_ma_models.csv", "strengthen/f_ma_by_year.csv",
       # 2026-11-20: the Indiana check, Table S43
       "strengthen/g_in_check_fixest.csv",
       # 2026-11-27: the East term without population weights, Table S29's note
       "strengthen/j_powder_unweighted.csv",
       # 2026-11-27: Tables S44 and S45
       "strengthen/h_event_gradient.csv", "strengthen/i_state_slopes_summary.csv",
       # 2026-11-27: Table S46
       "strengthen/k_no_drug_named.csv",
       # 2026-11-27: the placebo maps' summary line, for the note to the table of variance shares
       "boot1000/placebo200_19039199.out",
       # 2026-12-02: the 1,000 no-effect worlds, Table S35
       "sim1000/noeffect_all_designs_summary_1000.csv",
       # 2026-12-02: 1,000 random fills of the hidden county-years (code/91, code/92), Table S48
       "rfill/random_fills_summary.csv",
       # 2026-12-02: heroin origin measured from DEA's STRIDE samples (code/96), Table S49
       "stride/stride_origin.csv",
       # 2026-12-02: regions drawn from social ties (code/94, code/95), Table S50
       "sci/sci_summary.csv", "sci/sci_placebo_outcomes.csv",
       # 2026-12-05: placebo maps of 10 and 50 regions (code/100), Table S50
       "sci/plk/placebo_k_summary.csv",
       # 2026-12-24: the gradient by years since arrival with a gradient for each state (code/121), Table S44, and the interval of the
       # gradient by window (code/122), Table S7; code/120 adds the multilevel models with no value for hidden counts to the files themselves
       "no_value/own_arrival.csv", "no_value/own_towns.csv", "no_value/checks/slopes.csv"}
# the county design with no value chosen, for Figure 2: r2/own_arrival.csv would link under the name of code/121's file, so it gets its own
NAMES = {"r2/no_fill_bootstrap.csv": "ref_no_fill_bootstrap.csv", "r2/own_arrival.csv": "ref_no_fill_arrival.csv"}
if len(sys.argv) > 3:
    r = pathlib.Path(sys.argv[3]).resolve()
    for name in sorted(REF | set(NAMES)):
        f, t = r / name, h / NAMES.get(name, "ref_" + pathlib.Path(name).name)
        if t.is_symlink() or t.exists():
            t.unlink()
        if f.exists():
            t.symlink_to(f)
    cal = pd.read_csv(r / "multilevel_years_calendar.csv", dtype={"cell": str})
    m = pd.concat([m, cal[cal.spec.isin(["cal_ctl", "cal_distress", "cal_connect"])]])
var = m[m.kind == "variance"].pivot_table(index=["cell", "spec"], columns="term", values="value")
PL, PT = ["st", "market", "fips"], ["st:tf", "market:tf", "fips:tf"]

# variance shares
v0 = pd.read_csv(o / "multilevel_us_variance.csv", dtype={"cell": str})
rows = []
for (cell, spec), r in var.iterrows():
    tot = r[["time"] + PL + PT].sum()
    rows.append({"panel": "years", "cell": cell, "spec": spec, "time": 100 * r["time"] / tot, "lasting_place": 100 * r[PL].sum() / tot, "place_by_time": 100 * r[PT].sum() / tot,
                 "state": 100 * r["st"] / tot, "market": 100 * r["market"] / tot, "county": 100 * r["fips"] / tot, "state_time": 100 * r["st:tf"] / tot,
                 "market_time": 100 * r["market:tf"] / tot, "county_time": 100 * r["fips:tf"] / tot, "var_lasting": r[PL].sum(), "var_place_time": r[PT].sum(), "var_time": r["time"],
                 "st": r["st"], "market.1": r["market"], "fips": r["fips"], "st.tf": r["st:tf"], "market.tf": r["market:tf"], "fips.tf": r["fips:tf"]})
pd.concat([v0[v0.panel != "years"], pd.DataFrame(rows)[v0.columns]]).to_csv(h / "multilevel_us_variance.csv", index=False)

# variance removed, for the same pairs of models as before
r0 = pd.read_csv(o / "multilevel_us_removed.csv", dtype={"cell": str})
pairs = r0[r0.panel == "years"][["from", "to"]].drop_duplicates().itertuples(index=False)
rows = []
for fr, to in pairs:
    for cell in var.index.get_level_values("cell").unique():
        a, b = var.loc[(cell, fr)], var.loc[(cell, to)]
        rem = lambda k: 100 * (1 - b[k].sum() / a[k].sum())
        rows.append({"panel": "years", "cell": cell, "from": fr, "to": to, "lasting_place": rem(PL), "place_by_time": rem(PT), "county": rem(["fips"]), "state": rem(["st"]),
                     "market": rem(["market"]), "county_time": rem(["fips:tf"]), "state_time": rem(["st:tf"]), "market_time": rem(["market:tf"])})
pd.concat([r0[r0.panel != "years"], pd.DataFrame(rows)[r0.columns]]).to_csv(h / "multilevel_us_removed.csv", index=False)

# coefficients on the terms interacted with arrival
c0 = pd.read_csv(o / "multilevel_us_coefs.csv", dtype={"cell": str})
c = m[m.kind == "coefficient"].rename(columns={"value": "b"}).assign(panel="years")
c["term"] = c.term.str.replace(r"^post:(.*)$", r"\1:post", regex=True)
pd.concat([c0[c0.panel != "years"], c[c0.columns]]).to_csv(h / "multilevel_us_coefs.csv", index=False)

# county designs
s0 = pd.read_csv(o / "distress_after_supply_results.csv")
if len(sys.argv) > 3:      # 2026-12-24: code/33 saved three decimals, so four cells of Table S8 were rounded twice
    fine = pd.read_csv(pathlib.Path(sys.argv[3]) / "no_value/older_dates.csv", dtype={"bound": str})
    key = lambda t: t.run + "|" + t.outcome + "|" + t.bound.fillna("") + "|" + t.term
    fine, at = fine.set_index(key(fine)), key(s0)
    hit = at.isin(fine.index)
    assert hit.sum() == len(fine) == 28
    for k in ("b", "se"):
        assert (s0.loc[hit, k] - at[hit].map(fine[k])).abs().max() < .0006, "code/126 doesn't reproduce code/33"
        s0.loc[hit, k] = at[hit].map(fine[k])
d = pd.read_csv(o / "arrival_halfyear_designs.csv")
check = d[d.run == "half-year dates, net of calendar"].merge(s0[(s0.run == "half-year clock, net of calendar") & (s0.outcome == "synthetic")].assign(
    term=lambda t: t.term.map({"econ_distress": "hardship", "interstate": "interstate"}), bound=lambda t: t.bound.astype(float)), on=["bound", "term"], suffixes=("", "_old"))
assert len(check) == 8 and (check.b - check.b_old).abs().max() < 0.002, "the rerun doesn't reproduce the saved half-year design"
add = d[d.run != "half-year dates, net of calendar"].copy()
add["run"] = add.run.map({"half-year dates, stacked on states reached two or more years later": "half-year clock, stacked", "half-year dates, hardship by interstate": "half-year clock, distress by connectivity"})
add["term"] = add.term.map({"hardship": "econ_distress", "interstate": "interstate", "hardship by interstate": "distress by interstate"})
add["outcome"] = "synthetic"
add["bound"] = add.bound.astype(int).astype(str)
pd.concat([s0, add[s0.columns]]).to_csv(h / "distress_after_supply_results.csv", index=False)
print(f"out_h written: {len(list(h.iterdir()))} files; the half-year design reproduces to {(check.b - check.b_old).abs().max():.4f}")
