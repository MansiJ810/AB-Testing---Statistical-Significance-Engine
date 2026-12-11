import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

# ───────────────────────────── TITLE ─────────────────────────────
md("""
<div style="background:linear-gradient(135deg,#312E81 0%,#6366F1 100%);padding:34px 30px;border-radius:14px;color:white">
<div style="font-size:13px;letter-spacing:2px;opacity:.8">DATA ANALYST CASE STUDY 02 · EXPERIMENTATION &amp; CAUSAL INFERENCE</div>
<h1 style="color:white;margin:8px 0 4px 0;border:none">A/B Testing &amp; Statistical Significance Engine</h1>
<div style="font-size:17px;opacity:.95">Did the new ad <i>really</i> drive more conversions &mdash; or did we just get a curiosity spike?</div>
<div style="margin-top:14px;font-size:13px;opacity:.85">Python (scipy · statsmodels · pandas) &nbsp;|&nbsp; SQL (SQLite) &nbsp;|&nbsp; SRM · Power Analysis · Z-test · Confidence Intervals · Novelty Audit</div>
</div>

### 🗺️ The story in one minute
A marketing team ran an experiment: **96% of users saw a real ad (Treatment)**, **4% saw a harmless public-service announcement (Control, "PSA")**. The ad group converted more. 
Growth teams often ship on a result like that — and then watch the gain **disappear** after launch. This notebook is a *safety inspection* before the launch button is pressed.

| Step | Question we answer | Tool |
|---|---|---|
| 1 | Is the data clean? Did anyone land in *both* groups? | SQL |
| 2 | Was the traffic split what we planned? (**SRM**) | `chi-square` |
| 3 | Did we have *enough users* to trust the result? (**Power**) | `statsmodels` |
| 4 | How big is the lift, and could it be luck? (**Z-test + 95% CI**) | `proportions_ztest` |
| 5 | Is the lift **fading** over time? (**Novelty effect**) | daily / cumulative plots |
| 6 | **Ship, Iterate or Rollback?** + how many extra conversions? | decision engine |

> **ℹ️ About the data.** The original Kaggle file (*Marketing A/B Testing*, 588,101 users) could not be downloaded in the environment where this was built,
> so this notebook runs on a **simulated replica** with the same columns, the same 96/4 split and almost the same conversion rates (≈1.8% vs ≈2.5%).
> I added one simulated column, `test day` (1–14), plus a deliberate *fading novelty bump*, so the novelty audit has something real to detect.
> **To use the real data:** save it as `data/marketing_AB.csv` and re-run all cells — the notebook switches automatically.
""")

# ───────────────────────────── SETUP ─────────────────────────────
md("## ⚙️ 0 · Setup & load the data")
code('''
import sys, re, sqlite3, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))            # so we can import ab_engine.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from IPython.display import display, Markdown, HTML

from ab_engine import ABTestEngine, WEEKDAYS
warnings.filterwarnings("ignore")

# ---- a clean, consistent visual style for every chart ----
CTRL, TREAT, ACCENT, BAD, GOOD, INK = "#94A3B8", "#6366F1", "#F59E0B", "#EF4444", "#10B981", "#1E293B"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#CBD5E1", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": "#E2E8F0", "grid.linewidth": .8, "font.size": 10.5,
    "axes.axisbelow": True,
})
pct = mtick.PercentFormatter(1.0, decimals=1)
pct2 = mtick.PercentFormatter(1.0, decimals=2)
FIG = Path("../figures"); FIG.mkdir(exist_ok=True)
def save(name): plt.savefig(FIG / f"{name}.png", bbox_inches="tight", facecolor="white")

# ---- load REAL data if present, otherwise the simulated replica ----
real, sim = Path("../data/marketing_AB.csv"), Path("../data/marketing_AB_simulated.csv")
if not real.exists() and not sim.exists():
    from generate_data import generate
    generate().to_csv(sim, index=False)
path = real if real.exists() else sim
raw = pd.read_csv(path)
print(f"Loaded: {path.name}   ({'REAL Kaggle data' if path == real else 'simulated replica'})")
print(f"Shape : {raw.shape[0]:,} rows x {raw.shape[1]} columns")
raw.head()
''')
md("""
### 📖 What each column means
| Column | Meaning |
|---|---|
| `user id` | Unique user |
| `test group` | **`ad`** = saw the new ad (**Treatment**) · **`psa`** = saw a public-service announcement (**Control**) |
| `converted` | Did the user buy? (True/False) &larr; **our success metric** |
| `total ads` | How many ads the user saw in total (exposure / frequency) |
| `most ads day` | Day of the week the user saw the most ads |
| `most ads hour` | Hour of the day (0–23) the user saw the most ads |
| `test day` | *(simulated)* Day 1–14 of the experiment the user entered |
""")

# ───────────────────────────── STEP 1 SQL ─────────────────────────────
md("""
---
## 🧹 Step 1 · Data hygiene & assignment integrity (SQL)
**Why?** If the same person is in both groups, or rows are duplicated, the two groups are no longer independent and every later number is suspect.
We load the log into an in-memory SQLite database and run **three modular SQL files** (also saved in `/sql`).
""")
code('''
# Build a SQL database from the raw file (column names made SQL-friendly)
df_sql = raw.rename(columns={"user id": "user_id", "test group": "test_group", "total ads": "total_ads",
                             "most ads day": "most_ads_day", "most ads hour": "most_ads_hour",
                             "test day": "test_day"}).drop(columns=["Unnamed: 0"], errors="ignore")
df_sql["converted"] = df_sql["converted"].astype(int)
con = sqlite3.connect(":memory:")
df_sql.to_sql("experiment_raw", con, index=False)

def run_sql_file(fname, show_sql=True):
    """Run every statement in a .sql file and display the result tables."""
    text = Path("../sql", fname).read_text()
    for stmt in [s.strip() for s in re.split(r";\\s*\\n", text) if re.search(r"(?im)^\\s*(SELECT|WITH|DROP|CREATE)", s)]:
        title = next((l[2:].strip() for l in stmt.splitlines() if l.startswith("-- Q")), None)
        body = "\\n".join(l for l in stmt.splitlines() if not l.startswith("--")).strip()
        if re.match(r"(?is)(DROP|CREATE)", body):
            con.execute(body); continue
        if title: display(Markdown(f"**{title}**"))
        if show_sql: display(Markdown(f"```sql\\n{body};\\n```"))
        display(pd.read_sql(body, con))

run_sql_file("01_data_hygiene.sql")
''')
md("""
✅ **Reading the results:** zero missing values, zero duplicate users, and **zero contaminated users** (nobody saw both Control and Treatment). 
The last statement creates the view `experiment_clean`, which every later SQL query uses — so the rest of the analysis is built on verified data.
""")
code('run_sql_file("02_exposure_counts.sql", show_sql=False)')
md("""
**What we learn:** the split is ≈96% / 4%, and both groups see a similar number of ads on average (≈25), so Treatment isn't just "getting more exposure". 
Ad frequency is very uneven — the heaviest quartile sees 28 to 2,000+ ads — which is why we segment by it later.
""")

# ───────────────────────────── ENGINE INIT ─────────────────────────────
md("""
---
## 🧰 Meet the engine
Everything from here on is powered by one reusable class, **`ABTestEngine`** (see `ab_engine.py`). 
Think of it as a checklist that runs the right tests in the right order — and can be pointed at *any* future experiment.
""")
code('''
TIME_COL = "test day" if "test day" in raw.columns else "most ads day"   # real Kaggle file has no calendar date
engine = ABTestEngine(
    raw, group_col="test group", control="psa", treatment="ad",
    converted_col="converted", user_col="user id", time_col=TIME_COL,
    expected_split={"ad": 0.96, "psa": 0.04},          # the split the team PLANNED
)
data = engine.clean()
pd.Series(engine.clean_log, name="python clean-up log").to_frame()
''')

# ───────────────────────────── STEP 2 SRM ─────────────────────────────
md("""
---
## ⚖️ Step 2 · Sample Ratio Mismatch (SRM) test
**In plain English:** we *planned* to send 96% of users to the ad and 4% to the PSA. Did the experiment actually do that? 
If the real split is off by more than chance allows, something is broken (a bug, bots, a redirect…) and **the whole experiment is unreliable — however good the conversion numbers look**.

**Rule:** chi-square test; if **p < 0.01 → stop and investigate.**
""")
code('''
srm = engine.srm_check()
obs, exp = srm["observed"], srm["expected"]
display(pd.DataFrame({"expected users": exp, "observed users": obs,
                      "observed share": srm["observed_share"]}).style.format({"expected users": "{:,.0f}", "observed users": "{:,.0f}", "observed share": "{:.2%}"}))
print(f"chi-square = {srm['chi2']:.3f}   p-value = {srm['p_value']:.3f}   ->  "
      f"{'SRM DETECTED - STOP' if srm['srm_detected'] else 'PASS: allocation matches the plan'}")

# --- what a BROKEN experiment looks like (a bug sent too few users to the PSA) ---
bad_df = pd.concat([raw[raw["test group"] == "ad"], raw[raw["test group"] == "psa"].sample(frac=.93, random_state=1)])
bad = ABTestEngine(bad_df, expected_split={"ad": .96, "psa": .04}); bad.clean(); bad_srm = bad.srm_check()

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, (title, o, e, p_, flag) in zip(axes, [
        ("Our experiment", obs, exp, srm["p_value"], srm["srm_detected"]),
        ("Illustration: a BROKEN experiment", bad_srm["observed"], bad_srm["expected"], bad_srm["p_value"], bad_srm["srm_detected"])]):
    tot = sum(o.values()); planned, seen = e["psa"] / tot, o["psa"] / tot
    ax.bar([0], [planned], .5, color="#CBD5E1"); ax.bar([1], [seen], .5, color=BAD if flag else GOOD)
    ax.text(0, planned + .0012, f"{planned:.2%}", ha="center", fontweight="bold"); ax.text(1, seen + .0012, f"{seen:.2%}", ha="center", fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Planned", "Observed"]); ax.set_ylim(0, .062)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0)); ax.set_title(title)
    ax.text(.97, .93, f"p = {p_:.3g}  ·  {'SRM ✖ STOP' if flag else 'PASS ✔'}", transform=ax.transAxes, ha="right", va="top",
            fontsize=12.5, fontweight="bold", color=BAD if flag else GOOD)
axes[0].set_ylabel("Share of traffic in the PSA (Control) group")
plt.tight_layout(); save("01_srm_check"); plt.show()
''')
md("✅ **Verdict:** our split matches the plan (p ≫ 0.01) — the randomisation looks healthy, so we're allowed to look at conversion results. The right-hand chart shows how the same test would *catch* a broken experiment.")

# ───────────────────────────── STEP 3 POWER ─────────────────────────────
md("""
---
## 🔋 Step 3 · Power analysis — did we have enough users?
**In plain English:** a test with too few users can miss a real improvement (a *false negative*). 
Before trusting any result we ask: *"To reliably detect a **20% relative improvement** over the baseline, how many users do we need?"* 
We use the standard settings: **α = 0.05** (5% false-alarm risk) and **power = 80%** (80% chance of catching a real effect of that size).
""")
code('''
pw = engine.power_analysis(mde_rel=0.20)
summary = pd.DataFrame({
    "Baseline conversion (Control)": [f"{pw['baseline_p0']:.2%}"],
    "Target lift (MDE)": [f"+20% relative  (= +{pw['target_mde_abs']:.2%} points)"],
    "Users needed - Control": [f"{pw['required_n_control']:,}"],
    "Users we have - Control": [f"{pw['actual_n_control']:,}"],
    "Smallest lift we could detect": [f"{pw['smallest_detectable_rel_lift']:.1%} relative"],
    "Adequately powered?": ["YES ✔" if pw["is_adequately_powered"] else "NO ✖"],
}).T.rename(columns={0: "value"})
display(summary)

curve = engine.required_sample_curve()
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.plot(curve["mde_rel"], curve["n_control"], color=TREAT, lw=2.6)
ax.axvspan(0, pw["smallest_detectable_rel_lift"], color=BAD, alpha=.08)
ax.axhline(pw["actual_n_control"], color=GOOD, ls="--", lw=1.8)
ax.text(.60, pw["actual_n_control"] * 1.12, f"Our Control group: {pw['actual_n_control']:,} users", color=GOOD, ha="right", fontweight="bold")
ax.scatter([.20], [pw["required_n_control"]], color=ACCENT, s=90, zorder=5)
ax.annotate(f"  20% lift needs ≈{pw['required_n_control']:,}", (.20, pw["required_n_control"]), color=INK, va="bottom", xytext=(.23, pw["required_n_control"] + 14000), arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
ax.text(pw["smallest_detectable_rel_lift"] / 2 + .025, curve["n_control"].max() * .55, f"Lifts below ≈{pw['smallest_detectable_rel_lift']:.0%}\\nare too small for\\nour Control group", color=BAD, fontsize=9.5, ha="center")
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0)); ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
ax.set_xlabel("Smallest relative lift we want to detect (MDE)"); ax.set_ylabel("Control users required")
ax.set_title("Smaller effects need many more users"); plt.tight_layout(); save("02_power_curve"); plt.show()
''')
md("""
✅ **Verdict:** the test is **comfortably powered**. Our Control group is large enough to catch lifts of roughly 14% (relative) or more, so a "no effect" result wouldn't have been a fluke of small sample size. 
*(Note: with a 96/4 split, the small **Control** arm is the bottleneck — that's why power is calculated on it.)*
""")

# ───────────────────────────── STEP 4 Z-TEST ─────────────────────────────
md("""
---
## 🧪 Step 4 · Two-proportion Z-test & 95% confidence interval
**Hypotheses** &nbsp; H₀: the ad converts the same as the PSA. &nbsp; H₁: the conversion rates differ.

| Term | Plain meaning |
|---|---|
| **Absolute lift** | Ad rate − PSA rate, in percentage points |
| **Relative lift** | Absolute lift ÷ PSA rate — "% better than baseline" |
| **Z-statistic** | How many "standard errors" apart the two rates are (bigger = stronger evidence) |
| **p-value** | If the ad did *nothing*, the chance of seeing a gap this big by luck |
| **95% CI** | The range of lifts that are plausible given our data. If it **excludes 0**, the result is significant |
""")
code('''
zt = engine.ztest()
tbl = pd.DataFrame({
    "Control (PSA)": [f"{zt['n_control']:,}", f"{zt['conv_control']:.3%}"],
    "Treatment (Ad)": [f"{zt['n_treatment']:,}", f"{zt['conv_treatment']:.3%}"]},
    index=["Users", "Conversion rate"])
display(tbl)

res = pd.Series({
    "Absolute lift": f"+{zt['abs_lift']*100:.3f} percentage points",
    "  95% CI (absolute)": f"[{zt['ci_abs_low']*100:+.3f} , {zt['ci_abs_high']*100:+.3f}] pp",
    "Relative lift": f"+{zt['rel_lift']:.1%}",
    "  95% CI (relative)": f"[{zt['ci_rel_low']:+.1%} , {zt['ci_rel_high']:+.1%}]",
    "Z-statistic": f"{zt['z_stat']:.2f}",
    "p-value": f"{zt['p_value']:.2e}",
    "Significant at 5%?": "YES ✔" if zt["p_value"] < .05 else "NO ✖"}, name="Result")
display(res.to_frame())

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.25]})
# left: conversion rates with their own CIs
for i, (name, p_, n_, col) in enumerate([("Control (PSA)", zt["conv_control"], zt["n_control"], CTRL),
                                         ("Treatment (Ad)", zt["conv_treatment"], zt["n_treatment"], TREAT)]):
    se = np.sqrt(p_ * (1 - p_) / n_)
    axes[0].bar(i, p_, color=col, width=.55, yerr=1.96 * se, capsize=7, error_kw={"lw": 2, "ecolor": INK})
    axes[0].text(i, p_ + 1.96 * se + .0006, f"{p_:.2%}", ha="center", fontweight="bold")
axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(["Control (PSA)", "Treatment (Ad)"]); axes[0].yaxis.set_major_formatter(pct)
axes[0].set_ylim(0, .035); axes[0].set_title("Conversion rate (±95% CI)")
# right: the lift CI against zero
lo, hi, mid = zt["ci_abs_low"], zt["ci_abs_high"], zt["abs_lift"]
axes[1].axvspan(-.004, 0, color=BAD, alpha=.08); axes[1].axvline(0, color=BAD, lw=2, ls="--")
axes[1].errorbar(mid, 0, xerr=[[mid - lo], [hi - mid]], fmt="o", color=TREAT, ms=11, lw=4, capsize=9)
axes[1].text(mid, .22, f"+{mid*100:.2f} pp", ha="center", fontweight="bold", color=TREAT, fontsize=13)
axes[1].text(lo, -.3, f"{lo*100:+.2f}", ha="center", fontsize=9.5); axes[1].text(hi, -.3, f"{hi*100:+.2f}", ha="center", fontsize=9.5)
axes[1].text(-.0018, .55, "no effect\\nor worse", color=BAD, ha="center", fontsize=9.5)
axes[1].set_ylim(-.6, .8); axes[1].set_xlim(-.004, .0125); axes[1].set_yticks([])
axes[1].xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=1)); axes[1].set_title("Absolute lift with 95% CI")
axes[1].set_xlabel("Treatment − Control (percentage points)")
plt.tight_layout(); save("03_ztest_lift"); plt.show()
''')
md("""
✅ **Verdict:** the ad group converts **significantly more** than the PSA group. The confidence interval sits entirely to the right of zero, so luck is a very unlikely explanation. 
**But** — a headline number can still mislead if it was driven by a short-lived burst. Step 5 checks exactly that.
""")

# ───────────────────────────── STEP 5 NOVELTY ─────────────────────────────
md("""
---
## 🕰️ Step 5 · Novelty-effect & time diagnostics
**The danger:** users click shiny new things out of curiosity. That *novelty effect* inflates early results, then fades. 
If we only looked at the overall average we'd promise leadership a number the business will never see again.

**What we check:** (a) daily lift, (b) cumulative lift & p-value as data accumulates — a real effect **flattens out**, a novelty effect **keeps sliding**.
""")
code('''
SQL_LABEL = "test day" if TIME_COL == "test day" else "most ads day"
traj = engine.trajectory(TIME_COL)
x = np.arange(len(traj))
fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))

# (a) daily lift with CI
ax = axes[0]
yerr = [traj["daily_lift"] - traj["daily_ci_low"], traj["daily_ci_high"] - traj["daily_lift"]]
ax.bar(x, traj["daily_lift"], color=[TREAT if v > 0 else BAD for v in traj["daily_lift"]], alpha=.85, width=.65)
ax.errorbar(x, traj["daily_lift"], yerr=yerr, fmt="none", ecolor=INK, lw=1, capsize=3)
ax.axhline(0, color=INK, lw=1); ax.yaxis.set_major_formatter(pct)
ax.set_xticks(x); ax.set_xticklabels(traj["period"], rotation=0 if len(traj) < 10 else 90, fontsize=9)
ax.set_title("Daily lift (±95% CI)"); ax.set_xlabel(SQL_LABEL)

# (b) cumulative lift with CI band
ax = axes[1]
ax.fill_between(x, traj["cum_ci_low"], traj["cum_ci_high"], color=TREAT, alpha=.18, label="95% CI")
ax.plot(x, traj["cum_lift"], color=TREAT, lw=2.8, marker="o", ms=4, label="Cumulative lift")
ax.axhline(zt["abs_lift"], color=ACCENT, ls="--", lw=1.6, label=f"Final: +{zt['abs_lift']:.2%}")
ax.axhline(0, color=INK, lw=1); ax.yaxis.set_major_formatter(pct)
ax.set_xticks(x); ax.set_xticklabels(traj["period"], rotation=0 if len(traj) < 10 else 90, fontsize=9)
ax.set_title("Cumulative lift: settles down?"); ax.set_xlabel(SQL_LABEL); ax.legend(frameon=False)

# (c) cumulative p-value
ax = axes[2]
ax.semilogy(x, np.maximum(traj["cum_p"], 1e-16), color=GOOD, lw=2.8, marker="o", ms=4)
ax.axhline(.05, color=BAD, ls="--", lw=1.6); ax.text(len(x) - 1, .09, "p = 0.05", color=BAD, fontsize=9.5, ha="right")
ax.set_xticks(x); ax.set_xticklabels(traj["period"], rotation=0 if len(traj) < 10 else 90, fontsize=9)
ax.set_title("Cumulative p-value (log scale)"); ax.set_xlabel(SQL_LABEL)
plt.tight_layout(); save("04_novelty_trajectory"); plt.show()
''')
code('''
nov = engine.novelty_audit(TIME_COL)
audit = pd.DataFrame({
    "Period": [f"Early ({nov['early_periods'][0]}–{nov['early_periods'][-1]})", f"Late ({nov['late_periods'][0]}–{nov['late_periods'][-1]})"],
    "Lift": [f"+{nov['early_lift']:.2%}", f"+{nov['late_lift']:.2%}"]}).set_index("Period")
display(audit)
print(f"Lift retention (late ÷ early) : {nov['lift_retention']:.0%}")
print(f"Late-period lift p-value      : {nov['late_p_value']:.2e}   95% CI = [{nov['late_ci'][0]:+.2%}, {nov['late_ci'][1]:+.2%}]")
print(f"Early vs Late difference p    : {nov['early_vs_late_p']:.4f}")
print("Novelty effect flagged        :", "YES ⚠️" if nov["novelty_flag"] else "no")
print("Late lift still significant   :", "YES ✔" if nov["late_lift_still_significant"] else "NO ✖")
''')
md("""
🔎 **How to read these charts**
* **Daily lift** – the first days show a big jump that shrinks over time.
* **Cumulative lift** – starts high and slides down before **flattening**. A flat line = the effect has stabilised.
* **Cumulative p-value** – significant from day one. Note that *significance alone didn't tell us the lift was fading* — the **size** of the lift did.

⚠️ **Takeaway:** the ad is genuinely better than the PSA, **but the honest expectation for the future is the lower late-period number, not the flattering overall average.**
""")
code('''
# Extra exposure segments from SQL: day-of-week, peak hours, frequency quartiles
run_sql_file("03_conversion_aggregations.sql", show_sql=False)
''')

md("""
### 📊 Segmented analysis (Python) — *who* responds to the ad?
For each segment we recompute the lift **with its own confidence interval**, so we only trust segments whose interval is clear of zero.
""")
code('''
# --- ad frequency quartiles ---
q_edges = data["total ads"].quantile([0, .25, .5, .75, 1]).round().astype(int).tolist()
q_labels = [f"Q{i+1}\\n({q_edges[i]}–{q_edges[i+1]} ads)" for i in range(4)]
seg_freq = engine.segment("total ads", bins=4, labels=q_labels)
# --- day of week ---
seg_dow = engine.segment("most ads day").reindex(WEEKDAYS)
# --- hour of day ---
seg_hr = engine.segment("most ads hour")

def lift_bars(ax, seg, title, rot=0):
    xs = np.arange(len(seg)); lift = seg["abs_lift"]
    sig = (seg["ci_abs_low"] > 0)
    ax.bar(xs, lift, color=[TREAT if s else CTRL for s in sig], width=.65)
    ax.errorbar(xs, lift, yerr=[lift - seg["ci_abs_low"], seg["ci_abs_high"] - lift], fmt="none", ecolor=INK, lw=1.2, capsize=3)
    ax.axhline(0, color=INK, lw=1); ax.yaxis.set_major_formatter(pct)
    ax.set_xticks(xs); ax.set_xticklabels([str(s) for s in seg.index], rotation=rot, fontsize=9); ax.set_title(title)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), gridspec_kw={"width_ratios": [1.1, 1.1, 1.8]})
lift_bars(axes[0], seg_freq, "Lift by ad-frequency quartile")
lift_bars(axes[1], seg_dow, "Lift by day of week", rot=40)
lift_bars(axes[2], seg_hr, "Lift by hour of day", rot=0)
axes[2].tick_params(axis="x", labelsize=8)
fig.text(.99, -.02, "indigo bars = 95% CI excludes 0 (clear lift)  ·  grey bars = inconclusive", ha="right", fontsize=9, color=INK)
plt.tight_layout(); save("05_segments"); plt.show()

display(seg_freq.rename(index=lambda s: s.replace("\\n", " ")).style.format({
    "n_control": "{:,.0f}", "n_treatment": "{:,.0f}", "conv_control": "{:.2%}", "conv_treatment": "{:.2%}",
    "abs_lift": "{:+.2%}", "rel_lift": "{:+.0%}", "p_value": "{:.1e}", "ci_abs_low": "{:+.2%}", "ci_abs_high": "{:+.2%}"}))
''')
md("""
**Insights**
1. **Heavy viewers drive the absolute gain.** The *relative* lift is similar in every quartile (roughly +30% to +45%), but heavy viewers already convert more, so the same relative boost adds far more conversions there (~+1.9 pp in the top quartile vs ~+0.15 pp, statistically inconclusive, for light viewers).
2. **Day-of-week and hour** segments are small slices of an already small Control group, so their intervals are wide — treat them as *hints for follow-up tests*, not conclusions.
3. ⚠️ *Caveat:* frequency is measured **after** assignment, and slicing into many segments raises the chance of a false positive — so these are **exploratory**, while Steps 2–4 are the confirmatory test.
""")

# ───────────────────────────── STEP 6 DECISION ─────────────────────────────
md("""
---
## 🚦 Step 6 · The launch decision
The engine applies a transparent rulebook, in this order:

1. **SRM failed?** → *INVALID – fix randomisation* (nothing else matters)
2. **Significantly worse?** → *ROLLBACK*
3. **Not significant?** → *ITERATE* (redesign or collect more data)
4. **Significant & positive, but the lift is gone in recent data?** → *ITERATE* (novelty)
5. **Significant, positive and still present?** → ***SHIP*** (and plan on the steady-state lift)
""")
code('''
results = engine.run_all(mde_rel=0.20, audience=1_000_000)
dec = results["decision"]; head = results["projection_headline"]; steady = results["projection_steady_state"]
col = {"SHIP": GOOD, "ITERATE": ACCENT, "ROLLBACK": BAD}.get(dec["decision"], BAD)

card = lambda t, v, s="": f"""<div style="flex:1;min-width:170px;background:#F8FAFC;border:1px solid #E2E8F0;border-radius:12px;padding:14px 16px">
<div style="font-size:11px;letter-spacing:1px;color:#64748B">{t}</div><div style="font-size:22px;font-weight:700;color:#1E293B;margin:4px 0">{v}</div><div style="font-size:12px;color:#64748B">{s}</div></div>"""
html = f"""
<div style="font-family:system-ui,Segoe UI,Arial;max-width:980px">
 <div style="background:{col};color:white;border-radius:14px;padding:20px 26px;margin-bottom:12px">
   <div style="font-size:12px;letter-spacing:2px;opacity:.9">RECOMMENDATION</div>
   <div style="font-size:38px;font-weight:800">{dec['decision']}</div>
   <div style="font-size:14px;opacity:.95;margin-top:4px">{dec['why']}</div></div>
 <div style="display:flex;gap:10px;flex-wrap:wrap;margin-bottom:10px">
   {card('RELATIVE LIFT', f"+{zt['rel_lift']:.0%}", f"95% CI {zt['ci_rel_low']:+.0%} to {zt['ci_rel_high']:+.0%}")}
   {card('ABSOLUTE LIFT', f"+{zt['abs_lift']*100:.2f} pp", f"95% CI {zt['ci_abs_low']*100:+.2f} to {zt['ci_abs_high']*100:+.2f}")}
   {card('P-VALUE', f"{zt['p_value']:.1e}", f"Z = {zt['z_stat']:.2f}")}
   {card('SRM CHECK', 'PASS' if not results['srm']['srm_detected'] else 'FAIL', f"p = {results['srm']['p_value']:.2f}")}
   {card('POWER', 'ADEQUATE' if results['power']['is_adequately_powered'] else 'LOW', f"detects ≥{results['power']['smallest_detectable_rel_lift']:.0%} lift")}
 </div>
 <div style="display:flex;gap:10px;flex-wrap:wrap">
   {card('NOVELTY AUDIT', 'FADING' if nov['novelty_flag'] else 'STABLE', f"late lift keeps {nov['lift_retention']:.0%} of early lift")}
   {card('PER 1M USERS · HEADLINE', f"+{head['incremental_conversions']:,.0f}", 'extra conversions (overall avg)')}
   {card('PER 1M USERS · STEADY STATE', f"+{steady['incremental_conversions']:,.0f}", f"realistic range {steady['low_95']:,.0f}–{steady['high_95']:,.0f}")}
 </div></div>"""
display(HTML(html))
''')
code('''
# One-picture executive summary
fig = plt.figure(figsize=(13, 4.6)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.5, 1.1])
ax = fig.add_subplot(gs[0]); ax.bar(["Control\\n(PSA)", "Treatment\\n(Ad)"], [zt["conv_control"], zt["conv_treatment"]], color=[CTRL, TREAT], width=.55)
for i, v in enumerate([zt["conv_control"], zt["conv_treatment"]]): ax.text(i, v + .0004, f"{v:.2%}", ha="center", fontweight="bold")
ax.set_ylim(0, .032); ax.yaxis.set_major_formatter(pct); ax.set_title("Overall conversion")
ax = fig.add_subplot(gs[1]); ax.fill_between(x, traj["cum_ci_low"], traj["cum_ci_high"], color=TREAT, alpha=.18)
ax.plot(x, traj["cum_lift"], color=TREAT, lw=3, marker="o", ms=4); ax.axhline(nov["late_lift"], color=GOOD, ls="--", lw=1.8)
ax.text(len(x) - 1, nov["late_lift"] - .0017, f"steady state ≈ +{nov['late_lift']:.2%}", color=GOOD, ha="right", fontweight="bold")
ax.axhline(0, color=INK, lw=1); ax.yaxis.set_major_formatter(pct); ax.set_xticks(x); ax.set_xticklabels(traj["period"], fontsize=8)
ax.set_title("Lift fades, then stabilises above zero"); ax.set_xlabel(SQL_LABEL)
ax = fig.add_subplot(gs[2]); labs = ["Headline", "Steady state"]; vals = [head["incremental_conversions"], steady["incremental_conversions"]]
lo_ = [head["incremental_conversions"] - head["low_95"], steady["incremental_conversions"] - steady["low_95"]]
hi_ = [head["high_95"] - head["incremental_conversions"], steady["high_95"] - steady["incremental_conversions"]]
ax.bar(labs, vals, color=[ACCENT, GOOD], width=.55, yerr=[lo_, hi_], capsize=7, error_kw={"lw": 2, "ecolor": INK})
for i, v in enumerate(vals): ax.text(i, v * .12, f"+{v:,.0f}", ha="center", color="white", fontweight="bold", fontsize=12)
ax.set_title("Extra conversions per 1M users"); ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
plt.suptitle(f"Decision: {dec['decision']}", x=.01, ha="left", fontsize=15, fontweight="bold", color=col, y=1.04)
plt.tight_layout(); save("06_executive_summary"); plt.show()
''')

# ───────────────────────────── WRAP UP ─────────────────────────────
md("""
---
## 📝 Takeaways, limits & next steps
**What this project demonstrates**
* **Experiment integrity first** – SQL audit for duplicates / contamination, then an SRM test *before* touching conversion numbers.
* **Statistical rigour** – power analysis, two-proportion Z-test, absolute **and** relative lift, Newcombe & log-ratio confidence intervals.
* **Business judgement** – spotting a fading novelty effect and converting statistics into a *conservative*, **decision-ready** projection.
* **Engineering** – everything packaged in a reusable `ABTestEngine` class (`ab_engine.py`) that works on any binary-metric A/B test.

**Honest limitations**
* The Control group is only 4% of traffic: it makes intervals wider than a 50/50 split would. 
* Control users saw a PSA, not "nothing", so this measures *ad vs. PSA*, not *ad vs. no ad*.
* Segment results are exploratory (multiple comparisons; frequency is post-assignment).
* The dataset here is a simulated replica — numbers will differ slightly on the real Kaggle file, but the method is identical.

**Next steps:** run a 50/50 holdout to tighten the estimate · add a CUPED variance-reduction step · monitor the first 2 weeks after launch against the steady-state projection.

<details><summary><b>📚 Mini-glossary</b></summary>

* **Control / Treatment** – the baseline experience (PSA) and the new experience (ad).
* **Conversion rate** – conversions ÷ users.
* **SRM** – the observed traffic split differs from the planned split more than chance allows.
* **Power (80%)** – chance a test detects a real effect of the planned size.
* **MDE** – Minimum Detectable Effect, the smallest lift you care about detecting.
* **p-value** – chance of a gap at least this large if the variants truly performed the same.
* **Confidence interval** – range of effect sizes consistent with the data.
* **Novelty effect** – a temporary lift caused by curiosity about something new.
</details>
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
nbf.write(nb, "notebooks/02_ab_testing_analysis.ipynb")
print("built", len(C), "cells")
