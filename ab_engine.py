"""
ab_engine.py  -  A/B Testing & Statistical Significance Engine
================================================================
One small class that answers the question every growth team asks:

        "Did the new variant REALLY win, or did we just get lucky?"

It chains the six checks a careful analyst runs, in the right order:

    1. clean()            -> remove duplicates, catch users in BOTH groups
    2. srm_check()        -> was traffic split the way we planned? (chi-square)
    3. power_analysis()   -> did we have enough users to trust the result?
    4. ztest()            -> lift, p-value and 95% confidence interval
    5. novelty_audit()    -> is the lift fading over time?
    6. decide()           -> SHIP / ITERATE / ROLLBACK (or INVALID)

Quick start
-----------
    import pandas as pd
    from ab_engine import ABTestEngine

    df = pd.read_csv("data/marketing_AB.csv")
    engine = ABTestEngine(df, group_col="test group", control="psa",
                          treatment="ad", converted_col="converted")
    print(engine.run_all()["decision"])

Command line
------------
    python ab_engine.py data/marketing_AB_simulated.csv
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportion_effectsize,
    proportions_ztest,
)

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


@dataclass
class ABTestEngine:
    """Reusable A/B test validator for a binary conversion metric."""

    df: pd.DataFrame
    group_col: str = "test group"
    control: str = "psa"
    treatment: str = "ad"
    converted_col: str = "converted"
    user_col: Optional[str] = "user id"
    time_col: Optional[str] = None          # e.g. "test day"; None -> no time audit
    alpha: float = 0.05                     # significance level
    power: float = 0.80                     # 1 - beta
    srm_alpha: float = 0.01                 # SRM is flagged below this p-value
    expected_split: Optional[dict] = None   # e.g. {"ad": 0.96, "psa": 0.04}
    clean_log: dict = field(default_factory=dict, init=False)

    # ------------------------------------------------------------------ #
    # 1. DATA HYGIENE
    # ------------------------------------------------------------------ #
    def clean(self) -> pd.DataFrame:
        """Drop duplicate users and users seen in both groups (contamination)."""
        d = self.df.copy()
        d[self.converted_col] = d[self.converted_col].astype(int)
        log = {"rows_in": len(d), "null_cells": int(d.isna().sum().sum())}

        if self.user_col and self.user_col in d.columns:
            groups_per_user = d.groupby(self.user_col)[self.group_col].nunique()
            contaminated = groups_per_user[groups_per_user > 1].index
            log["contaminated_users"] = int(len(contaminated))
            d = d[~d[self.user_col].isin(contaminated)]
            before = len(d)
            d = d.drop_duplicates(subset=self.user_col, keep="first")
            log["duplicate_rows_removed"] = before - len(d)
        d = d.dropna(subset=[self.group_col, self.converted_col])
        log["rows_out"] = len(d)
        self.clean_log = log
        self.data = d
        return d

    def _counts(self) -> dict:
        d = self.data
        out = {}
        for name, grp in [("c", self.control), ("t", self.treatment)]:
            sub = d[d[self.group_col] == grp][self.converted_col]
            out[f"n_{name}"], out[f"x_{name}"] = int(len(sub)), int(sub.sum())
            out[f"p_{name}"] = float(sub.mean())
        return out

    # ------------------------------------------------------------------ #
    # 2. SAMPLE RATIO MISMATCH
    # ------------------------------------------------------------------ #
    def srm_check(self, expected_split: Optional[dict] = None) -> dict:
        """Chi-square goodness-of-fit: did we get the traffic split we planned?
        If p < 0.01 the randomisation is probably broken -> do NOT trust results."""
        split = expected_split or self.expected_split or {self.control: 0.5, self.treatment: 0.5}
        observed = self.data[self.group_col].value_counts()
        groups = list(split)
        obs = np.array([observed.get(g, 0) for g in groups])
        exp = np.array([split[g] for g in groups]) * obs.sum()
        chi2, p = stats.chisquare(obs, exp)
        return {
            "observed": dict(zip(groups, obs.tolist())),
            "expected": dict(zip(groups, exp.round(1).tolist())),
            "observed_share": dict(zip(groups, (obs / obs.sum()).round(4).tolist())),
            "chi2": float(chi2), "p_value": float(p),
            "srm_detected": bool(p < self.srm_alpha),
        }

    # ------------------------------------------------------------------ #
    # 3. POWER ANALYSIS
    # ------------------------------------------------------------------ #
    def power_analysis(self, mde_rel: float = 0.20, baseline: Optional[float] = None) -> dict:
        """How many users do we need to detect a `mde_rel` relative lift?
        Handles unequal splits (e.g. 96/4) through the `ratio` argument."""
        c = self._counts()
        p0 = baseline if baseline is not None else c["p_c"]
        p1 = p0 * (1 + mde_rel)
        es = proportion_effectsize(p1, p0)                    # Cohen's h
        ratio = c["n_t"] / c["n_c"]                           # treatment per control user
        solver = NormalIndPower()
        n_ctrl = solver.solve_power(es, alpha=self.alpha, power=self.power, ratio=ratio)
        achieved = solver.power(proportion_effectsize(c["p_t"], c["p_c"]),
                                nobs1=c["n_c"], alpha=self.alpha, ratio=ratio)
        # smallest effect (Cohen's h) our actual sample could detect at 80% power
        h_min = solver.solve_power(nobs1=c["n_c"], alpha=self.alpha, power=self.power, ratio=ratio)
        mde_abs_actual = self._h_to_abs_lift(h_min, p0)
        return {
            "baseline_p0": float(p0), "target_mde_rel": mde_rel, "target_mde_abs": float(p1 - p0),
            "required_n_control": int(np.ceil(n_ctrl)),
            "required_n_treatment": int(np.ceil(n_ctrl * ratio)),
            "actual_n_control": c["n_c"], "actual_n_treatment": c["n_t"],
            "is_adequately_powered": bool(c["n_c"] >= n_ctrl),
            "achieved_power_at_observed_lift": float(achieved),
            "smallest_detectable_abs_lift": mde_abs_actual,
            "smallest_detectable_rel_lift": float(mde_abs_actual / p0),
        }

    @staticmethod
    def _h_to_abs_lift(h: float, p0: float) -> float:
        """Invert Cohen's h: find p1 such that 2*asin(sqrt(p1)) - 2*asin(sqrt(p0)) = h."""
        p1 = np.sin((h + 2 * np.arcsin(np.sqrt(p0))) / 2) ** 2
        return float(p1 - p0)

    def required_sample_curve(self, mde_rels=None, baseline: Optional[float] = None) -> pd.DataFrame:
        """Control-arm sample size needed for a range of MDEs (for plotting)."""
        mde_rels = mde_rels if mde_rels is not None else np.arange(0.05, 0.61, 0.025)
        rows = [{"mde_rel": m, "n_control": self.power_analysis(m, baseline)["required_n_control"]}
                for m in mde_rels]
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ #
    # 4. TWO-PROPORTION Z-TEST + CONFIDENCE INTERVALS
    # ------------------------------------------------------------------ #
    @staticmethod
    def _test(x_t, n_t, x_c, n_c, alpha=0.05) -> dict:
        p_t, p_c = x_t / n_t, x_c / n_c
        z, p = proportions_ztest([x_t, x_c], [n_t, n_c], alternative="two-sided")
        lo, hi = confint_proportions_2indep(x_t, n_t, x_c, n_c, compare="diff",
                                            method="newcomb", alpha=alpha)
        rlo, rhi = confint_proportions_2indep(x_t, n_t, x_c, n_c, compare="ratio",
                                              method="log-adjusted", alpha=alpha)
        return {
            "n_control": n_c, "n_treatment": n_t, "conv_control": p_c, "conv_treatment": p_t,
            "abs_lift": p_t - p_c, "rel_lift": (p_t - p_c) / p_c if p_c else np.nan,
            "z_stat": float(z), "p_value": float(p),
            "ci_abs_low": float(lo), "ci_abs_high": float(hi),
            "ci_rel_low": float(rlo - 1), "ci_rel_high": float(rhi - 1),
        }

    def ztest(self, data: Optional[pd.DataFrame] = None) -> dict:
        d = self.data if data is None else data
        g, y = d[self.group_col], d[self.converted_col]
        t, c = y[g == self.treatment], y[g == self.control]
        return self._test(int(t.sum()), len(t), int(c.sum()), len(c), self.alpha)

    # ------------------------------------------------------------------ #
    # 5. TIME + SEGMENT ANALYSIS
    # ------------------------------------------------------------------ #
    def _ordered_times(self, col):
        vals = self.data[col].dropna().unique()
        if set(vals) <= set(WEEKDAYS):
            return [d for d in WEEKDAYS if d in vals]
        return sorted(vals)

    def trajectory(self, time_col: Optional[str] = None) -> pd.DataFrame:
        """Daily AND cumulative lift / p-value as the test accumulates data."""
        col = time_col or self.time_col
        if col is None:
            raise ValueError("Pass time_col (e.g. 'test day') to build a trajectory.")
        rows = []
        times = self._ordered_times(col)
        for i, t in enumerate(times):
            day = self.data[self.data[col] == t]
            cum = self.data[self.data[col].isin(times[: i + 1])]
            r_day, r_cum = self.ztest(day), self.ztest(cum)
            rows.append({
                "period": t, "daily_lift": r_day["abs_lift"], "daily_p": r_day["p_value"],
                "cum_lift": r_cum["abs_lift"], "cum_rel_lift": r_cum["rel_lift"],
                "cum_p": r_cum["p_value"], "cum_ci_low": r_cum["ci_abs_low"],
                "cum_ci_high": r_cum["ci_abs_high"], "cum_n": r_cum["n_control"] + r_cum["n_treatment"],
                "daily_conv_c": r_day["conv_control"], "daily_conv_t": r_day["conv_treatment"],
                "daily_ci_low": r_day["ci_abs_low"], "daily_ci_high": r_day["ci_abs_high"],
            })
        return pd.DataFrame(rows)

    def novelty_audit(self, time_col: Optional[str] = None, early_frac: float = 0.25,
                      late_frac: float = 0.5) -> dict:
        """Compare lift in the first ~25% of days vs the last ~50% of days.
        A real effect stays put; a novelty effect fades."""
        col = time_col or self.time_col
        times = self._ordered_times(col)
        k_early = max(1, int(round(len(times) * early_frac)))
        k_late = max(1, int(round(len(times) * late_frac)))
        early = self.ztest(self.data[self.data[col].isin(times[:k_early])])
        late = self.ztest(self.data[self.data[col].isin(times[-k_late:])])
        # is early lift significantly bigger than late lift?  (z-test on difference of lifts)
        se = np.sqrt(self._se(early) ** 2 + self._se(late) ** 2)
        z_diff = (early["abs_lift"] - late["abs_lift"]) / se
        p_diff = 2 * (1 - stats.norm.cdf(abs(z_diff)))
        retention = late["abs_lift"] / early["abs_lift"] if early["abs_lift"] else np.nan
        return {
            "early_periods": [int(t) if not isinstance(t, str) else t for t in times[:k_early]],
            "late_periods": [int(t) if not isinstance(t, str) else t for t in times[-k_late:]],
            "early_lift": early["abs_lift"], "late_lift": late["abs_lift"],
            "late_p_value": late["p_value"], "late_ci": (late["ci_abs_low"], late["ci_abs_high"]),
            "lift_retention": retention, "early_vs_late_p": float(p_diff),
            "novelty_flag": bool(p_diff < self.alpha and retention < 0.8),
            "late_lift_still_significant": bool(late["p_value"] < self.alpha and late["abs_lift"] > 0),
        }

    @staticmethod
    def _se(res: dict) -> float:
        return (res["ci_abs_high"] - res["ci_abs_low"]) / (2 * 1.96)

    def segment(self, by, bins: Optional[int] = None, labels=None) -> pd.DataFrame:
        """Conversion + lift + p-value + CI inside every segment of `by`.
        `bins=4` splits a numeric column into quartiles (e.g. ad frequency)."""
        d = self.data.copy()
        key = by
        if bins:
            key = f"{by}_bucket"
            d[key] = pd.qcut(d[by], bins, duplicates="drop", labels=labels)
        rows = []
        for seg, sub in d.groupby(key, observed=True):
            r = self.ztest(sub)
            r["segment"] = seg
            rows.append(r)
        out = pd.DataFrame(rows).set_index("segment")
        return out[["n_control", "n_treatment", "conv_control", "conv_treatment", "abs_lift",
                    "rel_lift", "p_value", "ci_abs_low", "ci_abs_high"]]

    # ------------------------------------------------------------------ #
    # 6. DECISION + PROJECTION
    # ------------------------------------------------------------------ #
    def project_incremental(self, audience: int = 1_000_000, lift: Optional[float] = None,
                            ci: Optional[tuple] = None) -> dict:
        """Extra conversions if the winner is rolled out to `audience` users.
        Pass `lift` and `ci` (abs-lift bounds) to project from a different period."""
        res = self.ztest()
        lift = res["abs_lift"] if lift is None else lift
        lo, hi = ci if ci is not None else (res["ci_abs_low"], res["ci_abs_high"])
        return {
            "audience": audience, "assumed_abs_lift": float(lift),
            "incremental_conversions": float(lift * audience),
            "low_95": float(lo * audience), "high_95": float(hi * audience),
        }

    def decide(self, results: dict) -> dict:
        """Plain-English rule book. Order matters: integrity first, then evidence."""
        z, srm = results["ztest"], results["srm"]
        nov = results.get("novelty")
        if srm["srm_detected"]:
            return {"decision": "INVALID - FIX RANDOMISATION",
                    "why": f"Sample Ratio Mismatch (p={srm['p_value']:.2g}). Results cannot be trusted."}
        sig = z["p_value"] < self.alpha
        if sig and z["abs_lift"] < 0:
            return {"decision": "ROLLBACK", "why": "Treatment is significantly WORSE than control."}
        if not sig:
            return {"decision": "ITERATE",
                    "why": "No statistically significant difference (CI includes 0). "
                           "Redesign the variant or collect more data."}
        if nov and nov["novelty_flag"] and not nov["late_lift_still_significant"]:
            return {"decision": "ITERATE", "why": "Early win was a novelty spike; late lift is not significant."}
        note = ""
        if nov and nov["novelty_flag"]:
            note = (f" Lift faded from {nov['early_lift']:.2%} early to {nov['late_lift']:.2%} late, "
                    f"so plan on the lower steady-state number.")
        return {"decision": "SHIP",
                "why": f"Significant positive lift (p={z['p_value']:.2g}) and the effect is still "
                       f"present in the latest data.{note}"}

    def run_all(self, mde_rel: float = 0.20, audience: int = 1_000_000) -> dict:
        """Run the full pipeline and return one tidy dictionary."""
        self.clean()
        res = {"clean_log": self.clean_log, "srm": self.srm_check()}
        res["power"] = self.power_analysis(mde_rel)
        res["ztest"] = self.ztest()
        if self.time_col:
            res["novelty"] = self.novelty_audit()
        res["decision"] = self.decide(res)
        steady = res["novelty"]["late_lift"] if self.time_col else None
        res["projection_headline"] = self.project_incremental(audience)
        if steady is not None:
            res["projection_steady_state"] = self.project_incremental(
                audience, steady, res["novelty"]["late_ci"])
        return res


# ---------------------------------------------------------------------- #
def main(path: str) -> None:
    df = pd.read_csv(path)
    time_col = "test day" if "test day" in df.columns else None
    # The planned design of this experiment: 96% see the Ad, 4% see the PSA.
    eng = ABTestEngine(df, time_col=time_col, expected_split={"ad": 0.96, "psa": 0.04})
    for k, v in eng.run_all().items():
        print(f"\n== {k.upper()} ==")
        print(v)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/marketing_AB_simulated.csv")
