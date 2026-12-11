"""
generate_data.py
----------------
Builds a SIMULATED replica of the Kaggle "Marketing A/B Testing" dataset
(faridoonkhan/marketing-ab-testing) so the whole project runs end-to-end
even without internet / a Kaggle login.

It copies the real dataset's schema and headline numbers:
    * 588,101 users, 96% see the Ad (Treatment) / 4% see a PSA (Control)
    * conversion  ~1.8% (PSA)  vs  ~2.55% (Ad)
    * heavy-tailed "total ads" (median ~13, a few users see 1000+)

ONE extra column, `test day` (1-14), is simulated because the original file has
no calendar date. It lets us demonstrate the novelty-effect audit.
We deliberately bake in a mild novelty bump on days 1-3 that fades out.

>>> To use the REAL data: download marketing_AB.csv from Kaggle and save it as
    data/marketing_AB.csv. Every other file in this project works unchanged.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def generate(n=588_101, p_psa=0.04, n_days=14, seed=42,
             target_psa=0.0179, target_ad=0.0255, novelty_extra=0.45, tau=2.5):
    rng = np.random.default_rng(seed)

    # --- 1. random assignment (96% Ad / 4% PSA, like the real experiment) ---
    is_psa = rng.random(n) < p_psa

    # --- 2. user behaviour features ---
    ads = np.clip(np.round(rng.lognormal(np.log(13), 1.15, n)), 1, 2065).astype(int)
    test_day = rng.integers(1, n_days + 1, n)
    day_idx = rng.choice(7, n, p=[.16, .16, .15, .14, .13, .12, .14])
    hour = rng.choice(24, n, p=_hour_weights())

    dow_eff = np.array([0.15, 0.12, 0.05, 0.0, -0.05, -0.10, -0.05])[day_idx]
    hour_eff = 0.12 * np.cos(2 * np.pi * (hour - 15) / 24)
    freq_eff = 0.9 * (np.log(ads) - np.log(13))     # more ads seen -> more likely to convert
    novelty = novelty_extra * np.exp(-(test_day - 1) / tau)   # curiosity bump that decays

    base = freq_eff + dow_eff + hour_eff

    # --- 3. calibrate intercept (control) and true effect (treatment) ---
    a = brentq(lambda x: expit(x + base).mean() - target_psa, -12, 0)
    d = brentq(lambda x: expit(a + x + novelty + base).mean() - target_ad, 0, 3)

    p = expit(a + base + np.where(is_psa, 0.0, d + novelty))
    converted = rng.random(n) < p

    df = pd.DataFrame({
        "Unnamed: 0": np.arange(n),
        "user id": rng.permutation(np.arange(900_000, 900_000 + n * 2))[:n],
        "test group": np.where(is_psa, "psa", "ad"),
        "converted": converted,
        "total ads": ads,
        "most ads day": [DAYS[i] for i in day_idx],
        "most ads hour": hour,
        "test day": test_day,          # <- simulated, NOT in the Kaggle original
    })
    return df


def _hour_weights():
    h = np.arange(24)
    w = 1.0 + 0.9 * np.cos(2 * np.pi * (h - 15) / 24) ** 2 * (h >= 8) + 0.05
    return w / w.sum()


if __name__ == "__main__":
    out = Path(__file__).parent / "data" / "marketing_AB_simulated.csv"
    out.parent.mkdir(exist_ok=True)
    df = generate()
    df.to_csv(out, index=False)
    print(f"Saved {len(df):,} rows -> {out}")
    print(df.groupby("test group")["converted"].agg(["size", "mean"]))
