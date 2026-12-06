"""Deterministic synthetic banking-style data for offline demonstration only."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit


def make_synthetic_bank_marketing(n_rows: int = 1800, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    jobs = np.array(["admin.", "blue-collar", "technician", "services", "management", "retired", "student", "entrepreneur"])
    marital = np.array(["married", "single", "divorced"])
    education = np.array(["university.degree", "high.school", "professional.course", "basic.9y", "basic.4y"])
    contact = np.array(["cellular", "telephone"])
    months = np.array(["may", "jun", "jul", "aug", "sep", "oct", "nov"])
    days = np.array(["mon", "tue", "wed", "thu", "fri"])
    age = np.clip(rng.normal(40, 11, n_rows).round(), 18, 90).astype(int)
    job = rng.choice(jobs, n_rows)
    marital_status = rng.choice(marital, n_rows)
    edu = rng.choice(education, n_rows)
    default = rng.choice(["no", "yes", "unknown"], n_rows, p=[.78, .02, .20])
    housing = rng.choice(["no", "yes"], n_rows)
    loan = rng.choice(["no", "yes"], n_rows, p=[.85, .15])
    contact_type = rng.choice(contact, n_rows, p=[.72, .28])
    month = rng.choice(months, n_rows, p=[.28, .12, .13, .14, .08, .10, .15])
    day = rng.choice(days, n_rows)
    campaign = np.clip(rng.poisson(2, n_rows) + 1, 1, 12)
    pdays = np.where(rng.random(n_rows) < .88, 999, rng.integers(1, 28, n_rows))
    previous = np.where(pdays == 999, 0, rng.integers(1, 4, n_rows))
    poutcome = np.where(pdays == 999, "nonexistent", rng.choice(["success", "failure"], n_rows))
    emp = rng.choice([-1.8, -.1, 1.1, 1.4], n_rows)
    cpi = rng.normal(93.2, .6, n_rows).round(3)
    cci = rng.normal(-40, 4, n_rows).round(1)
    euribor = rng.normal(2.5, 1.4, n_rows).clip(.6, 5).round(3)
    employed = rng.normal(5100, 70, n_rows).round(1)
    duration = np.clip(rng.gamma(2.2, 95, n_rows).round(), 20, 1400).astype(int)
    logit = (-1.40 + 2.50 * (poutcome == "success") + .85 * (job == "retired") + .70 * (job == "student")
             + .60 * (month == "sep") + .45 * (month == "oct") - .45 * (campaign > 3)
             - .45 * (euribor > 3.8) + .40 * (contact_type == "cellular") - .30 * (housing == "yes")
             + .35 * (age > 58) + .30 * (edu == "university.degree") + rng.normal(0, .30, n_rows))
    y = np.where(rng.random(n_rows) < expit(logit), "yes", "no")
    frame = pd.DataFrame({
        "age": age, "job": job, "marital": marital_status, "education": edu, "default": default,
        "housing": housing, "loan": loan, "contact": contact_type, "month": month, "day_of_week": day,
        "duration": duration, "campaign": campaign, "pdays": pdays, "previous": previous,
        "poutcome": poutcome, "emp.var.rate": emp, "cons.price.idx": cpi, "cons.conf.idx": cci,
        "euribor3m": euribor, "nr.employed": employed, "y": y
    })
    for column in ["age", "job", "education", "default", "housing"]:
        mask = rng.random(n_rows) < .012
        frame.loc[mask, column] = np.nan
    return frame


def save_demo_dataset(path: str | Path, n_rows: int = 1800, random_state: int = 42) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    make_synthetic_bank_marketing(n_rows, random_state).to_csv(path, sep=";", index=False)
    return path
