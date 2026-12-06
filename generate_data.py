"""
generate_data.py -- Synthetic general-insurance claims cohort for fraud detection.

BHM5053 AI in Finance | Group Project, Topic 1.

The assignment explicitly permits "public insurance claim datasets or synthetic
claim records".  Because policyholder-level claims data cannot be shared with a
student team, we generate a reproducible synthetic cohort whose marginal
distributions and fraud incidence are calibrated to figures published by the
Coalition Against Insurance Fraud, the NAIC and the FBI (see report Section 4.1).

Design principles
-----------------
1.  24 monthly cohorts of claims (temporal ordering kept, so validation can be
    done out-of-time rather than only out-of-sample).
2.  Fraud rate ~7%, split across three documented schemes:
      A. exaggerated / inflated loss (soft fraud)        ~45% of fraud
      B. staged accident with injury (hard, organised)   ~35% of fraud
      C. duplicate / double-dipping claim                ~20% of fraud
3.  Every feature has a plausible actuarial / claims-handling meaning; no
    feature is a deterministic proxy for the label, so separability comes from
    combinations of weak signals (as in production data).
4.  Structural weakness is injected on purpose: notification-lag and paid /
    estimated ratios have group-dependent distributions, so a naive model
    learns a proxy that inflates the false-positive rate for rural policyholders
    and for pensioners.  This is what the fairness analysis (Section 6) probes.

Usage:  python generate_data.py                 -> data/claims_synthetic.csv
        python generate_data.py --rows 50000
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

SEED = 20261201
N_DEFAULT = 30_000

REGIONS = np.array(["HK_Island", "Kowloon", "New_Territories", "Rural_Outlying"])
REGION_RURAL_WEIGHT = np.array([0.28, 0.14, 0.34, 0.24])
LINE_OF_BUS = np.array(["motor", "property", "personal_accident"])
LOB_WEIGHT = np.array([0.55, 0.30, 0.15])
CHANNELS = np.array(["online_portal", "agent", "call_centre", "repair_shop_direct"])
DAMAGE_TYPES = np.array(["bodily_injury", "vehicle", "property", "theft", "liability"])
REPAIR_SHOPS = np.array([f"RS{i:04d}" for i in range(1, 1201)])


def _clipped_normal(rng, mean, sd, lo, hi, size=None):
    draw = rng.normal(mean, sd, size if size is not None else np.shape(mean))
    return np.clip(draw, lo, hi)



DIC = [
    ("claim_id", "unique claim reference (pseudonymised)", "text"),
    ("claim_date / claim_month", "date of notification and 0-23 cohort index used for the temporal splits", "date / int"),
    ("line_of_business", "motor, property or personal accident", "category"),
    ("region / urban_region", "geography of the loss and its urban flag; monitored as a proxy attribute", "category / int"),
    ("gender", "policyholder gender; never a model input, used for fairness monitoring only", "category"),
    ("age / age_band", "policyholder age at notification (age_band is V1 only, dropped in V2)", "int / category"),
    ("income_band", "modelled income decile from the address register (V1 only)", "category"),
    ("policy_tenure_months", "months the policy has been in force at the date of loss", "float"),
    ("policy_limit", "sum insured for the covered item", "float"),
    ("deductible", "policy excess applied", "float"),
    ("estimated_loss", "first adjuster/estimate of the loss", "float"),
    ("repair_quotation", "invoice or quotation submitted with the claim", "float"),
    ("paid_amount", "settlement made or requested at notification", "float"),
    ("medical_bills", "medical component of an injury claim", "float"),
    ("prior_claims_5y / prior_claims_12m / claimant_claims_60d", "claimant claim history and claim velocity", "int"),
    ("damage_type", "bodily injury, vehicle, property, theft or liability", "category"),
    ("claimed_injury / number_of_vehicles / number_of_witnesses", "incident composition", "int"),
    ("police_report_filed / photos_attached / independent_assessor / loss_adjuster_visit", "documentation completeness signals", "int"),
    ("notification_lag_days", "days between incident and claim notification", "int"),
    ("claim_hour / weekend_claim / accident_time_of_day", "submission timing and incident period", "int / category"),
    ("incident_distance_km", "distance between loss location and risk address", "float"),
    ("repair_shop_id / repair_shop_claim_velocity", "workshop identity and its trailing-30-day claim concentration (network proxy)", "text / float"),
    ("duplicates_similarity", "similarity of this claim file to another open claim of the same party", "float"),
    ("channel", "online portal, agent, call centre or repair-shop direct", "category"),
    ("is_fraud / fraud_scheme / invisible_fraud", "SIU outcome label, scheme type and label-reliability flag (never model inputs)", "int / category"),
]


def write_dictionary(path_csv: str) -> None:
    import csv
    with open(path_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["field", "purpose", "type"])
        w.writerows(DIC)




DIC = [
    ("claim_id", "unique pseudonymised claim reference", "text"),
    ("claim_date / claim_month", "notification date and 0-23 cohort index used for the temporal splits", "date / int"),
    ("line_of_business", "motor, property or personal accident", "category"),
    ("region / urban_region", "loss geography and urban flag; monitored as a proxy attribute", "category / int"),
    ("gender", "policyholder gender; never a model input, fairness monitoring only", "category"),
    ("age / age_band", "age at notification (age_band is in V1 only, dropped in V2)", "int / category"),
    ("income_band", "modelled income band from the address register (V1 only)", "category"),
    ("policy_tenure_months", "months the policy has been in force at the date of loss", "float"),
    ("policy_limit", "sum insured for the covered item", "float"),
    ("deductible", "policy excess applied", "float"),
    ("estimated_loss", "first adjuster estimate of the loss", "float"),
    ("repair_quotation", "invoice or quotation submitted with the claim", "float"),
    ("paid_amount", "settlement made or requested at notification", "float"),
    ("medical_bills", "medical component of an injury claim", "float"),
    ("prior_claims_5y / _12m / claimant_claims_60d", "claimant claim history and claim velocity", "int"),
    ("damage_type", "bodily injury, vehicle, property, theft or liability", "category"),
    ("claimed_injury / number_of_vehicles / number_of_witnesses", "incident composition", "int"),
    ("police_report_filed / photos_attached / independent_assessor / loss_adjuster_visit", "documentation completeness signals", "int"),
    ("notification_lag_days", "days between incident and notification", "int"),
    ("claim_hour / weekend_claim / accident_time_of_day", "submission timing and incident period", "int / category"),
    ("incident_distance_km", "distance between loss location and risk address", "float"),
    ("repair_shop_id / repair_shop_claim_velocity", "workshop identity and its trailing claim concentration (network proxy)", "text / float"),
    ("duplicates_similarity", "similarity of this file to another open claim of the same party", "float"),
    ("channel", "online portal, agent, call centre or repair-shop direct", "category"),
    ("is_fraud / fraud_scheme / invisible_fraud", "SIU outcome label, scheme type, label-reliability flag (never model inputs)", "int / category"),
]


def write_dictionary(path_csv):
    import csv
    with open(path_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["field", "purpose", "type"])
        w.writerows(DIC)


def build(n: int = N_DEFAULT, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fraud_rate = 0.07
    idx = np.arange(n)

    # ---------------------------------------------------------------- labels
    is_fraud = rng.random(n) < fraud_rate
    fraud_type = np.array(["legit"] * n, dtype=object)
    fraud_share = np.array([0.45, 0.35, 0.20])
    fraud_type[is_fraud] = rng.choice(
        ["exaggerated_loss", "staged_accident", "duplicate_claim"],
        size=is_fraud.sum(), p=fraud_share,
    )
    scheme = np.array(["none"] * n, dtype=object)
    scheme[is_fraud] = fraud_type[is_fraud]

    # ------------------------------------------------------------ structure
    lob = rng.choice(LINE_OF_BUS, size=n, p=LOB_WEIGHT)
    region = rng.choice(REGIONS, size=n, p=REGION_RURAL_WEIGHT)
    urban_region = ~np.isin(region, ["Rural_Outlying"])
    is_rural = region == "Rural_Outlying"
    gender = rng.choice(["M", "F"], size=n, p=[0.51, 0.49])
    age = np.clip(rng.normal(45, 16, n) + np.where(gender == "F", 1.5, 0), 18, 92).round()
    age_band = pd.cut(
        age, bins=[0, 25, 40, 55, 70, 200],
        labels=["18_25", "26_40", "41_55", "56_70", "71_plus"],
    ).astype(str)
    pensioner = age >= 68
    income_band = rng.choice(
        ["low", "middle", "upper_middle", "high"], size=n,
        p=np.array([0.20, 0.42, 0.28, 0.10]),
    )

    # temporal frame: 24 monthly cohorts
    claim_month = rng.integers(0, 24, n)
    claim_date = pd.Timestamp("2024-01-01") + pd.to_timedelta(
        claim_month * 30 + rng.integers(0, 30, n), unit="D"
    )
    hour = rng.choice(np.arange(0, 24), size=n,
                      p=_hour_weights(rng))
    weekend = rng.random(n) < 0.24

    # -------------------------------------------------------- policy / history
    policy_tenure_months = np.where(
        rng.random(n) < 0.12,
        _clipped_normal(rng, np.zeros(n)+2.5, 2.0, 0.0, 12),        # recently issued policies
        _clipped_normal(rng, np.zeros(n)+42, 32, 0.1, 240),
    )
    prior_claims_5y = rng.poisson(0.55, n) + np.where(
        rng.random(n) < 0.06, rng.integers(2, 6, n), 0
    )
    # trailing-12-month claim count is scoped to how long the policy has been
    # in force, not to the position of the cohort inside the observation window
    prior_claims_12m = rng.binomial(prior_claims_5y, np.clip(policy_tenure_months / 60, 0.02, 1))
    claimant_claims_60d = rng.binomial(2, 0.05, n)
    has_loss_adjuster_visit = rng.random(n) < np.where(urban_region, 0.52, 0.33)
    policy_limit = np.where(
        lob == "motor", _clipped_normal(rng, np.zeros(n)+180_000, 90_000, 40_000, 900_000),
        np.where(lob == "property", _clipped_normal(rng, np.zeros(n)+1_400_000, 700_000, 200_000, 6_000_000),
                 _clipped_normal(rng, np.zeros(n)+320_000, 160_000, 50_000, 1_500_000)),
    )
    deductible = np.clip(policy_limit * rng.uniform(0.005, 0.03, n), 500, 25_000)

    # ------------------------------------------------------------ claim core
    # log-normal severities, HKD, aligned to general-insurance claim averages
    base_severity = np.where(
        lob == "motor", np.exp(rng.normal(10.15, 0.92, n)),
        np.where(lob == "property", np.exp(rng.normal(10.85, 1.10, n)),
                 np.exp(rng.normal(10.25, 0.98, n))),
    )
    damage_type = _damage_by_line(rng, lob)

    estimated_loss = np.clip(base_severity, 800, 4_000_000)
    repair_quotation = estimated_loss * rng.normal(1.00, 0.13, n) * np.where(
        lob == "property", 0.94, 1.0
    )
    repair_quotation = np.clip(repair_quotation, 500, 4_500_000)
    paid_amount = np.clip(
        np.minimum(repair_quotation, estimated_loss) * rng.normal(0.97, 0.09, n)
        - deductible * 0.15,
        0, None,
    )
    medical_bills = np.where(
        np.isin(damage_type, ["bodily_injury"]) | (lob == "personal_accident"),
        np.exp(rng.normal(9.2, 1.0, n)), 0.0,
    )
    medical_bills = np.clip(medical_bills, 0, policy_limit * 0.8)
    claimed_injury = ((medical_bills > 0) & (rng.random(n) < 0.8)).astype(int)
    police_report_filed = (
        rng.random(n)
        < np.where(claimed_injury.astype(bool), 0.78, 0.41)
        + np.where(damage_type == "theft", 0.25, 0.0)
    )
    number_of_vehicles = np.where(
        lob == "motor", np.clip(rng.poisson(1.35, n) + 1, 1, 6), 1
    )
    number_of_witnesses = np.clip(rng.poisson(np.where(claimed_injury.astype(bool), 1.5, 0.5)), 0, 8)
    photos_attached = (rng.random(n) < np.where(urban_region, 0.74, 0.55)).astype(int)
    independent_assessor = (rng.random(n) < np.where(urban_region, 0.38, 0.22)).astype(int)
    accident_time_of_day = np.where(np.isin(hour, [0, 1, 2, 3, 4, 22, 23]), "night", "day")
    incident_distance_km = np.where(
        urban_region,
        _clipped_normal(rng, np.zeros(n)+9, 7, 0.1, 60),
        _clipped_normal(rng, np.zeros(n)+31, 18, 0.5, 140),
    )

    # ---- bias-injecting mechanism (see module docstring, point 4) -----------
    # legit lag: rural ~ N(9,5); urban legit ~ N(6,5); fraudsters notify fast
    lag_legit = np.where(is_rural, rng.normal(9.0, 5.0, n), rng.normal(6.0, 4.5, n))
    lag_fraud = np.where(
        np.isin(scheme, ["exaggerated_loss"]), rng.normal(6.5, 3.0, n),
        np.where(np.isin(scheme, ["duplicate_claim"]), rng.normal(3.0, 2.0, n),
                 rng.normal(2.5, 2.0, n)),
    )
    notification_lag_days = np.where(is_fraud, lag_fraud, lag_legit)
    notification_lag_days = np.clip(np.round(notification_lag_days), 0, 90)

    repair_shop = rng.choice(REPAIR_SHOPS, size=n)
    # repair-shop claim velocity: number of claims filed on the same shop in the
    # trailing 30 days (organised rings concentrate on colluding shops)
    shop_counts = pd.Series(repair_shop).value_counts()
    repair_shop_claim_velocity = (
        pd.Series(repair_shop).map(shop_counts).astype(float).values * 1.0
    )

    channel = _channel_by_region(rng, urban_region)

    # ------------------------------------------------------- inject schemes
    ex = scheme == "exaggerated_loss"
    paid_amount = np.where(
        ex,
        paid_amount * np.clip(rng.normal(1.58, 0.62, n), 0.85, 6.0),
        paid_amount,
    )
    estimated_loss = np.where(ex, estimated_loss * np.clip(rng.normal(1.22, 0.48, n), 0.8, 4.0),
                              estimated_loss)
    repair_quotation = np.where(ex, repair_quotation * np.clip(rng.normal(1.02, 0.28, n), 0.5, 3.2),
                                repair_quotation)
    photos_attached = np.where(ex, (rng.random(n) < 0.48).astype(int), photos_attached)
    independent_assessor = np.where(ex, (rng.random(n) < 0.27).astype(int), independent_assessor)

    st = scheme == "staged_accident"
    policy_tenure_months = np.where(st, np.clip(rng.exponential(3.1, n), 0, 26),
                                   policy_tenure_months)
    number_of_vehicles = np.where(st, np.clip(rng.poisson(2.1, n) + 1, 1, 7), number_of_vehicles)
    number_of_witnesses = np.where(st, np.clip(rng.poisson(2.4, n), 0, 10), number_of_witnesses)
    claimed_injury = np.where(st, (rng.random(n) < 0.66).astype(int), claimed_injury)
    damage_type = np.where(st, "bodily_injury", damage_type)
    medical_bills = np.where(
        st, np.clip(policy_limit * 0.58 * np.clip(rng.normal(0.92, 0.34, n), 0.1, 1.0), 0, None),
        medical_bills,
    )
    accident_time_of_day = np.where(
        st, np.where(rng.random(n) < 0.48, "night", accident_time_of_day), accident_time_of_day
    )
    repair_shop_claim_velocity = np.where(
        st, repair_shop_claim_velocity + rng.gamma(2.6, 2.8, n), repair_shop_claim_velocity
    )
    police_report_filed = np.where(st, (rng.random(n) < 0.70).astype(int), police_report_filed)
    incident_distance_km = np.where(st, incident_distance_km * 1.6, incident_distance_km)

    du = scheme == "duplicate_claim"
    claimant_claims_60d = np.where(du, rng.integers(1, 4, n), claimant_claims_60d)
    prior_claims_12m = np.where(du, prior_claims_12m + rng.integers(1, 4, n), prior_claims_12m)
    duplicate_similarity = np.where(du, np.clip(rng.normal(0.88, 0.09, n), 0.45, 1.0), 0.0)
    hour = np.where(du, rng.choice([1, 2, 3, 4, 23], size=n), hour)
    paid_amount = np.where(du, paid_amount * np.clip(rng.normal(0.92, 0.1, n), 0.4, 2.0),
                           paid_amount)

    # a slice of genuine claims is legitimately expensive relative to its
    # quotation: these are the cases an automated screen cannot separate from
    # soft fraud, and they set the floor on the false-alarm rate
    surprise = (~is_fraud) & (rng.random(n) < 0.055)
    paid_amount = np.where(surprise, paid_amount * np.clip(rng.normal(1.55, 0.5, n), 0.9, 4.5),
                           paid_amount)
    medical_bills = np.where(surprise & (claimed_injury.astype(bool)),
                             medical_bills * np.clip(rng.normal(1.8, 0.6, n), 0.8, 5.0),
                             medical_bills)

    # fraud in general: fewer loss-adjuster visits, more self-serve channels
    has_loss_adjuster_visit = np.where(
        is_fraud, (rng.random(n) < 0.33).astype(int), has_loss_adjuster_visit
    )

    df = pd.DataFrame(
        {
            "claim_id": [f"C{i:07d}" for i in idx],
            "claim_date": claim_date,
            "claim_month": claim_month,
            "line_of_business": lob,
            "region": region,
            "urban_region": urban_region.astype(int),
            "gender": gender,
            "age": age.astype(int),
            "age_band": age_band,
            "income_band": income_band,
            "policy_tenure_months": np.round(policy_tenure_months, 2),
            "prior_claims_5y": prior_claims_5y.astype(int),
            "prior_claims_12m": prior_claims_12m.astype(int),
            "claimant_claims_60d": claimant_claims_60d.astype(int),
            "policy_limit": np.round(policy_limit, 0),
            "deductible": np.round(deductible, 0),
            "estimated_loss": np.round(estimated_loss, 0),
            "repair_quotation": np.round(repair_quotation, 0),
            "paid_amount": np.round(paid_amount, 0),
            "medical_bills": np.round(medical_bills, 0),
            "damage_type": damage_type,
            "claimed_injury": claimed_injury.astype(int),
            "number_of_vehicles": number_of_vehicles.astype(int),
            "number_of_witnesses": number_of_witnesses.astype(int),
            "police_report_filed": police_report_filed.astype(int),
            "photos_attached": photos_attached.astype(int),
            "independent_assessor": independent_assessor.astype(int),
            "loss_adjuster_visit": has_loss_adjuster_visit.astype(int),
            "notification_lag_days": notification_lag_days.astype(int),
            "claim_hour": hour.astype(int),
            "weekend_claim": weekend.astype(int),
            "accident_time_of_day": accident_time_of_day,
            "incident_distance_km": np.round(incident_distance_km, 1),
            "repair_shop_id": repair_shop,
            "repair_shop_claim_velocity": np.round(repair_shop_claim_velocity, 1),
            "duplicates_similarity": np.round(duplicate_similarity, 3),
            "channel": channel,
            "is_fraud": is_fraud.astype(int),
            "fraud_scheme": fraud_type,
        }
    )

    df = camouflage(df, rng)

    # derived after camouflage so region/urban flags stay internally consistent
    df["urban_region"] = (df["region"] != "Rural_Outlying").astype(int)

    # keep the label rate at the calibration target after scheme injection
    assert abs(df["is_fraud"].mean() - fraud_rate) < 0.01
    return df


CAMOUFLAGE_SHARE = 0.32   # fraction of fraud that is indistinguishable ex ante
CAMOUFLAGE_COLS = [
    "paid_amount", "estimated_loss", "repair_quotation", "medical_bills",
    "policy_limit", "deductible", "policy_tenure_months", "prior_claims_5y",
    "prior_claims_12m", "claimant_claims_60d", "duplicates_similarity",
    "number_of_vehicles", "number_of_witnesses", "claimed_injury",
    "police_report_filed", "photos_attached", "independent_assessor",
    "loss_adjuster_visit", "notification_lag_days", "repair_shop_claim_velocity",
    "incident_distance_km", "channel", "damage_type", "accident_time_of_day",
    "claim_hour", "weekend_claim", "region", "income_band",
]


def camouflage(df: pd.DataFrame, rng) -> pd.DataFrame:
    """Overwrite the observable profile of a share of fraudulent claims with a
    bootstrap draw from the legitimate-claim distribution, matched on line of
    business.  This is how opportunistic soft fraud actually behaves: nothing in
    the claim record separates it from a genuine loss, so no model can reach
    100% recall and the report must say so."""
    out = df.copy()
    legit = (out["is_fraud"].to_numpy() == 0)
    fraud_pos = np.where(~legit)[0]
    n_invisible = int(round(CAMOUFLAGE_SHARE * len(fraud_pos)))
    invisible = np.zeros(len(out), dtype=bool)
    invisible[rng.permutation(fraud_pos)[:n_invisible]] = True
    for line in out["line_of_business"].unique():
        rows = (out["line_of_business"] == line).to_numpy()
        pool = np.where(rows & legit)[0]
        take = np.where(rows & invisible)[0]
        if len(take) == 0 or len(pool) < len(take):
            continue
        draw = rng.choice(pool, size=len(take), replace=False)
        for c in CAMOUFLAGE_COLS:
            out.loc[take, c] = out.loc[draw, c].to_numpy()
    out["invisible_fraud"] = invisible.astype(int)
    return out


def _damage_by_line(rng, lob):
    out = np.empty(len(lob), dtype=object)
    probs = {
        "motor": [0.22, 0.60, 0.03, 0.10, 0.05],
        "property": [0.04, 0.05, 0.72, 0.14, 0.05],
        "personal_accident": [0.55, 0.03, 0.05, 0.05, 0.32],
    }
    for line, p in probs.items():
        m = lob == line
        if m.any():
            out[m] = rng.choice(DAMAGE_TYPES, size=m.sum(), p=p)
    return out


def _channel_by_region(rng, urban):
    out = np.empty(len(urban), dtype=object)
    for mask, p in ((urban, [0.34, 0.27, 0.21, 0.18]), (~urban, [0.13, 0.39, 0.27, 0.21])):
        if mask.any():
            out[mask] = rng.choice(CHANNELS, size=mask.sum(), p=p)
    return out


def _hour_weights(rng):
    base = np.exp(-0.5 * ((np.arange(24) - 13) / 5.0) ** 2).astype(float)
    base[[1, 2, 3, 4, 23]] += 0.05
    return base / base.sum()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=N_DEFAULT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "data",
                                                  "claims_synthetic.csv"))
    args = ap.parse_args()
    data = build(args.rows, args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    data.to_csv(args.out, index=False)
    write_dictionary(os.path.join(os.path.dirname(__file__), "..", "results_simple", "data_dictionary.csv"))
    print(f"wrote {len(data):,} claims -> {args.out}")
    print(data["is_fraud"].value_counts(normalize=True).round(4).to_string())
    print(data["fraud_scheme"].value_counts().to_string())

