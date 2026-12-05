"""Profile corrected Criteo data and compare response and uplift policies."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import duckdb
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "raw" / "criteo-research-uplift-v2.1.csv.gz"
DEFAULT_OUTPUT = ROOT / "artifacts" / "results.json"
CORRECTED_ROWS = 13_979_592
OLD_LEAKY_ROWS = 25_309_483
POPULATION_SCALE = 100_000
FEATURE_PATTERN = re.compile(r"^f\d+$")


def quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return (math.nan, math.nan)
    rate = successes / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return center - radius, center + radius


def newcombe_difference_interval(
    successes_t: int, total_t: int, successes_c: int, total_c: int
) -> tuple[float, float]:
    """Newcombe's score interval for a difference between independent proportions."""
    if total_t <= 0 or total_c <= 0:
        return (math.nan, math.nan)
    rate_t, rate_c = successes_t / total_t, successes_c / total_c
    low_t, high_t = wilson_interval(successes_t, total_t)
    low_c, high_c = wilson_interval(successes_c, total_c)
    difference = rate_t - rate_c
    low = difference - math.sqrt((rate_t - low_t) ** 2 + (high_c - rate_c) ** 2)
    high = difference + math.sqrt((high_t - rate_t) ** 2 + (rate_c - low_c) ** 2)
    return low, high


def csv_relation() -> str:
    return "read_csv_auto(?, header=true, auto_detect=true)"


def load_profile(connection: duckdb.DuckDBPyConnection, data_path: Path) -> tuple[dict, list[str]]:
    relation = csv_relation()
    columns = [row[0] for row in connection.execute(f"DESCRIBE SELECT * FROM {relation}", [str(data_path)]).fetchall()]
    required = {"treatment", "conversion"}
    missing_columns = required - set(columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")
    features = [name for name in columns if FEATURE_PATTERN.match(name)]
    if not features:
        raise ValueError("No anonymized f0, f1, ... feature columns were found.")

    missing_expressions = [
        f"count(*) FILTER (WHERE {quote_identifier(name)} IS NULL) AS {quote_identifier('missing_' + name)}"
        for name in columns
    ]
    query = f"""
        SELECT
            count(*) AS total_rows,
            count(*) FILTER (WHERE treatment = 1 AND conversion IS NOT NULL) AS treated_n,
            count(*) FILTER (WHERE treatment = 1 AND conversion = 1) AS treated_conversions,
            count(*) FILTER (WHERE treatment = 0 AND conversion IS NOT NULL) AS control_n,
            count(*) FILTER (WHERE treatment = 0 AND conversion = 1) AS control_conversions,
            count(*) FILTER (WHERE treatment IS NOT NULL AND treatment NOT IN (0, 1)) AS invalid_treatment,
            count(*) FILTER (WHERE conversion IS NOT NULL AND conversion NOT IN (0, 1)) AS invalid_conversion,
            count(*) FILTER (WHERE {' OR '.join(f'{quote_identifier(name)} IS NULL' for name in columns)}) AS missing_rows_any_column,
            {', '.join(missing_expressions)}
        FROM {relation}
    """
    values = connection.execute(query, [str(data_path)]).fetchone()
    total_rows, treated_n, treated_y, control_n, control_y, invalid_t, invalid_y, missing_rows, *missing_values = values
    if total_rows == OLD_LEAKY_ROWS:
        raise ValueError("This is the earlier 25,309,483-row release with the documented leakage issue. Use Criteo's corrected v2.1 file.")
    if total_rows != CORRECTED_ROWS:
        raise ValueError(
            f"Expected the corrected release ({CORRECTED_ROWS:,} rows), found {total_rows:,}. "
            "Check that data/raw contains criteo-research-uplift-v2.1.csv.gz."
        )
    if invalid_t or invalid_y:
        raise ValueError(f"Found invalid treatment/outcome values: treatment={invalid_t}, conversion={invalid_y}.")
    if not treated_n or not control_n:
        raise ValueError("Both treatment and control observations are required.")

    rate_t = treated_y / treated_n
    rate_c = control_y / control_n
    ci_low, ci_high = newcombe_difference_interval(treated_y, treated_n, control_y, control_n)
    missing = {name: int(count) for name, count in zip(columns, missing_values) if count}
    profile = {
        "total_rows": int(total_rows),
        "feature_columns": features,
        "column_count": len(columns),
        "missing_by_column": missing,
        "missing_rows_any_column": int(missing_rows),
        "treatment_share": treated_n / (treated_n + control_n),
        "treatment": {"n": int(treated_n), "conversions": int(treated_y), "conversion_rate": rate_t},
        "control": {"n": int(control_n), "conversions": int(control_y), "conversion_rate": rate_c},
        "itt_difference": rate_t - rate_c,
        "itt_ci_95": [ci_low, ci_high],
        "ci_method": "Newcombe 95% score interval for the difference between two proportions",
    }
    return profile, features


def load_randomized_sample(
    connection: duckdb.DuckDBPyConnection, data_path: Path, features: list[str], sample_fraction: float
):
    bucket_count = max(1, min(49, round(sample_fraction * 100)))
    projection = ", ".join(quote_identifier(name) for name in features)
    query = f"""
        WITH indexed AS (
            SELECT *, row_number() OVER () AS _row_id
            FROM {csv_relation()}
        ), bucketed AS (
            SELECT *, abs(hash(_row_id) % 100) AS _bucket
            FROM indexed
        )
        SELECT {projection}, treatment, conversion, _bucket
        FROM bucketed
        WHERE _bucket < ? AND treatment IN (0, 1) AND conversion IN (0, 1)
    """
    frame = connection.execute(query, [str(data_path), 2 * bucket_count]).fetchdf()
    if frame.empty or frame["_bucket"].max() >= 2 * bucket_count:
        raise ValueError("Could not create a disjoint training and evaluation sample.")
    train_mask = frame["_bucket"] < bucket_count
    train = frame.loc[train_mask].drop(columns="_bucket").reset_index(drop=True)
    evaluation = frame.loc[~train_mask].drop(columns="_bucket").reset_index(drop=True)
    if train.empty or evaluation.empty:
        raise ValueError("Training or held-out evaluation sample is empty.")
    return train, evaluation


def make_classifier() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.08,
        max_iter=80,
        max_leaf_nodes=15,
        min_samples_leaf=120,
        l2_regularization=1.0,
        random_state=42,
    )


def policy_curve(scores: np.ndarray, ipw_effect: np.ndarray, policy: str) -> list[dict]:
    n = len(ipw_effect)
    order = np.argsort(-scores, kind="stable")
    ranked = ipw_effect[order]
    cumulative = np.concatenate(([0.0], np.cumsum(ranked, dtype=np.float64)))
    cumulative_squares = np.concatenate(([0.0], np.cumsum(np.square(ranked), dtype=np.float64)))
    points = []
    for percent in range(0, 101):
        k = min(n, round(percent * n / 100))
        if k == 0:
            estimate, low, high = 0.0, 0.0, 0.0
        else:
            mean_over_all = cumulative[k] / n
            variance = max(0.0, (cumulative_squares[k] - n * mean_over_all * mean_over_all) / max(1, n - 1))
            se = math.sqrt(variance / n)
            estimate = mean_over_all
            low, high = estimate - 1.959963984540054 * se, estimate + 1.959963984540054 * se
        points.append({
            "policy": policy,
            "target_fraction": k / n,
            "extra_conversions_per_100k": estimate * POPULATION_SCALE,
            "ci_low_per_100k": low * POPULATION_SCALE,
            "ci_high_per_100k": high * POPULATION_SCALE,
        })
    return points


def summarize_curve(points: list[dict], policy: str) -> dict:
    selected = [point for point in points if point["policy"] == policy]
    fractions = np.array([point["target_fraction"] for point in selected], dtype=float)
    values = np.array([point["extra_conversions_per_100k"] for point in selected], dtype=float) / POPULATION_SCALE
    auuc = float(np.sum((values[1:] + values[:-1]) * 0.5 * np.diff(fractions)))
    total = values[-1] if len(values) else 0.0
    qini = auuc - 0.5 * total
    return {"policy": policy, "auuc_conversions_per_100k": auuc * POPULATION_SCALE,
            "qini_above_random_per_100k": qini * POPULATION_SCALE}


def run_analysis(data_path: Path, output_path: Path, sample_fraction: float) -> dict:
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}. Run `python download_data.py` first.")
    if not 0.01 <= sample_fraction <= 0.49:
        raise ValueError("--sample-fraction must be between 0.01 and 0.49 per split.")

    connection = duckdb.connect(database=":memory:")
    connection.execute("SET preserve_insertion_order = true")
    profile, features = load_profile(connection, data_path)
    train, evaluation = load_randomized_sample(connection, data_path, features, sample_fraction)

    x_train, y_train = train[features], train["conversion"].to_numpy(dtype=np.int8)
    t_train = train["treatment"].to_numpy(dtype=np.int8)
    x_eval, y_eval = evaluation[features], evaluation["conversion"].to_numpy(dtype=np.int8)
    t_eval = evaluation["treatment"].to_numpy(dtype=np.int8)
    p_treat = float(t_train.mean())
    if not 0 < p_treat < 1:
        raise ValueError("The training sample needs both treatment and control records.")

    response_model = make_classifier().fit(x_train, y_train)
    uplift_treated = train["treatment"].eq(1).to_numpy()
    uplift_control = ~uplift_treated
    if y_train[uplift_treated].sum() < 30 or y_train[uplift_control].sum() < 30:
        raise ValueError("Too few conversions in one training arm for the uplift model; use a larger sample.")
    treated_model = make_classifier().fit(x_train.loc[uplift_treated], y_train[uplift_treated])
    control_model = make_classifier().fit(x_train.loc[uplift_control], y_train[uplift_control])

    response_score = response_model.predict_proba(x_eval)[:, 1]
    uplift_score = treated_model.predict_proba(x_eval)[:, 1] - control_model.predict_proba(x_eval)[:, 1]
    ipw_effect = t_eval * y_eval / p_treat - (1 - t_eval) * y_eval / (1 - p_treat)

    curves = []
    random_order = np.random.default_rng(2026).random(len(evaluation))
    curves.extend(policy_curve(random_order, ipw_effect, "Random targeting"))
    curves.extend(policy_curve(response_score, ipw_effect, "Conversion probability"))
    curves.extend(policy_curve(uplift_score, ipw_effect, "Uplift model"))
    random_itt = float(ipw_effect.mean())
    for fraction in range(101):
        q = fraction / 100
        value = q * random_itt * POPULATION_SCALE
        se = q * float(ipw_effect.std(ddof=1)) / math.sqrt(len(ipw_effect)) * POPULATION_SCALE
        curves.append({
            "policy": "Random targeting (expected)",
            "target_fraction": q,
            "extra_conversions_per_100k": value,
            "ci_low_per_100k": value - 1.959963984540054 * se,
            "ci_high_per_100k": value + 1.959963984540054 * se,
        })
    everyone = next(point for point in curves if point["policy"] == "Random targeting (expected)" and point["target_fraction"] == 1.0)
    curves.append({**everyone, "policy": "Target everyone"})
    curves.append({"policy": "Target no one", "target_fraction": 0.0,
                   "extra_conversions_per_100k": 0.0, "ci_low_per_100k": 0.0, "ci_high_per_100k": 0.0})

    qini = [summarize_curve(curves, name) for name in ("Conversion probability", "Uplift model")]
    comparison = []
    reference_fraction = 0.20
    for name in ("Target no one", "Random targeting", "Conversion probability", "Uplift model"):
        row = min((p for p in curves if p["policy"] == name), key=lambda p: abs(p["target_fraction"] - reference_fraction))
        comparison.append({**row, "comparison_target_fraction": reference_fraction})
    comparison.append(next(p for p in curves if p["policy"] == "Target everyone"))

    simulations = []
    default_budget = 1_000.0
    for cost in (0.005, 0.02, 0.05):
        reach_fraction = min(1.0, default_budget / (cost * POPULATION_SCALE))
        for name in ("Target no one", "Random targeting", "Conversion probability", "Uplift model"):
            query_name = "Random targeting (expected)" if name == "Random targeting" else name
            available = [p for p in curves if p["policy"] == query_name]
            point = min(available, key=lambda p: abs(p["target_fraction"] - reach_fraction))
            spend = 0.0 if name == "Target no one" else reach_fraction * POPULATION_SCALE * cost
            conversions = point["extra_conversions_per_100k"]
            simulations.append({
                "budget_per_100k": default_budget,
                "cost_per_reached_person": cost,
                "policy": name,
                "target_fraction": point["target_fraction"],
                "ad_spend": spend,
                "extra_conversions_per_100k": conversions,
                "cost_per_incremental_conversion": spend / conversions if conversions > 0 else None,
                "ci_low_per_100k": point["ci_low_per_100k"],
                "ci_high_per_100k": point["ci_high_per_100k"],
            })

    result = {
        "source": "Criteo AI Lab corrected v2.1 uplift dataset",
        "dataset_file": data_path.name,
        "profile": profile,
        "sample": {
            "train_rows": len(train), "evaluation_rows": len(evaluation),
            "training_treatment_share": p_treat,
            "split_method": "Disjoint deterministic hash buckets over input row order; model training and policy evaluation use separate randomized subsets.",
            "model": "T-learner: separate HistGradientBoostingClassifier models for assigned treatment and control; response baseline predicts conversion from features alone.",
            "evaluation": "Held-out intention-to-treat inverse-propensity score with training-sample assignment probability; simulated policy outcomes are estimates, not observed campaign results.",
        },
        "policy_curve": curves,
        "qini": qini,
        "policy_comparison": comparison,
        "simulations": simulations,
        "cost_assumptions": {"budget_per_100k": default_budget, "cost_per_reached_person": [0.005, 0.02, 0.05]},
        "caveats": [
            "The feature names and values are anonymized; no feature-level audience story is inferred.",
            "Policy values and cost scenarios are simulations on held-out randomized records, not a forecast or guarantee of business sales.",
            "A new randomized campaign test is required before using a policy in a real campaign.",
            "Costs are illustrative per-person reach assumptions. Conversion value, auction effects, frequency, and actual campaign costs are not in this dataset.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    connection.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sample-fraction", type=float, default=0.10,
                        help="Fraction of full rows allocated separately to training and evaluation (default: 0.10 each).")
    args = parser.parse_args()
    result = run_analysis(args.data.resolve(), args.output.resolve(), args.sample_fraction)
    profile = result["profile"]
    print(f"Rows: {profile['total_rows']:,}; train: {result['sample']['train_rows']:,}; held out: {result['sample']['evaluation_rows']:,}")
    print(f"Treatment conversion rate: {profile['treatment']['conversion_rate']:.6%}")
    print(f"Control conversion rate:   {profile['control']['conversion_rate']:.6%}")
    print(f"Overall ITT: {profile['itt_difference']:.6%} (95% CI {profile['itt_ci_95'][0]:.6%} to {profile['itt_ci_95'][1]:.6%})")
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
