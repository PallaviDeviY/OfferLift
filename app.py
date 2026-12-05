"""Streamlit dashboard for OfferLift's randomized uplift analysis."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "artifacts" / "results.json"
POPULATION_SCALE = 100_000

st.set_page_config(page_title="OfferLift | Incremental conversions", page_icon="📈", layout="wide")
st.title("OfferLift")
st.caption("Which ads actually create extra conversions?")

if not RESULTS_PATH.exists():
    st.info("The analysis results are not here yet. Download Criteo's corrected dataset and run the analysis to build this dashboard.")
    st.code("python -m pip install -r requirements.txt\npython download_data.py\npython analysis.py\nstreamlit run app.py", language="powershell")
    st.markdown("Data source and non-commercial licence: [Criteo AI Lab](https://ailab.criteo.com/criteo-uplift-prediction-dataset/). Read [DATASET.md](DATASET.md) before sharing or using the data.")
    st.stop()

with RESULTS_PATH.open(encoding="utf-8") as handle:
    results = json.load(handle)
profile = results["profile"]
ci_low, ci_high = profile["itt_ci_95"]
effect_pp = profile["itt_difference"] * 100
ci_low_pp, ci_high_pp = ci_low * 100, ci_high * 100

left, center, right = st.columns(3)
left.metric("Extra conversions from assignment", f"{effect_pp:.4f} pp", help="Treatment conversion rate minus control conversion rate; intention-to-treat estimate.")
center.metric("95% confidence interval", f"[{ci_low_pp:.4f}, {ci_high_pp:.4f}] pp")
right.metric("Corrected dataset", f"{profile['total_rows']:,} records", help="Criteo's corrected v2.1 release; the earlier leakage-affected release is rejected.")
st.caption(
    f"Treatment: {profile['treatment']['conversion_rate']:.3%} ({profile['treatment']['n']:,} people) · "
    f"Control: {profile['control']['conversion_rate']:.3%} ({profile['control']['n']:,} people) · "
    f"Estimated assignment effect: {profile['itt_difference'] * POPULATION_SCALE:.1f} extra conversions per 100,000 assigned people."
)

tab_effect, tab_policy, tab_budget, tab_data = st.tabs(["Effect", "Policy comparison", "Budget simulation", "Data & limits"])
with tab_effect:
    st.subheader("Did campaign assignment change conversion rates?")
    effect_data = pd.DataFrame([
        {"Group": "Treatment", "Rate": profile["treatment"]["conversion_rate"] * 100},
        {"Group": "Control", "Rate": profile["control"]["conversion_rate"] * 100},
    ])
    chart = px.bar(effect_data, x="Group", y="Rate", color="Group", text=effect_data["Rate"].map(lambda value: f"{value:.3f}%"),
                   color_discrete_map={"Treatment": "#4F46E5", "Control": "#A8A29E"},
                   labels={"Rate": "Conversion rate (%)"}, title="Observed conversion rate by randomized assignment")
    chart.update_layout(showlegend=False, yaxis_rangemode="tozero", margin=dict(t=55, b=10))
    st.plotly_chart(chart, use_container_width=True)
    st.write(f"Difference: **{profile['itt_difference'] * 100:.4f} percentage points**. Newcombe 95% score interval: **{ci_low_pp:.4f} to {ci_high_pp:.4f} percentage points**.")

with tab_policy:
    st.subheader("Rank people by predicted response or by predicted uplift")
    st.write("Curves estimate extra conversions per 100,000 eligible people when each policy targets the top share shown. The held-out randomized sample supplies the outcomes.")
    curves = pd.DataFrame(results["policy_curve"])
    chosen = ["Target no one", "Random targeting (expected)", "Target everyone", "Conversion probability", "Uplift model"]
    plot_frame = curves[curves["policy"].isin(chosen)].copy()
    plot_frame["Targeted share"] = plot_frame["target_fraction"] * 100
    plot_frame["95% low"] = plot_frame["ci_low_per_100k"]
    plot_frame["95% high"] = plot_frame["ci_high_per_100k"]
    fig = px.line(plot_frame, x="Targeted share", y="extra_conversions_per_100k", color="policy",
                  color_discrete_map={"Target no one": "#78716C", "Random targeting (expected)": "#A8A29E",
                                      "Target everyone": "#0F766E", "Conversion probability": "#F59E0B", "Uplift model": "#4F46E5"},
                  labels={"extra_conversions_per_100k": "Simulated extra conversions per 100,000", "policy": "Policy"},
                  title="Estimated policy value at each targeting budget")
    fig.update_layout(hovermode="x unified", margin=dict(t=55, b=10))
    st.plotly_chart(fig, use_container_width=True)
    comparison = pd.DataFrame(results["policy_comparison"])
    comparison["Policy"] = comparison["policy"]
    comparison["Targeted share"] = comparison["target_fraction"] * 100
    comparison["Extra conversions / 100k"] = comparison["extra_conversions_per_100k"]
    comparison["95% low"] = comparison["ci_low_per_100k"]
    comparison["95% high"] = comparison["ci_high_per_100k"]
    st.markdown("**Policy checkpoints**")
    st.caption("No targeting, random targeting, and ranked policies are shown at a 20% reach cap. Target everyone is shown at full reach.")
    st.dataframe(comparison[["Policy", "Targeted share", "Extra conversions / 100k", "95% low", "95% high"]],
                 hide_index=True, use_container_width=True)
    qini = pd.DataFrame(results["qini"])
    qini = qini.rename(columns={"policy": "Ranking model", "auuc_conversions_per_100k": "AUUC per 100k", "qini_above_random_per_100k": "Qini above random per 100k"})
    st.markdown("**Ranking diagnostics**")
    st.dataframe(qini, hide_index=True, use_container_width=True)
    st.caption("Qini is the area above the random-targeting curve. Held-out uncertainty can make estimates noisy, especially for small target groups.")

with tab_budget:
    st.subheader("What could a fixed ad budget reach?")
    st.write("These are illustrative simulations per 100,000 eligible people. Cost means assumed spend to reach one person; it is not supplied by Criteo.")
    budget = st.slider("Ad budget per 100,000 eligible people ($)", min_value=100, max_value=5000, value=1000, step=100)
    st.caption("The table compares three illustrative reach costs at the selected budget. A fixed budget reaches fewer people when reach costs more.")
    curve = pd.DataFrame(results["policy_curve"])
    sim_rows = []
    for unit_cost in results["cost_assumptions"]["cost_per_reached_person"]:
        capacity = min(1.0, budget / (unit_cost * POPULATION_SCALE))
        for policy in ("Target no one", "Random targeting (expected)", "Conversion probability", "Uplift model"):
            subset = curve[curve["policy"] == policy].sort_values("target_fraction")
            value = float(np.interp(capacity, subset["target_fraction"], subset["extra_conversions_per_100k"]))
            low = float(np.interp(capacity, subset["target_fraction"], subset["ci_low_per_100k"]))
            high = float(np.interp(capacity, subset["target_fraction"], subset["ci_high_per_100k"]))
            spend = 0.0 if policy == "Target no one" else capacity * POPULATION_SCALE * unit_cost
            sim_rows.append({"Cost / reached person ($)": unit_cost, "Policy": policy.replace(" (expected)", ""),
                             "Reach cap": capacity * 100,
                             "Estimated extra conversions": value, "95% low": low, "95% high": high,
                             "Illustrative spend ($)": spend,
                             "Cost per extra conversion ($)": spend / value if value > 0 else None})
    sim = pd.DataFrame(sim_rows)
    st.dataframe(sim, hide_index=True, use_container_width=True, column_config={
        "Cost / reached person ($)": st.column_config.NumberColumn(format="$%.3f"),
        "Reach cap": st.column_config.NumberColumn(format="%.1f%%"),
        "Estimated extra conversions": st.column_config.NumberColumn(format="%.1f"),
        "95% low": st.column_config.NumberColumn(format="%.1f"),
        "95% high": st.column_config.NumberColumn(format="%.1f"),
        "Illustrative spend ($)": st.column_config.NumberColumn(format="$%.2f"),
        "Cost per extra conversion ($)": st.column_config.NumberColumn(format="$%.2f"),
    })
    st.caption("Gross incremental conversions are estimated from a held-out randomized sample. Cost per extra conversion is undefined when the estimated effect is zero or negative; none of these values is a sales forecast.")

with tab_data:
    st.subheader("What went into the estimate")
    sample = results["sample"]
    st.write(f"Criteo AI Lab's corrected v2.1 release: **{profile['total_rows']:,} rows**, **{len(profile['feature_columns'])} anonymized numeric features**. Analysis trained on {sample['train_rows']:,} records and evaluated policy values on a separate {sample['evaluation_rows']:,}-record sample.")
    missing = profile["missing_by_column"]
    if missing:
        st.write("Missing values by column:", missing)
    else:
        st.write("No missing values were found in the profiled columns.")
    st.markdown("**Methods**")
    st.write(sample["model"])
    st.write(sample["evaluation"])
    for caveat in results["caveats"]:
        st.markdown(f"- {caveat}")
    st.markdown("**Source and licence**")
    st.markdown("Criteo AI Lab, [Criteo Uplift Prediction Dataset](https://ailab.criteo.com/criteo-uplift-prediction-dataset/), released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See `DATASET.md` for the paper citation and terms.")
