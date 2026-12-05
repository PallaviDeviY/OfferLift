# OfferLift

**Which ads actually create extra conversions?** OfferLift estimates the effect of randomized campaign assignment, compares simple targeting rules with an uplift model, and simulates what those rules could do under an assumed reach budget.

## Start here

Use Python 3.11 or later. The corrected dataset is about 297 MB compressed and is not included in this project.

```powershell
python -m pip install -r requirements.txt
python download_data.py
python analysis.py
streamlit run app.py
```

The analysis writes `artifacts/results.json`; the dashboard reads that file. Use `python analysis.py --sample-fraction 0.15` to allocate 15% of all rows to each of model training and held-out evaluation. The default is 10% per split.

## Reference run

The corrected v2.1 file contained 13,979,592 rows and no missing values. It had 11,882,655 treatment records (85.0%) and 2,096,937 controls (15.0%). Conversion was 0.308946% in treatment and 0.193759% in control. The overall intention-to-treat difference was **+0.115187 percentage points** (Newcombe 95% CI **+0.108377 to +0.121852 pp**), or about 115 extra conversions per 100,000 assignments.

At a 20% reach cap on the held-out sample, estimated extra conversions per 100,000 eligible people were:

| Policy | Extra conversions | 95% interval |
| --- | ---: | ---: |
| Target no one | 0.0 | 0.0 to 0.0 |
| Target randomly | 24.6 | 15.3 to 33.8 |
| Rank by conversion probability | 100.5 | 79.4 to 121.7 |
| Rank by uplift model | 85.6 | 66.3 to 104.8 |

In this run, the conversion-probability baseline had the highest point estimate at the 20% cap. Its interval overlaps the uplift model's interval, so this comparison does not establish that it is reliably better. The uplift model's Qini above random was 31.9 conversions per 100,000 (the response model: 48.4). At full reach, the held-out estimate was 104.7 extra conversions per 100,000 (95% interval 83.0 to 126.4).

For the dashboard's default illustration of a **$1,000 budget per 100,000 people** and **$0.05 per reached person**, the cap is 20%. The same point estimates apply: 100.5 for conversion-probability ranking, 85.6 for uplift ranking, and 20.9 for random targeting. These are simulated policy values from one train/evaluation split, not observed real-campaign outcomes; their cost inputs are assumptions.

## What it estimates

- Data checks: corrected-release row count, missing values by column, arm sizes, assignment share, and conversion rates.
- Overall intention-to-treat effect: treatment conversion rate minus control conversion rate, with a Newcombe 95% score confidence interval.
- Policy ranking: a response-probability model and a two-model T-learner are trained on one randomized subset. A separate randomized subset estimates policy values with an inverse-propensity score. The policy chart reports uplift at different targeting shares and Qini/AUUC summaries.
- Budget simulation: compare no targeting, random targeting, response-probability ranking, and uplift ranking under editable per-person reach costs and budgets. Values are simulated extra conversions per 100,000 eligible people, not observed campaign outcomes.

The T-learner uses two `HistGradientBoostingClassifier` models, one per treatment arm. The response baseline predicts conversion from features without treatment assignment. Only the `f0`…`fN` feature columns enter the models; `exposure` is post-assignment and is not used. Treatment assignment is evaluated as an intention-to-treat intervention.

The sample split is deterministic and disjoint. It uses separate hashed row-index buckets for training and evaluation. The evaluation estimator uses the treatment probability measured in the training sample. The full-data effect uses the difference in observed conversion rates and assumes the dataset's randomized treatment assignment is exchangeable. The dataset's non-uniform sub-sampling and the limits of the benchmark should be considered when interpreting results.

## Interpretation limits

Feature names and values are anonymized. OfferLift does not claim to know what makes a person respond. Cost inputs are illustrative assumptions; the dataset contains neither ad costs nor conversion values. The simulated policies do not guarantee more sales for a company. Run a new randomized campaign test before using a policy in practice.

## Dataset source and licence

This project expects Criteo AI Lab's **corrected v2.1** release, `criteo-research-uplift-v2.1.csv.gz`. The code rejects the earlier 25,309,483-row release because Criteo documented leakage in it. The corrected release listed by Criteo has 13,979,592 rows. Source, paper citation, and licence details are in [DATASET.md](DATASET.md).

The dataset is offered under **CC BY-NC-SA 4.0**. It is non-commercial and includes attribution and share-alike terms. Dataset files and generated result artifacts are ignored by version control.
