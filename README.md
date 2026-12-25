# Unit inconsistencies in the UCI Heart Disease cohorts

This project studies what happens when the same measurement is stored in different units and the conflict is not noticed. A Streamlit app loads the four processed UCI Heart Disease cohorts, injects known unit errors, detects them without being told which rows were changed, converts only the unambiguous cases, and compares statistical and model results on the clean, corrupted, and fixed data.

## How to run

From this directory:

```bash
pip install -r requirements.txt
pytest
python -m heart_units
python stress_test.py
streamlit run app.py
```

`pytest` checks conversion, detection, the stress scenarios, and the double-conversion rule. `python -m heart_units` runs the full study: every unit variable, every error fraction, both injection modes, and all four models, for 30 seeds, then the stress scenarios on the same splits. The app can run the same study with **Run all**. The sidebar only chooses which saved result to display. `python stress_test.py` prints the stress tables and does not write a run.

Outputs are written to `results/study.sqlite` and to `results/<run_id>/` as CSV files. The History tab reloads, compares, and downloads those runs.

## Dataset

Source: Heart Disease, UCI Machine Learning Repository, dataset id 45.

https://archive.ics.uci.edu/dataset/45/heart+disease

https://doi.org/10.24432/C52P4X

Licence: Creative Commons Attribution 4.0 International (CC BY 4.0).

The processed files used here are:

- `processed.cleveland.data` (Cleveland Clinic Foundation)
- `processed.hungarian.data` (Hungarian Institute of Cardiology, Budapest)
- `processed.switzerland.data` (University Hospital, Zurich and Basel)
- `processed.va.data` (V.A. Medical Center, Long Beach)

They were collected by Andras Janosi (Hungarian Institute of Cardiology), William Steinbrunn (University Hospital, Zurich), Matthias Pfisterer (University Hospital, Basel), and Robert Detrano (V.A. Medical Center, Long Beach, and Cleveland Clinic Foundation). The files are the 14-attribute processed versions, not the original 76-attribute records. If the download from the UCI machine-learning archive fails, the app accepts the four files as a manual upload. Copies already present in `data/raw/` are reused.

The app also keeps `heart-disease.names`, the July 1988 documentation distributed with the files.

## Variables

The processed columns, in file order, are:

| Column | Meaning | Use in this study |
| --- | --- | --- |
| age | Age in years | Predictor |
| sex | 1 = male, 0 = female | Predictor |
| cp | Chest pain: 1 typical angina, 2 atypical angina, 3 non-anginal pain, 4 asymptomatic | Predictor, one-hot encoded. Reference level is 1 |
| trestbps | Resting blood pressure on admission, mmHg | Predictor. Unit experiment: mmHg to kPa by multiplying by 0.133322 |
| chol | Serum cholesterol, mg/dL | Predictor. Unit experiment: mg/dL to mmol/L by dividing by 38.67 |
| fbs | Fasting blood sugar > 120 mg/dL | Predictor. Already binary, so it is not converted |
| restecg | Resting ECG: 0 normal, 1 ST-T abnormality, 2 probable or definite left ventricular hypertrophy | Predictor, one-hot encoded. Reference level is 0 |
| thalach | Maximum heart rate achieved | Predictor |
| exang | Exercise-induced angina | Predictor |
| oldpeak | ST depression induced by exercise relative to rest | Predictor. Negative values in the files are left as recorded |
| slope | Slope of the peak exercise ST segment | Excluded |
| ca | Number of major vessels coloured by fluoroscopy | Excluded |
| thal | Thalassaemia / defect code | Excluded |
| num | Diagnosis, 0 for no disease and 1–4 for disease | Target is `num > 0`. The site label is not a predictor |
| weight_kg | Synthetic body weight in kilograms | Not part of the UCI files. Generated from age, sex, and noise with a fixed seed, then clipped to 48–125 kg. Unit experiment: kg to lb by multiplying by 2.20462 |

`?` is read as missing. Cholesterol recorded as 0 is set to missing, as specified. A resting blood pressure of 0 is physiologically impossible; it is reported in the audit and is not injected, because multiplying 0 by the conversion factor still gives 0. It is left in the modelling matrix so the audit and the model see the same recorded value.

## Pipeline

Seeds are fixed. Repeat `r` uses train/test seed `20260322 + r`. The corruption seed is a SHA-256 of the variable, fraction, mode, and repeat, so injection does not depend on the split seed. The split is a stratified 75/25 split on the disease label. Imputers, scalers, site medians, and the mixture model are fit on the training rows only.

Injection fractions are 0, 1, 5, 10, 25, and 50 percent of positive values. Random-row mode draws that fraction without replacement. Whole-site mode converts every positive value in a subset of sites whose share is as close as possible to the request. Sites cannot be split, so a small request can convert nobody when even the smallest site is larger than the request. The saved scenario row records the realized fraction and the sites.

Detection uses four checks:

- Metadata: the declared label is correct, missing, or wrong relative to the recorded unit. A second check asks whether the positive values sit in that label's plausible range. Each corrupted column is tested with the recorded unit, a missing label, and the alternate unit.
- Plausible ranges, chosen before looking at which rows were corrupted. Cholesterol 50–700 mg/dL against 1.5–20 mmol/L. Blood pressure 70–250 mmHg against 8–35 kPa. Weight 40–180 kg against 88–400 lb.
- Site-median ratios. The reference median comes from the training rows. A site is flagged when its training median is at least 8 values and the ratio to the reference is within 15% of the conversion factor. If the reference median itself is outside the recorded-unit range, the reference is marked suspect and the ratio is not used.
- A two-component Gaussian mixture on the log of the training values. It is used only when the component separation is within 30% of `|log(factor)|` and the converted component sits in the alternate-unit range.

A row is converted automatically only when its value is inside the alternate range and outside the recorded range. Overlap, disagreement, and values outside both ranges go to the review queue. Approve converts a queued row when a suggestion exists. Reject keeps the stored value. Convert always divides by the factor. The change log stores the old value, new value, rule, and reason. The original file value is stored for evaluation and is not passed to the detector.

The moment formula is applied to random-row injection. With conversion factor `c` and realized fraction `p` of positive values, `mean' = mean(1-p+pc)` and `E[x'^2] = E[x^2](1-p+pc^2)`. The reported gap is the observed moment minus that expectation. An algebraic check confirms that the selected rows were multiplied by `c`.

## Stress scenarios

These are a separate experiment from the fraction injection. The logic lives in `heart_units/stress.py`. `stress_test.py` only prints it. Models are trained on the clean training rows from the same stratified splits and seeds. The scenario is then applied to every value in the test set:

| Scenario | Test set |
| --- | --- |
| clean | Recorded units |
| new source in mmol/L and kPa | Cholesterol divided by 38.67, blood pressure multiplied by 0.133322 |
| cholesterol converted wrongly (x38.67) | Cholesterol multiplied by 38.67 |
| cholesterol and blood pressure converted wrongly (x38.67 and /0.133322) | Cholesterol multiplied by 38.67 and blood pressure divided by 0.133322 |

The wrong conversions are simulated. They stand in for a second conversion applied to values that were already in mg/dL or mmHg. The weight column is not part of these scenarios.

The existing detector and its automatic repair run on the three corrupted scenarios first. Recall, false alarms, and rows sent to review are scored on the test rows. Model ROC-AUC, F1, and accuracy are stored before repair and after that repair.

A value produced by multiplying by 38.67, or by dividing by 0.133322, falls outside both plausible ranges, so the existing range rule queues it and does not convert it. The added rule uses only those ranges and the pre-specified factor: if the value is outside both ranges and multiplying by the factor lands inside the recorded-unit range, it is converted automatically by that multiplication. The same scenarios are stored again with this rule on. The fraction-injection study does not turn the rule on. No threshold was adjusted to change the size of the effect.

The Comparison tab shows the detection table, the score table, and a ROC-AUC chart. History downloads include `stress_detection.csv` and `stress_scores.csv`.

Models are a majority-class baseline, logistic regression, 5-nearest neighbours, and a random forest of 100 trees with maximum depth 12 and minimum leaf size 2. Logistic regression and k-nearest neighbours see standardised continuous columns. The forest does not. Scores are ROC-AUC, positive-class F1, and accuracy. Intervals are 95% t intervals across the 30 seeds. Paired differences use a paired t-test and Cohen's dz. Permutation importance uses three shuffles and ROC-AUC for the matched settings and for corrupted train / clean test. The majority baseline has no feature importance.

## Storage

Each run writes:

- settings, audit, site summary, and missingness
- scenario definitions, including seeds and realized fractions
- model scores, logistic coefficients, and permutation importance
- detection scores, metadata checks, theory comparison, variable statistics, and correlations
- the change log and any later review decisions
- stage runtimes
- stress detection and stress scores, when the run includes them

A run saved before stress scenarios were added still opens. Its stress tables are simply empty.

The History tab lists each run's date and time and can reload it, compare two runs on the sidebar selection, or download one table or the whole folder.

## Limitations

- The plausible ranges are analyst choices. A real cholesterol or blood pressure outside those ranges is queued or, if it falls only in the alternate range, converted. That is a source of false alarms.
- Metadata is a column label. It cannot describe a column that mixes mg/dL and mmol/L row by row. A wrong label is caught; a correct label on a mildly mixed column may still pass the 2% outside-range rule.
- Kilogram and pound ranges overlap, so many converted weights are not safe to convert automatically. That is the point of the synthetic column. The column is not a clinical measurement and was generated from age and sex, so its correlation with age is partly by construction.
- Whole-site fractions are coarse. The saved realized fraction is the one that was actually used.
- The random-row formula is an expectation. One seed converts a particular subset, so the observed mean is not identical to the formula.
- Switzerland contributes no cholesterol after zeros are treated as missing. Hungarian `num` is coded only as 0 and 1 in the processed file. `ca`, `thal`, and `slope` are excluded because of missingness across sites and because the brief excludes them. Leaving them out avoids treating a site's missingness pattern as a disease signal, but it also discards information that exists at Cleveland.
- Median imputation does not add a missingness indicator. Site differences in missingness can still affect the other predictors.
- Disease prevalence differs by cohort. A pooled model mixes those sampling frames. The site label is not a predictor, so the model cannot explicitly account for that shift.
- One resting blood pressure of 0 remains in the model matrix.
- Logistic coefficients depend on the scaling and on the reference categories. Permutation importance is the comparable measure across models.
- Thirty seeds describe this injection-and-split procedure. They are not an external validation set, and the classifiers are not a clinical tool.
- The double conversion is a simulated error, not a pattern counted in the UCI files. The inverse-range rule can also convert an unrelated outlier when multiplying by the factor happens to land inside the recorded range. It is reported separately and is not used for the fraction-injection results.
- Review decisions recompute the selected seed only. The downloaded summary files are refreshed after a review; raw automatic rows remain in the tables with `source = automatic`.

## Tests

`tests/test_conversion.py` checks the factors 38.67, 0.133322, and 2.20462, the round trip, the moment formula, random and whole-site injection, the change log, and review decisions.

`tests/test_detection.py` checks correct, missing, and wrong unit labels, range decisions, detection without a corruption-mask argument, a converted site and a suspect reference, ambiguous weight, an empty cholesterol column, and training-only imputation.

`tests/test_stress.py` checks the four scenario factors, that training rows stay unchanged, that the existing detector queues a double conversion, that the range rule repairs cholesterol and blood pressure, that the rule does not change a forward conversion, and that one full stress repeat restores the clean scores only after the rule is on.
