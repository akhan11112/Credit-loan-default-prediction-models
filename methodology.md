# Methodology: credit scorecards vs machine learning under the COVID-19 shock

## 1. Research question

When a crisis hits, does a machine-learning model (LightGBM) hold up and adapt better than a bank-style Weight of Evidence (WoE) logistic scorecard?

This splits into two tests:

- **Robustness:** which frozen pre-crisis model loses less performance on crisis loans?
- **Adaptation:** given the same new data, which model recovers faster?

## 2. Data

The source is the Fannie Mae Single-Family Loan Performance file `2019Q1.csv` (about 3.6 GB, pipe-separated, no header). It has 11,962,021 monthly rows covering 341,865 loans. `2019Q2.csv` has the same 114-field layout, with 14,649,207 rows and 407,389 loans.

The same pipeline must also be run on 2014–2018 vintages, and on 2021 for the adaptation test. A 2019 file alone cannot show what changed.

## 3. Target

> **A default (`y = 1`) is a loan that is 90+ days late (or loses the home), including forbearance, within 24 months of loan age.**

In the data, 90+ days late is delinquency status 03 or higher, loss of the home is zero balance code 02, 03, 09 or 15, and the loan-level column is `default_incl_forb` (not `default`).

This single definition is used everywhere. It gives 18,294 defaults in 2019Q1 (5.35%) and 20,309 in 2019Q2 (4.99%). We count forbearance because a borrower three months behind has stopped paying as agreed, even with the lender's permission.

Loans that prepay early are counted as non-defaults here. Report how many there are, since refinancing was heavy in 2020–2021.

## 4. Features

Use only what was known at origination.

The features, grouped into loanee, loan and property information, are listed in Section 9.1.

Exclude identifiers, dates, seller name and constant columns. Keep location and interest rate in a separate audit table, as the notebook does.

Missing values are blank in this file. Section 9 sets out the cleaning rules.

## 5. Time design

| Set | Originations | Purpose |
| --- | --- | --- |
| Train | 2014–2016 | Fit both models |
| Pre-crisis control | 2017 | Out-of-time performance with little crisis exposure |
| Crisis test | 2019 Q1 and Q2 | Performance through the COVID-19 shock |

The 24-month window of late-2017 loans just reaches early 2020, so report 2017 by quarter. The 2018 vintage is left out because its window partly overlaps the crisis.

All choices (bins, features, settings, cut-offs) are made on the training set only.

Both 2019 quarters are used: 749,254 loans and 38,603 defaults (5.15%). Report Q1 and Q2 separately, then pooled, so that Q2 checks whether the Q1 result repeats.

## 6. Models

The three main models are the scorecard, LightGBM and TabNet. EBM, unconstrained LightGBM and a plain neural network (MLP) are comparison points along the gradient (Section 11).

**Scorecard.** Bin with `optbinning` (at least 5% of loans per bin, monotonic, missing in its own bin), convert to WoE and fit a logistic regression. Use few, stable features: forward selection with 5-fold cross-validation, kept in at least 4 of 5 resamples, no positive coefficients, VIF at most 5.

**LightGBM.** Monotonic constraints on credit score, DTI and CLTV. It can cut a feature into many more intervals than a scorecard, so test whether that detail survives the crisis: compare small and large settings for `max_bin`, `num_leaves` and feature count.

**TabNet.** A neural network for tables that picks a few features at each decision step. Its masks show which features it looked at, not how much or in which direction they moved the probability.

**Two LightGBM versions.** This separates the gain from the model and the gain from extra features.

| Model | Features | Comparison | What it measures |
| --- | --- | --- | --- |
| Scorecard | Selected set | Baseline | |
| LightGBM, matched | Exactly the scorecard's selected features, as raw values | Against the scorecard | Gain from the model (including its finer splits) |
| LightGBM, full | All allowed features (Section 9.1) | Against matched LightGBM | Gain from extra features |

Both LightGBM versions use the same constraints and tuning budget, each tuned separately. The two gains add up to the total gap between the scorecard and full LightGBM.

**How far to tune.** Set each model's explanation requirement first, then tune within it:

| Model | Required explanation | What may be tuned |
| --- | --- | --- |
| Scorecard | Exact points per feature | Bins and features |
| EBM | Exact curve per feature | Smoothing, number of pairs |
| LightGBM | Stable top reasons (SHAP) with fixed directions | Tree size, learning rate, bins |
| TabNet | Top features from masks and SHAP | Steps, width, sparsity penalty |

Give each model the same tuning budget (number of trials), so that differences do not come from effort. Check that reasons are stable: refit on resamples and record how often a loan's top three reasons stay the same.

## 7. Adaptation experiment

Apply each strategy to the scorecard, matched LightGBM and full LightGBM:

1. **Frozen:** no change after pre-crisis training.
2. **Recalibrated:** update only the intercept and slope of the log odds.
3. **Refitted:** keep the structure (bins or trees), update the weights or leaf values.
4. **Retrained:** rebuild on a rolling window that includes crisis loans.

This separates the effect of the model type from the effect of having newer data.

At each update date, use only outcomes that were observable then, with the same 24-month default definition. A model updated in January 2021 can learn from loans originated up to December 2018, whose 24 months include part of the shock, and be tested on 2021 originations. This needs 2018 and 2021 data, and the results are known only once the 2021 loans reach 24 months. The test period is largely a recovery, so describe it as adaptation after the shock.

## 8. Evaluation

- **Ranking:** AUC, Gini and Kolmogorov–Smirnov statistic.
- **Calibration:** observed versus expected defaults, calibration slope, decile table and Brier score.
- **Stability:** Population Stability Index for scores and features.

**Same loans for every model.** Draw the samples once with a fixed random seed, save the loan IDs, and reuse them for every model. Train on the same loans and test on the same loans. Use all test loans where possible. Where a smaller sample is needed (SHAP values, timing), draw one random sample of 10,000 loans and use it for all models.

The main measure is the change from control to crisis, comparing a model A with a model B:

$$
\Delta_{A,B} = (\mathrm{AUC}^{A}_{crisis} - \mathrm{AUC}^{A}_{control}) - (\mathrm{AUC}^{B}_{crisis} - \mathrm{AUC}^{B}_{control})
$$

Report it for matched LightGBM against the scorecard, then full LightGBM against matched LightGBM. A positive value means A degraded less.

Put a paired bootstrap 95% confidence interval on each: in every resample, draw loans once and score all models on that same draw. This removes differences caused by luck in which loans were picked. If the interval includes zero, the data do not show a difference.

Explain both models (scorecard points and SHAP values) to see which features changed in importance.

## 9. Data cleaning

Clean data comes first. What gets removed depends on the target and on the explanation each model owes.

**Rules for all models**

1. One row per loan, with features from the first record only.
2. Delete rows only if the outcome cannot be determined, or the record is duplicated or impossible.
3. Keep missing values, as their own bin or category (TabNet needs a fill value plus a missing flag).
4. Delete features that are constant, unknown at decision time, or identifiers.
5. Judge outliers by whether they are errors, not by whether they are unusual. Crisis borrowers may be unusual.

**What the two quarters contain**

| Item | 2019Q1 | 2019Q2 |
| --- | --- | --- |
| Missing credit score | 413 | 466 |
| Missing DTI | 100 | 122 |
| Blank co-borrower score | 191,969 | 221,227 |
| Blank mortgage insurance percentage | 215,378 | 260,261 |
| Paid off early within 24 months | 187,772 (54.9%) | 227,732 (55.9%) |

A blank in the co-borrower or insurance field usually means none exists. Add a yes/no flag and check it against the number of borrowers and LTV.

**By model**

| Model | Features | Bins |
| --- | --- | --- |
| Scorecard | Few, stable, each explainable in one sentence | Few, monotonic |
| LightGBM | Wider set, dropping any that are inconsistent across years | Many allowed, then tested against fewer |
| TabNet | Same set as LightGBM, scaled numbers and category codes | None required |

**Deletion log**, one per dataset:

| Dataset | Rule | Rows or features removed | Reason | Models affected |
| --- | --- | --- | --- | --- |
| 2019Q1 and Q2 | Drop amortisation type (Loan repayment) | 1 feature | Constant (all fixed-rate) | All |

There is one target (Section 3), so each dataset has one labelled table.

### 9.1 Feature choice and data leakage

| Group | Features |
| --- | --- |
| Loanee | `fico`, `co_fico`, `dti`, `n_borrowers`, `first_buyer` |
| Loan | `upb`, `ltv`, `cltv`, `term`, `purpose`, `channel`, `mi_pct` |
| Property | `prop_type`, `units`, `occupancy` |

Fit each model on loanee only, then loan and property only, then all. This shows how much the decision depends on the person and how much on the product.

A feature is allowed only if the answer to all three is yes:

1. Would the lender know it at the moment of decision?
2. Is its value recorded as it was then, not updated later?
3. Is it free of the lender's own risk verdict? (`rate` fails this.)

Never use `default`, `default_incl_forb`, `prepaid24`, `ever_forb`, `max_age` or any monthly performance field. Fit bins, fill values and scaling on training data only.

### 9.2 What default looks like, and over what time

Here default means 90+ days late or loss of the home (Section 3). Cumulative default rates show how much the time window matters:

| Loan age | 2019Q1 | 2019Q2 |
| --- | --- | --- |
| 6 months | 0.08% | 0.08% |
| 12 months | 0.32% | 0.94% |
| 18 months | 3.90% | 4.39% |
| 24 months | 5.35% | 4.99% |

Loans of the same age reach COVID-19 at different calendar dates, and a 12-month window catches little of the shock, especially for Q1. **We therefore use 24 months everywhere.** The table is only the evidence for that choice.

A monthly (discrete-time hazard) model predicts the chance of first default in month t for a loan still active:

$$
PD_T=\sum_{t=1}^{T}h_t\,S_{t-1},\qquad S_t=\prod_{k=1}^{t}(1-h_k-q_k)
$$

Here $h_t$ is the default hazard, $q_t$ the prepayment hazard and $S_t$ the chance the loan is still active.

| Model | Main output | Extension |
| --- | --- | --- |
| Scorecard | 24-month PD | None, to stay simple |
| LightGBM | 24-month PD | Monthly hazard, summed to 24 months |
| TabNet | 24-month PD | Monthly hazard, summed to 24 months |

All three are compared on 24-month PD.

## 10. Binning and Weight of Evidence

For bin i, with g and b the good and bad loans in the bin and G and B the totals:

$$
\mathrm{WoE}_i=\ln\frac{g_i/G}{b_i/B}\qquad \mathrm{IV}=\sum_i\left(\frac{g_i}{G}-\frac{b_i}{B}\right)\mathrm{WoE}_i
$$

Bins are chosen to maximise IV, with at least 5% of loans in each and WoE moving in one direction. An illustration on the 2019Q1 credit score, with hand-picked bins (413 missing loans not shown):

| Credit score | Loans | Defaults | Default rate | WoE |
| --- | --- | --- | --- | --- |
| Below 680 | 35,469 | 4,649 | 13.11% | -0.981 |
| 680–719 | 64,302 | 5,597 | 8.70% | -0.523 |
| 720–749 | 62,334 | 3,589 | 5.76% | -0.078 |
| 750–779 | 76,302 | 2,709 | 3.55% | 0.429 |
| 780 and above | 103,045 | 1,732 | 1.68% | 1.196 |

For the lowest bin, g = 30,820, b = 4,649, G = 323,571 and B = 18,294, so WoE = ln(0.0952 / 0.2541) = -0.981. The IV is 0.52 for credit score, 0.21 for DTI and 0.10 for CLTV. Final bins must be fitted on the pre-crisis training years, not on 2019.

## 11. The model ladder: accuracy against explanation

Each step is expected to give a weaker explanation. Whether it also gives higher accuracy is the hypothesis to test. On tables of this kind, boosted trees often match or beat neural networks.

| Level | Model | What a declined client can be told |
| --- | --- | --- |
| 1 | WoE scorecard | Exact points lost on each feature |
| 2 | Explainable Boosting Machine | Exact effect of each feature curve and chosen pairs |
| 3 | Monotonic LightGBM | Estimated reasons, with guaranteed directions |
| 4 | Unconstrained LightGBM | Estimated reasons only |
| 5 | TabNet | Which features it attended to, plus estimated reasons |
| 6 | Plain neural network (MLP) | Estimated reasons only, hardest to verify |

The order of levels 4 and 5 is a judgement: TabNet has built-in masks, but its inner calculations are harder to follow than a tree's.

**Level 1: scorecard.** The weights maximise the log-likelihood.

$$
p_i=\frac{1}{1+e^{-z_i}},\quad z_i=\beta_0+\sum_j\beta_j\,\mathrm{WoE}_{ij},\quad \ell(\beta)=\sum_i\left[y_i\ln p_i+(1-y_i)\ln(1-p_i)\right]
$$

**Level 2: additive model.** Each weighted bin is replaced by a learned curve, plus a few pairs.

$$
\ln\frac{p}{1-p}=\beta_0+\sum_j f_j(x_j)+\sum_{(j,k)}f_{jk}(x_j,x_k)
$$

**Levels 3 and 4: boosted trees.** Trees are added one at a time. With first and second derivatives of the loss g and h, summed over a leaf as G and H, the best leaf value is w.

$$
z^{(m)}=z^{(m-1)}+\eta f_m(x),\quad g_i=p_i-y_i,\quad h_i=p_i(1-p_i),\quad w^*=-\frac{G}{H+\lambda}
$$

A split into left and right leaves is kept if its gain is positive.

$$
\mathrm{Gain}=\frac{1}{2}\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma
$$

**Levels 5 and 6: neural networks.** In an MLP, layers mix all features, so no single weight belongs to one feature.

$$
p=\sigma\left(W_2\,\mathrm{ReLU}(W_1x+b_1)+b_2\right)
$$

TabNet instead chooses a mask $M_k$ over the features at each step $k$. $P_{k-1}$ discounts features already used, and $a_{k-1}$ comes from the previous step.

$$
M_k=\mathrm{sparsemax}\left(P_{k-1}\odot h_k(a_{k-1})\right),\qquad P_k=\prod_{j=1}^{k}(\gamma-M_j)
$$

**SHAP reasons.** The contribution of feature j averages its effect over all subsets S of the other features F.

$$
\phi_j=\sum_{S\subseteq F\setminus\{j\}}\frac{|S|!\,(|F|-|S|-1)!}{|F|!}\left[v(S\cup\{j\})-v(S)\right]
$$

**Recalibration** (adaptation strategy 2) fits only two numbers, a and b.

$$
\mathrm{logit}(p_{new})=a+b\,\mathrm{logit}(p_{old})
$$

Credit scoring of individuals is high-risk under the EU AI Act, so weaker explanations are a real cost to weigh against any accuracy gain.

## 12. Recording findings

**Dataset viability**

| Dataset | Loans | Time covered | Relevant features | Verdict |
| --- | --- | --- | --- | --- |
| Fannie Mae 2019Q1 | 341,865 | COVID-19 inside 24 months | Credit score, DTI, LTV; no income | Usable as crisis test |
| Fannie Mae 2019Q2 | 407,389 | COVID-19 reached earlier in loan life | Same layout | Usable as crisis test |
| Pre-2018 quarters | To obtain | Before the shock | To check | Needed for training |

**Cleaning record:** the deletion log in Section 9, with one line of justification per rule, noting relevance to the research question and which model needed it.

**Accuracy against speed.** Run all models on identical data and hardware, and repeat each run 5 times.

| Model | AUC | Log loss | Calibration slope | Training time | Scoring time per 10,000 loans | Explanation time per loan | Explanation level |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Scorecard | | | | | | | 1 |
| EBM | | | | | | | 2 |
| LightGBM, matched features | | | | | | | 3 |
| LightGBM, full (monotonic) | | | | | | | 3 |
| Unconstrained LightGBM | | | | | | | 4 |
| TabNet | | | | | | | 5 |
| MLP | | | | | | | 6 |

Plot AUC against scoring time and against explanation level. A model is worth keeping only if no other is at least as good on accuracy, speed and explanation at once.

## 13. Limitations

- Only loans Fannie Mae acquired are observed, so rejected applicants are missing.
- Counting forbearance includes borrowers who paused payments as a precaution and later caught up, so it can overstate lasting distress.
- Government support and forbearance changed how COVID-19 distress turned into default, so results may not carry over to other crises.
- Defaults are rare, so estimates can be noisy.
- There is no income field, so ratios such as loan-to-income cannot be built.
- Both quarters supplied are exposed to the shock, so neither can serve as the pre-crisis baseline.

## 14. Order of work

1. Turn the loading, labelling and cleaning into one function that takes a quarter.
2. Obtain 2014–2018 and 2021 quarters and tabulate loans and defaults by quarter.
3. Fit the scorecard, then EBM, matched LightGBM and full LightGBM, then TabNet and the MLP.
4. Run the frozen test on the control and crisis sets.
5. Run the adaptation experiment and fill in the accuracy and speed table.
