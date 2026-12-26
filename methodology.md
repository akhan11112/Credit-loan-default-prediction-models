# Methodology: credit scorecards vs machine learning under the COVID-19 shock

Draft methodology. It adapts the structure of Daniel Siretanu's LendingClub methodology to Fannie Mae mortgage data, borrowing the labelling approach of the akhan11112 `covid_2019.ipynb` notebook.

## 1. Research question

When a crisis hits, does a machine-learning model (LightGBM) hold up and adapt better than a bank-style Weight of Evidence (WoE) logistic scorecard?

This splits into two tests:

- **Robustness:** which frozen pre-crisis model loses less performance on crisis loans?
- **Adaptation:** given the same new data, which model recovers faster?

## 2. Data

The source is the Fannie Mae Single-Family Loan Performance file `2019Q1.csv` (about 3.6 GB, pipe-separated, no header). It has 11,962,021 monthly rows covering 341,865 loans. `2019Q2.csv` has the same 114-field layout, with 14,649,207 rows and 407,389 loans.

The same pipeline must also be run on 2014–2017 vintages, and on 2020–2021 for the adaptation test. A 2019 file alone cannot show what changed.

## 3. Target

A loan is a default (`y = 1`) if, at loan age 24 months or less, it is 90+ days delinquent (status 03 or higher) in a month when it is not in forbearance.

In 2019Q1 this gives 4,939 defaults (1.44%). Counting forbearance months too gives 18,294 (5.35%). Third-party sales, short sales, foreclosed property and note sales (zero balance codes 02, 03, 09, 15) also count as default. Run everything on both definitions.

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
| Crisis test | 2019 | Performance through the COVID-19 shock |

The 24-month window of late-2017 loans just reaches early 2020, so report 2017 by quarter. The 2018 vintage is left out because its window partly overlaps the crisis.

All choices (bins, features, settings, cut-offs) are made on the training set only.

## 6. Models

The three main models are the scorecard, LightGBM and TabNet. EBM, unconstrained LightGBM and a plain neural network (MLP) are comparison points along the gradient (Section 11).

**Scorecard.** Bin with `optbinning` (at least 5% of loans per bin, monotonic, missing in its own bin), convert to WoE and fit a logistic regression. Use few, stable features: forward selection with 5-fold cross-validation, kept in at least 4 of 5 resamples, no positive coefficients, VIF at most 5.

**LightGBM.** Monotonic constraints on credit score, DTI and CLTV. It can cut a feature into many more intervals than a scorecard, so test whether that detail survives the crisis: compare small and large settings for `max_bin`, `num_leaves` and feature count.

**TabNet.** A neural network for tables that picks a few features at each decision step. Its masks show which features it looked at, not how much or in which direction they moved the probability.

**How far to tune.** Set each model's explanation requirement first, then tune within it:

| Model | Required explanation | What may be tuned |
| --- | --- | --- |
| Scorecard | Exact points per feature | Bins and features |
| EBM | Exact curve per feature | Smoothing, number of pairs |
| LightGBM | Stable top reasons (SHAP) with fixed directions | Tree size, learning rate, bins |
| TabNet | Top features from masks and SHAP | Steps, width, sparsity penalty |

Give each model the same tuning budget (number of trials), so that differences do not come from effort. Check that reasons are stable: refit on resamples and record how often a loan's top three reasons stay the same.

## 7. Adaptation experiment

Apply each strategy to both model types:

1. **Frozen:** no change after pre-crisis training.
2. **Recalibrated:** update only the intercept and slope of the log odds.
3. **Refitted:** keep the structure (bins or trees), update the weights or leaf values.
4. **Retrained:** rebuild on a rolling window that includes crisis loans.

This separates the effect of the model type from the effect of having newer data.

At each update date, use only outcomes that were observable then. Since 24-month labels arrive late, use a 12-month default window for this experiment (for all four strategies). For example, a model updated in January 2021 can learn from loans originated up to December 2019 and be tested on 2021 originations. Note that this test period is largely a recovery, so describe it as adaptation after the shock.

## 8. Evaluation

- **Ranking:** AUC, Gini and Kolmogorov–Smirnov statistic.
- **Calibration:** observed versus expected defaults, calibration slope, decile table and Brier score.
- **Stability:** Population Stability Index for scores and features.

The main measure is the change from control to crisis, compared between models:

$$
\Delta = (\mathrm{AUC}^{LGBM}_{crisis} - \mathrm{AUC}^{LGBM}_{control}) - (\mathrm{AUC}^{SC}_{crisis} - \mathrm{AUC}^{SC}_{control})
$$

A positive value means LightGBM degraded less. Put a bootstrap 95% confidence interval on it, resampling loans. If the interval includes zero, the data do not show a difference.

Explain both models (scorecard points and SHAP values) to see which features changed in importance.

## 9. Data cleaning

Clean data comes first. What gets removed depends on the target and on the explanation each model owes.

**Rules for all models**

1. One row per loan, with features from the first record only.
2. Delete rows only if the outcome cannot be determined, or the record is duplicated or impossible.
3. Keep missing values, as their own bin or category (TabNet needs a fill value plus a missing flag).
4. Delete features that are constant, unknown at decision time, or identifiers.
5. Judge outliers by whether they are errors, not by whether they are unusual. Crisis borrowers may be unusual.

**By model**

| Model | Features | Bins |
| --- | --- | --- |
| Scorecard | Few, stable, each explainable in one sentence | Few, monotonic |
| LightGBM | Wider set, pruned if unstable across vintages | Many allowed, then tested against fewer |
| TabNet | Same set as LightGBM, scaled numbers and category codes | None required |

**Deletion log**, one per dataset:

| Dataset | Rule | Rows or features removed | Reason | Models affected |
| --- | --- | --- | --- | --- |
| 2019Q1 | Drop amortisation type | 1 feature | Constant (all fixed-rate) | All |

Each target (12 or 24 months, with or without forbearance) gets its own labelled table, built from the same cleaned features.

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

| Loan age | Q1, excl. forbearance | Q2, excl. forbearance | Q1, incl. | Q2, incl. |
| --- | --- | --- | --- | --- |
| 6 months | 0.08% | 0.08% | 0.08% | 0.08% |
| 12 months | 0.32% | 0.25% | 0.32% | 0.94% |
| 18 months | 0.74% | 0.91% | 3.90% | 4.39% |
| 24 months | 1.44% | 1.40% | 5.35% | 4.99% |

Loans of the same age reach COVID-19 at different calendar dates. A 12-month window catches little of the shock, especially for Q1. Use 24 months for the robustness test. The 12-month window in Section 7 is quicker to observe but weaker, so report it alongside a monthly model.

A monthly (discrete-time hazard) model predicts the chance of first default in month t for a loan still active:

$$
PD_T=\sum_{t=1}^{T}h_t\,S_{t-1},\qquad S_t=\prod_{k=1}^{t}(1-h_k-q_k)
$$

Here $h_t$ is the default hazard, $q_t$ the prepayment hazard and $S_t$ the chance the loan is still active.

| Model | Main output | Extension |
| --- | --- | --- |
| Scorecard | 12- and 24-month PD | None, to stay simple |
| LightGBM | 12- and 24-month PD | Monthly hazard |
| TabNet | 12- and 24-month PD | Monthly hazard |

All three must be compared on the same window and target.

## 10. Binning and Weight of Evidence

For bin i, with g and b the good and bad loans in the bin and G and B the totals:

$$
\mathrm{WoE}_i=\ln\frac{g_i/G}{b_i/B}\qquad \mathrm{IV}=\sum_i\left(\frac{g_i}{G}-\frac{b_i}{B}\right)\mathrm{WoE}_i
$$

Bins are chosen to maximise IV, with at least 5% of loans in each and WoE moving in one direction. An illustration on the 2019Q1 credit score, with hand-picked bins (413 missing loans not shown):

| Credit score | Loans | Defaults | Default rate | WoE |
| --- | --- | --- | --- | --- |
| Below 680 | 35,469 | 1,472 | 4.15% | -1.083 |
| 680–719 | 64,302 | 1,526 | 2.37% | -0.506 |
| 720–749 | 62,334 | 878 | 1.41% | 0.026 |
| 750–779 | 76,302 | 645 | 0.85% | 0.542 |
| 780 and above | 103,045 | 412 | 0.40% | 1.295 |

For the lowest bin, g = 33,997, b = 1,472, G = 336,926 and B = 4,939, so WoE = ln(0.1009 / 0.2980) = -1.083. The IV is 0.61 for credit score, 0.16 for DTI and 0.12 for CLTV. Final bins must be fitted on the pre-crisis training years, not on 2019.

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
| Monotonic LightGBM | | | | | | | 3 |
| Unconstrained LightGBM | | | | | | | 4 |
| TabNet | | | | | | | 5 |
| MLP | | | | | | | 6 |

Plot AUC against scoring time and against explanation level. A model is worth keeping only if no other is at least as good on accuracy, speed and explanation at once.

## 13. Limitations

- Only loans Fannie Mae acquired are observed, so rejected applicants are missing.
- Government support and forbearance changed how COVID-19 distress turned into default, so results may not carry over to other crises.
- Defaults are rare, so estimates are noisy, especially over 12 months.
- There is no income field, so ratios such as loan-to-income cannot be built.
- Both quarters supplied are exposed to the shock, so neither can serve as the pre-crisis baseline.

## 14. Order of work

1. Turn the loading, labelling and cleaning into one function that takes a quarter.
2. Obtain pre-2018 quarters and tabulate loans and defaults by quarter.
3. Fit the scorecard, then EBM and LightGBM, then TabNet and the MLP.
4. Run the frozen test on the control and crisis sets.
5. Run the adaptation experiment and fill in the accuracy and speed table.
