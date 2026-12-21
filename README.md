Build prediction models for probability of credit loan defaults prior to and during times of crisis, with each model variying in extent of explanation.
Objectives include:

-We only use what was known at approval (origination file).

-Only keep the loans whose outcome was already known within a 24-month window.

-Clear target (90+ days late count as defaults)

-Drop unethical features (state, postcode, MSA, interest rate etc)

-Check missing values (9999 style codes for credit_score, dti and ltv codes)

-Build features from raw columns (ltv, cltv, dti)

-Split by date (train before + test after crisis)


