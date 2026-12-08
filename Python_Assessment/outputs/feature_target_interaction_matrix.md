# Feature-Target Interaction Matrix & Multicollinearity Audit

## 1. Feature-to-Target Association Matrix (Ranked by |Pearson r|)

| feature | pearson_r_target | abs_pearson_r | pearson_p_value | spearman_rho_target | mutual_info | direction | r_squared_with_others | vif |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| thal | 0.5221 | 0.5221 | 1.3894e-22 | 0.5187 | 0.1482 | Positive (Risk-Increasing) | 0.3375 | 1.51 |
| ca | 0.46 | 0.46 | 2.8325e-17 | 0.4881 | 0.1341 | Positive (Risk-Increasing) | 0.2617 | 1.354 |
| exang | 0.4319 | 0.4319 | 3.3658e-15 | 0.4319 | 0.0964 | Positive (Risk-Increasing) | 0.2776 | 1.384 |
| oldpeak | 0.4245 | 0.4245 | 1.0976e-14 | 0.4134 | 0.1247 | Positive (Risk-Increasing) | 0.4318 | 1.76 |
| thalach | -0.4172 | 0.4172 | 3.457e-14 | -0.4235 | 0.0548 | Negative (Protective/Inverse) | 0.3853 | 1.627 |
| cp | 0.4144 | 0.4144 | 5.2507e-14 | 0.472 | 0.133 | Positive (Risk-Increasing) | 0.241 | 1.318 |
| slope | 0.3392 | 0.3392 | 1.3538e-09 | 0.3644 | 0.0873 | Positive (Risk-Increasing) | 0.4051 | 1.681 |
| sex | 0.2768 | 0.2768 | 9.8519e-07 | 0.2768 | 0.0235 | Positive (Risk-Increasing) | 0.2303 | 1.299 |
| age | 0.2231 | 0.2231 | 8.9556e-05 | 0.2367 | 0.008 | Positive (Risk-Increasing) | 0.33 | 1.493 |
| restecg | 0.1692 | 0.1692 | 0.0031324 | 0.1693 | 0.0002 | Positive (Risk-Increasing) | 0.0812 | 1.088 |
| trestbps | 0.1508 | 0.1508 | 0.0085483 | 0.1282 | 0.0 | Positive (Risk-Increasing) | 0.1664 | 1.2 |
| chol | 0.0852 | 0.0852 | 0.13914 | 0.1211 | 0.0794 | Positive (Risk-Increasing) | 0.1257 | 1.144 |
| fbs | 0.0253 | 0.0253 | 0.66138 | 0.0253 | 0.0382 | Positive (Risk-Increasing) | 0.0684 | 1.073 |

## 2. Notable Inter-Feature Correlations (Multicollinearity Check, |r| >= 0.25)

| feature_1 | feature_2 | pearson_r | abs_r |
| --- | --- | --- | --- |
| oldpeak | slope | 0.5775 | 0.5775 |
| age | thalach | -0.3938 | 0.3938 |
| thalach | slope | -0.3856 | 0.3856 |
| cp | exang | 0.3841 | 0.3841 |
| sex | thal | 0.3806 | 0.3806 |
| thalach | exang | -0.3781 | 0.3781 |
| age | ca | 0.3653 | 0.3653 |
| thalach | oldpeak | -0.3431 | 0.3431 |
| oldpeak | thal | 0.3424 | 0.3424 |
| cp | thalach | -0.3344 | 0.3344 |
| exang | thal | 0.3252 | 0.3252 |
| oldpeak | ca | 0.3011 | 0.3011 |
| exang | oldpeak | 0.2882 | 0.2882 |
| slope | thal | 0.2868 | 0.2868 |
| age | trestbps | 0.2849 | 0.2849 |
| thalach | thal | -0.2741 | 0.2741 |
| thalach | ca | -0.2657 | 0.2657 |
| cp | thal | 0.2621 | 0.2621 |
| exang | slope | 0.2577 | 0.2577 |
| ca | thal | 0.2554 | 0.2554 |

### Clinical & Statistical Interpretation
- All Variance Inflation Factor (VIF) values remain well below the standard multicollinearity threshold of `5.0`, indicating no severe redundant collinearity among raw clinical predictors.
- Strongest positive risk drivers include `thal`, `ca`, `exang`, `oldpeak`, and `cp` (asymptomatic/higher code in UCI).
- Strongest inverse (protective) marker is `thalach` (higher maximum exercise heart rate is strongly associated with lower heart disease prevalence).
- Moderate inter-feature correlation between `oldpeak` and `slope` (and between `thalach` and `age` / `exang`) reflects shared physiological stress-test mechanisms.