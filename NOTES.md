# Project Notes: Heart Disease MLOps

## 14 Oct: Setup
- Windows, Python 3.13.5, Docker Desktop (WSL2), Minikube 1.39, kubectl 1.36
- Private repo; professor access: TODO (username)

## 14 Oct: Data (Task 1)
- Source: UCI Heart Disease (id 45) via ucimlrepo -> data/raw/heart_raw.csv
- 303 rows, 13 features. cp, restecg, slope, thal are categorical codes
- Target 0-4 binarised: 0 = no disease, 1-4 = disease (164 vs 139)
- Missing: ca (4), thal (2), 6 rows, no overlap
- DECISION: drop them. Imputing would invent clinical test results; only 2%
  of data; class balance unchanged
- Consequence: API requires ca and thal (422 if missing)
- Duplicates: TODO
- Outliers: TODO

## Results log (fill as we go)
- CV scores: TODO
- Best model + params: TODO