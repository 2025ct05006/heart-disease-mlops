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
- Duplicates: 0 found (checked via df.duplicated().sum())
- Outliers: chol max 564, trestbps max 200, oldpeak max 6.2 — plausible clinical
  extremes, kept (not errors); scaling (LR) and tree-splits (RF) both handle them

## 14 Oct: Modelling (Tasks 2-3)
- 80/20 stratified split (seed 42); 5-fold stratified CV on train; GridSearchCV on ROC-AUC
- Pipeline: StandardScaler (numeric + ca), OneHot (cp, restecg, slope, thal), passthrough (sex, fbs, exang)
- CV ROC-AUC: logreg_baseline 0.891, logreg_tuned 0.896, rf_baseline 0.888, rf_tuned 0.903 (std ~0.06)
- Differences are within noise. Selected logreg_tuned: wins CV acc/precision/recall,
  simpler, faster, interpretable. Original rule (max CV AUC) refined to
  "prefer simpler within 0.01" after seeing CV results; test set not used to choose
- Test (n=60): acc 0.867, precision 0.885, recall 0.821, AUC 0.951 (noisy, 3-patient gap vs RF)
- Limitation: recall 0.82 means ~1 in 5 diseased patients missed; threshold could be lowered

## 15 Oct: CI/CD verification (Task 5) — complete
- Run #3 (lint failure): flake8 E261 caught before any tests ran. Unit tests/Train
  model both skipped (grey). Proves fail-fast at the cheapest possible stage.
- Run #4 (test failure): lint passed, pytest caught the wrong assertion with a full
  diff (index 3, 1 != 0), 1 failed / 5 passed reported, Train model skipped. Proves
  the pipeline won't train/deploy a model on top of unverified code.
- Run #5 (revert): all 10 steps green, full pipeline incl. training succeeded in 1m32s.
- Conclusion: pipeline correctly blocks bad code at lint, blocks bad logic at test,
  and only proceeds to train when both gates pass.

## 16 Oct: Monitoring (Task 8) — replica-scoped metrics limitation
- Each pod replica keeps its own in-memory Prometheus counters (prometheus_client
  default behavior). With 2 replicas behind the LoadBalancer Service, a single
  /metrics scrape only reflects whichever pod the load balancer routed to, not
  combined traffic across replicas.
- For clean, interpretable demo dashboards, scaled to 1 replica during Checkpoint D
  only. Production fix would require either Prometheus's pod-based service discovery
  (scrape each pod individually via Kubernetes SD) or a shared metrics backend
  (e.g. push gateway) instead of in-process counters.
- This is a known real-world pattern/limitation, not a bug in the implementation.
## 16 Oct: Checkpoints B-D complete
- Dockerfile built (heart-disease-api:v1, 1.31GB disk/298MB content), verified
  identical predictions locally and containerized
- Kubernetes: Minikube cluster, Deployment (2 replicas, readiness/liveness probes
  on /health, resource limits), LoadBalancer Service (NodePort pinned to 32321)
- Survived a mid-session power cut: full environment recovery (Docker Desktop
  restart, minikube delete+recreate, NodePort re-pinned) - documented as evidence
  of operational resilience
- Monitoring: Prometheus scraping /metrics (5s interval), Grafana dashboard
  "Heart Disease API Monitoring" with request count + latency panels
- Discovered and documented: per-replica metric isolation (each pod keeps its own
  in-memory Prometheus counters; scaled to 1 replica for clean demo data)
- Recorded ~2:40 pipeline demo video covering data/training/CI/CD/Docker/K8s
  (Prometheus portion timed out during recording, covered instead by static
  screenshots of targets page + Grafana dashboard)

