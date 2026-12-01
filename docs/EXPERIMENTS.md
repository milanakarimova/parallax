# parallax

*explainable machine learning · correlated measurements*

Two nearly interchangeable synthetic study proxies can yield similar prediction errors while assigning importance to different variables. I compare three ridge fits on a fixed test sample and report permutation importance as a descriptive increase in MSE.

| Model | Test RMSE |
|---|---:|
| Proxy A | 1.1203 |
| Proxy B | 1.0227 |
| Both proxies | 0.9967 |

![Pilot results semantically retained](../results/summary.svg)

The result illustrates the dependence of importance on model specification. Permutation importance under correlation is not causal evidence. This is a restricted illustration, not an estimate of a complete Rashomon set. See [Fisher, Rudin & Dominici (2019)](https://www.jmlr.org/papers/v20/18-760.html).

Run: `pip install -r requirements.txt`, then `python run.py`. The CSV includes numerical results; all data are simulated.

## Extended study · individual and joint attribution

The pilot compares different model specifications. The extended experiment holds the model family fixed and varies the correlation between two measurements of an underlying fictional study variable. It uses 40 simulated replicates at each of three measurement-noise settings, independent held-out observations, and ten permutations per estimate. Joint permutation moves the two proxy columns together, preserving their pairing.

| Mean correlation | Mean RMSE | Proxy A | Proxy B | Joint |
|---:|---:|---:|---:|---:|
| 0.9774 | 1.0538 | 4.6177 | 4.3699 | 17.5263 |
| 0.7962 | 1.4185 | 4.4556 | 4.3521 | 15.7543 |
| 0.4935 | 1.9985 | 4.0105 | 3.9332 | 11.8317 |

Importance is the increase in held-out MSE. The joint quantity is not the sum of individual quantities.

![Extended study](../study_results/study.svg)

The analysis is descriptive and does not identify causal effects. Individual permutations may break dependencies in the synthetic features; jointly permuting the pair asks a different question, not a correction or ground truth. Results across noise settings share random seeds and are not independent between settings.

Run `python study.py`. Full replicate-level outputs are in `study_results/`.


## Reproducibility and verification

Run `python study.py` for the extended study and `python tests/test_reproducibility.py` for the regression checks. The tests regenerate both experiments in an isolated temporary directory and compare every committed numerical CSV against the new output (relative tolerance 1e-7, absolute tolerance 1e-9); they also check the expected replicate count and generated figures. Both checks passed locally with Python 3.12.14 and the pinned dependencies. CI repeats these checks in GitHub Actions.

The experiments are educational simulations; no claims of novel algorithms, publication, or real-world validity are made. Code and analysis were prepared with AI assistance and should be independently reviewed before academic use.


## Empirical study · real data

[Wine Quality, UCI](https://doi.org/10.24432/C56S3T), red subset (1,599 rows; 1,359 after retaining first instances of identical feature vectors). Across 30 holdouts, mean increases in held-out MSE are 0.00204 (free sulfur dioxide), 0.01534 (total), and 0.00962 (joint permutation). Contrary to the simulated proxy example, joint increase is smaller than total alone. Permutation importance is model-dependent and nonadditive; results do not identify causal effects. Duplicate handling changes the analyzed sample.

![Empirical study](../empirical_results/empirical.svg)

Reproduce with `python empirical.py` and `python tests/test_empirical.py`. The script retrieves the documented public mirror and verifies its normalized SHA-256 fingerprint; alternatively, pass the matching CSV path as the first argument and set DATA_FILE to that path when running the tests. Raw records are not included in this repository. Both empirical tests passed locally; for external datasets the verified local file was supplied. This is a literature-informed empirical project, not a claim of a previously unpublished method.
