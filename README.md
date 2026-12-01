# parallax

*explainable machine learning · correlated measurements*

Two nearly interchangeable synthetic study proxies can yield similar prediction errors while assigning importance to different variables. I compare three ridge fits on a fixed test sample and report permutation importance as a descriptive increase in MSE.

| Model | Test RMSE |
|---|---:|
| Proxy A | 1.1203 |
| Proxy B | 1.0227 |
| Both proxies | 0.9967 |

![Pilot results](results/summary.svg)

The result illustrates the dependence of importance on model specification. Permutation importance under correlation is not causal evidence. This is a restricted illustration, not an estimate of a complete Rashomon set. See [Fisher, Rudin & Dominici (2019)](https://www.jmlr.org/papers/v20/18-760.html).

Run: `pip install -r requirements.txt`, then `python run.py`. The CSV includes numerical results; all data are simulated.
