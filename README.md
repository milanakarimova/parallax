# parallax

*explainable machine learning · correlated measurements · attribution nonadditivity*

## Abstract

What does a joint feature-attribution estimate tell us that individual estimates do not? This project contrasts individual and grouped permutation importance on synthetic proxy measurements and real wine quality data, then audits nonadditivity on matched test splits.

## Research positioning and contribution

Fisher, Rudin & Dominici (2019) distinguish a single model's variable reliance from reliance across a class of well-performing models; Au et al. (2022) already introduce grouped importance. Thus grouped permutation itself is not new. The specific contribution here is a transparent paired comparison of the signed contrast between joint and summed individual estimates, and its reversal between a simple synthetic proxy system and a real measurement pair. The finding is limited to the studied model, features and datasets.

## Methodology

The synthetic study varies three proxy-noise settings (40 seeds per setting). The empirical study uses the UCI red wine subset, 1,359 records after retaining first occurrences of identical feature vectors. Thirty holdouts fit a standardized ridge model on training data. Individual and paired-column permutations are evaluated on held-out data. The audit computes joint minus both individual increases on the same split; it does not treat repeated splits as independent observations.

## Results

| Setting | Mean joint minus sum of individual MSE increases |
|---|---:|
| Synthetic proxy noise SD 0.15 | 8.5387 |
| Synthetic proxy noise SD 0.50 | 6.9465 |
| Synthetic proxy noise SD 1.00 | 3.8880 |
| Real Wine Quality | −0.007763 |

The real contrast was negative in all 30 observed holdouts. Raw values are not directly comparable across datasets with different outcome scales. The sign reversal is descriptive and does not establish a universal relationship.

![Paired audit](audit_results/audit.svg)

## Reproduce

```sh
python -m pip install -r requirements.txt
python run.py
python study.py
python empirical.py
python audit.py
python tests/test_reproducibility.py
python tests/test_empirical.py
python tests/test_audit.py
```

External data may be provided as a verified local CSV using the empirical script argument and DATA_FILE environment variable for tests. See [full experiment documentation](docs/EXPERIMENTS.md) for dataset provenance, all prior result tables, and source limitations. 

The paired-audit test passed locally. Prior Python empirical and reproduction checks also passed locally; GitHub workflow results are a separate verification step.

## Limitations and responsible interpretation

Joint permutation changes a different intervention on model inputs than individual permutation. Correlations and scale affect estimates; no causal interpretation follows. The wine pair was not selected through preregistration. One real dataset and one model family do not establish generality; the contrast is not a new attribution algorithm.

## Related literature and datasets

- [Fisher, Rudin & Dominici (2019), JMLR](https://www.jmlr.org/papers/v20/18-760.html)
- [Au et al. (2022), Grouped feature importance and combined features effect plot](https://doi.org/10.1007/s10618-022-00840-5)
- [Cortez et al. (2009), UCI Wine Quality](https://doi.org/10.24432/C56S3T)

## Research status

This is an undergraduate exploratory research portfolio, not a peer-reviewed paper. Code and analysis were prepared with AI assistance and should be independently reviewed. The contributions are specific empirical comparisons and audit artifacts, not claims that a method or finding is globally unprecedented.
