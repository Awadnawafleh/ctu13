# Clustering Analysis on the NSL-KDD Cybersecurity Dataset

**Course:** AI in Cyber Security
**Institution:** Princess Sumaya University for Technology — King Hussein School for Computing Sciences — Cybersecurity Department
**Assignment:** Apply clustering techniques to a real-world cybersecurity dataset to identify hidden structures, anomalies, or threat patterns.

---

## 1. Dataset

This project uses the **NSL-KDD** dataset, taken from the
[Awesome-Cybersecurity-Datasets](https://github.com/shramos/Awesome-Cybersecurity-Datasets) list.
NSL-KDD is the cleaned, deduplicated successor of the classic KDD'99 network-intrusion benchmark.

| Property | Value |
| --- | --- |
| Records (training) | 125 973 |
| Records (test) | 22 544 |
| Features | 41 (3 categorical + 38 numeric) + label + difficulty |
| Categorical features | `protocol_type`, `service`, `flag` |
| Target labels | `normal` + 22 specific attack names (test set adds 17 more) |

The 22 attack names map to **4 super-classes** plus `Normal`:

* **DoS** — Denial of Service (e.g. `neptune`, `smurf`, `back`)
* **Probe** — Surveillance / scanning (e.g. `nmap`, `portsweep`, `satan`)
* **R2L** — Remote-to-Local unauthorized access (e.g. `guess_passwd`, `warezmaster`)
* **U2R** — User-to-Root privilege escalation (e.g. `buffer_overflow`, `rootkit`)

### Cybersecurity relevance

NSL-KDD is one of the most widely used benchmarks for **Network Intrusion Detection Systems (NIDS)**.
Each record is a single TCP/UDP/ICMP connection summarised with traffic-volume,
content, and host-based features. Clustering NSL-KDD without labels lets us answer
questions a defender actually has at the network edge:

* Are there *natural* behavioural groups inside the traffic?
* Do these groups correspond to attack families, even when no labels exist?
* Can a density-based detector flag rare and stealthy attacks (R2L / U2R)
  that supervised models routinely miss?

---

## 2. Project structure

```
nslkdd_clustering/
├── clustering_nslkdd.ipynb     # Full executed notebook
├── README.md                   # This file
├── requirements.txt            # Python dependencies
├── report.pdf                  # Final report
├── data/
│   ├── KDDTrain+.txt           # Training set (raw)
│   └── KDDTest+.txt            # Test set (raw, included for reference)
├── figures/                    # PNG figures produced by the notebook
│   ├── 01_class_distribution.png
│   ├── 02_pca_variance.png
│   ├── 03_elbow_silhouette.png
│   ├── 04_kmeans_heatmap.png
│   ├── 05_kdistance.png
│   ├── 06_dbscan_heatmap.png
│   └── 07_pca_clusters.png
└── outputs/                    # CSV / JSON artefacts
    ├── comparison.csv
    ├── kmeans_cluster_vs_category_counts.csv
    ├── kmeans_cluster_vs_category_percent.csv
    ├── dbscan_cluster_vs_category_counts.csv
    ├── dbscan_cluster_vs_category_percent.csv
    ├── dbscan_noise_breakdown.csv
    └── metrics.json
```

---

## 3. Preprocessing & feature engineering

1. **Load** `KDDTrain+.txt` with the 41-feature schema and the trailing `label`/`difficulty`.
2. **Map** the 22 raw attack labels into the 5 super-classes (`Normal`, `DoS`, `Probe`, `R2L`, `U2R`).
3. **Drop the target columns** (`label`, `difficulty`, `attack_category`) before any clustering — the assignment requires unsupervised analysis. They are kept aside *only* for post-hoc interpretation.
4. **Drop constant features** that carry zero information for clustering
   (e.g. `num_outbound_cmds`, which is always 0).
5. **Stratified sampling** (≈ 50 000 rows) to keep DBSCAN and silhouette scoring tractable while preserving class proportions.
6. **One-hot encode** the three categorical columns (`protocol_type`, `service`, `flag`).
7. **Standardize** all features with `StandardScaler` so distance-based algorithms
   are not dominated by features with very different scales (e.g. `src_bytes`).
8. **PCA** keep enough components to retain **90 % of variance** — this denoises the data
   for DBSCAN and gives a 2-D projection for plotting.

---

## 4. Clustering methodology

### Algorithm 1 — K-Means (partitional)

* **Optimal k:** searched `k ∈ [2, 10]` using the **Elbow method** (within-cluster sum of squares)
  and **Silhouette** score. The selection rule is *highest silhouette*.
* **Best k:** the silhouette curve peaks at **k = 10**.
* Final model: `KMeans(n_clusters=10, n_init=20, random_state=42)`.

### Algorithm 2 — DBSCAN (density-based, anomaly-aware)

* `min_samples = 10` (rule-of-thumb 2 × dimensionality of the reduced PCA space).
* `eps` chosen via the **k-distance plot** (knee of the sorted distance to the
  `min_samples`-th nearest neighbour), then refined on a small grid.
* Selected `eps ≈ 1.38`, producing **dense clusters** plus a small **noise (-1)** bucket
  that acts as the anomaly set.

---

## 5. Evaluation

Internal metrics (using only the data, no labels):

| Algorithm | Clusters | Silhouette ↑ | Davies–Bouldin ↓ | Calinski–Harabasz ↑ | Noise |
| --- | --- | --- | --- | --- | --- |
| K-Means | 10 | 0.285 | 1.163 | 2 097 | — |
| DBSCAN | many\* | **0.750** | **0.244** | — | 2.0 % |

\*DBSCAN forms one large dense cluster plus many small dense pockets;
internal metrics are computed only on non-noise points.

External metrics — measure agreement with the 5 super-classes
(used **only** for interpretation, not for fitting):

| Algorithm | ARI | NMI |
| --- | --- | --- |
| K-Means | **0.55** | **0.51** |
| DBSCAN | 0.25 | 0.39 |

K-Means recovers the global structure that lines up with attack families;
DBSCAN excels at isolating rare/stealthy traffic into a noise bucket.

---

## 6. Results & cybersecurity interpretation

### What the K-Means clusters represent

The crosstab `outputs/kmeans_cluster_vs_category_percent.csv` shows that
several clusters are **near-pure** for one attack family:

* Cluster 0, 5 → **≥ 97 % DoS** (volumetric flooding behaviour)
* Cluster 8     → **100 % Normal**
* Cluster 3     → **87 % Probe** (scanning behaviour)
* Cluster 1, 6, 9 → mostly Normal with a small DoS/Probe contamination
* Cluster 7     → mixed Normal + R2L (stealthy login-style traffic)

So K-Means captures **behavioural archetypes** even without ever seeing a label —
which means a small set of centroids could be used as a fast first-pass screener
at the network edge.

### What DBSCAN reveals — the anomaly story

DBSCAN sends only ~2 % of the points to the noise bucket, but that bucket is
**massively enriched** in the rare attack families (`outputs/dbscan_noise_breakdown.csv`):

| Category | Share in noise | Share overall | Lift |
| --- | --- | --- | --- |
| **U2R** | 1.6 % | 0.04 % | **∞** |
| **Probe** | 39.8 % | 9.3 % | **4.3×** |
| **R2L** | 2.5 % | 0.8 % | **3.1×** |
| Normal | 49.7 % | 53.5 % | 0.93× |
| DoS | 6.4 % | 36.5 % | 0.18× |

Reading the table:

* **U2R** records — the rarest and most dangerous (privilege escalation) — appear
  *only* in the noise bucket. DBSCAN flags them automatically without a label.
* **Probe** is over-represented by 4.3×, **R2L** by 3.1×.
* DoS is *under*-represented because volumetric attacks form their own dense cluster, not noise.

This is the textbook behaviour you want from an **unsupervised anomaly detector**.

### Combined cybersecurity insight

1. *Volumetric* attacks (DoS, Probe) are highly structured and can be summarised
   by a handful of K-Means centroids — useful as a fast rule-of-thumb screener.
2. *Stealthy* attacks (R2L, U2R) do not form their own dense cluster; they look
   statistically similar to normal traffic on a per-connection basis. A density-based
   detector that watches the noise bucket is the right second layer for these.
3. K-Means + DBSCAN together mirror how production SOC pipelines work:
   deterministic rules for known patterns, plus an anomaly detector for the long tail.
4. Labels are **not** required to obtain useful structure — the same approach can
   be applied to brand-new traffic where labels are unavailable.

---

## 7. How to run

```bash
# 1. clone the repo and enter it
git clone <this-repo-url>
cd nslkdd_clustering

# 2. (optional) create a virtual environment
python -m venv .venv
source .venv/bin/activate            # on Windows: .venv\Scripts\activate

# 3. install dependencies
pip install -r requirements.txt

# 4. open the notebook and run all cells
jupyter notebook clustering_nslkdd.ipynb
```

The dataset files (`KDDTrain+.txt`, `KDDTest+.txt`) are already in `data/`.
If they are missing, they can be re-downloaded from the public mirror
[defcom17/NSL_KDD](https://github.com/defcom17/NSL_KDD).

Running the whole notebook end-to-end takes ~3 minutes on a modern laptop and
regenerates every figure in `figures/` and every CSV/JSON in `outputs/`.

---

## 8. Reproducibility

* All randomized steps use `random_state=42`.
* The exact library versions are pinned in `requirements.txt`.
* Sampling, scaling, and PCA are all deterministic given the seed.

---

## 9. References

* Tavallaee, M., Bagheri, E., Lu, W., & Ghorbani, A. A. (2009).
  *A detailed analysis of the KDD CUP 99 data set.*
  IEEE Symposium on Computational Intelligence for Security and Defense Applications (CISDA).
* shramos. *Awesome-Cybersecurity-Datasets.* GitHub. https://github.com/shramos/Awesome-Cybersecurity-Datasets
* defcom17. *NSL-KDD mirror.* GitHub. https://github.com/defcom17/NSL_KDD
