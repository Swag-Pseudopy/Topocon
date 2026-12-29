# Topological Convex Clustering (TopoCon)

This repository contains the official Python implementation of **TopoCon: Topology-Aware Clustering where Persistent Homology meets Convex Fusion**.

TopoCon is a novel clustering framework that seamlessly integrates persistent homology from Topological Data Analysis (TDA) with convex optimization. By embedding multiscale topological features (derived from Vietoris-Rips filtrations) into a topology-aware convex clustering model, TopoCon accurately captures intrinsic manifold structures and non-convex geometries that traditional distance-based algorithms miss.

## 📖 Table of Contents
* Overview
* Key Contributions
* Repository Structure
* Installation
* Usage
* Experimental Results
* Ablation Studies & Robustness

## 🔬 Overview

Traditional clustering methods (like k-means, Spectral Clustering) often fail to capture complex structures like nested, multiscale, or intertwined configurations. While standard Convex Clustering guarantees global optimality, it operates purely geometrically and ignores higher-order data structures like loops or voids.

TopoCon bridges this gap by:

1. Constructing local neighborhoods via the $k$-nearest neighbor ($k$-NN) algorithm.


2. Extracting topological features (connected components $H_0$ and loops $H_1$) using Vietoris-Rips filtrations.


3. Embedding these features into a unified Persistence Matrix.


4. Solving a strongly convex optimization problem over the edges of the $k$-NN graph with an ADMM solver, weighted by a Gaussian kernel on the persistence features.


5. Reading the clusters off as the connected components of the $k$-NN edges whose centroids lie within $\tau$ of each other. The number of clusters is not an input.



**The TopoCon Pipeline (Warmup):**
Below is the conceptual framework of TopoCon, illustrating the progression from local neighborhood filtrations to the persistence-matrix-driven convex optimization.

> ![TopoCon Framework/Warmup Diagram](assets/Images/clustering_comparison_panel.png)

**The TopoCon Objective Function:**


$$ \min_{U \in \mathbb{R}^{n \times M}} \left[ \frac{1}{2}\|P - U\|_F^2 + \nu \sum_{\{i,j\} \in \mathcal{E}_k} w_{ij}\|U_i - U_j\|_2 + \frac{\gamma}{2}\|U\|_F^2 \right] $$


*(Where $P$ is the persistence matrix, $\mathcal{E}_k$ is the edge set of the undirected $k$-NN graph, $w_{ij}$ are Gaussian kernel weights, $\nu$ controls fusion strength, and $\gamma$ rescales the centroids by $1/(1+\gamma)$)*.

Row $i$ of $P$ holds the finite $H_0$ lifetimes of the neighborhood of $x_i$ (always $k$ values), followed by its $H_1$ lifetimes. Each block is sorted in non-increasing order and the $H_1$ block is zero-padded.

## ✨ Key Contributions

* **Global Convergence:** The optimization problem is strongly convex, guaranteeing a unique global minimum free from initialization biases.


* **Topology-Aware Fusion:** Neighboring points with similar persistence features are pulled together more strongly. The total weighted fusion penalty never increases with $\nu$, but the path is not a merge-only hierarchy in general.


* **Stability:** For small perturbations that leave the $k$-NN neighborhoods unchanged, the change in the centroids is bounded, and the labels do not change under an explicit margin on $\tau$.



## 📂 Repository Structure

The codebase is organized as follows[cite: 7]:

```text
├── LICENSE
├── README.md
├── main_pipeline.py      # Main entry point to execute experiments
├── run_all.sh            # Shell script to automate the full pipeline execution
├── tests/
│   └── test_topocon.py   # Checks src/topocon.py against the paper
└── src/
    ├── topocon.py        # Core implementation of Topological Convex Clustering
    ├── bcc.py            # Baseline: Bi-Convex Clustering (BCC)
    ├── rcc.py            # Baseline: Robust Convex Clustering (RCC)
    ├── topokmeans.py     # Baseline: Topological k-Means (TKM)
    ├── data_gen.py       # Generators for complex synthetic manifolds
    └── utils.py          # t-SNE plotting helper

```

## ⚙️ Installation

To run the pipeline, ensure you have Python installed along with the required dependencies. We recommend setting up a virtual environment.

```bash
git clone https://github.com/yourusername/Topocon.git
cd Topocon
pip install numpy scipy scikit-learn cvxpy ripser matplotlib pandas gudhi tqdm pytest

```

## 🚀 Usage

You can run individual experiments or the entire benchmark suite using the provided pipeline scripts.

**Run the full experimental pipeline:**

```bash
bash run_all.sh

```

**Run TopoCon on your own data:**

```python
from src.topocon import TopoCon

model = TopoCon(n_neighbors=7, nu=0.1, gamma=1e-3, tau=1e-4)  # defaults
labels = model.fit_predict(X)     # X: (n_samples, n_features), scaled as needed
model.n_clusters_, model.P_, model.U_, model.solver_info_
```

For the ablations, use `homology="h0"` or `"h1"`, and `weights="uniform"`.

**Check the implementation against the paper:**

```bash
python -m pytest tests

```

## 📊 Experimental Results

TopoCon was evaluated against a suite of baseline methods, including KM, DBSCAN, Mean-Shift, Spectral Clustering, CC, BCC, RCC, TKM, ToMATo, and TPCC.

### Synthetic Manifolds

On highly complex, intertwined topological structures, TopoCon achieves perfect or near-perfect Adjusted Rand Index (ARI) scores:

* **Cylinder Torus:** ARI = 1.000

> ![Cylinder Torus Synthetic Results](assets/Images/panel_cylinder_torus.png)

* **Sphere Ring:** ARI = 0.914
  
> ![Sphere Ring Synthetic Results](assets/Images/panel_sphere_ring.png)

* **Two Moons:** ARI = 0.951

> ![Two Moons Synthetic Results](assets/Images/panel_two_moons.png)


### Real-World Datasets

TopoCon generalizes efficiently to high-dimensional real-world data across tabular, biological, and image domains. For instance, on the **Zoo dataset**, TopoCon successfully maps higher-dimensional features into coherent clusters ($\text{ARI} = 0.772$), demonstrating adaptability beyond controlled synthetic manifolds.

* **Zoo:** ARI = 0.772
* **Wisconsin Breast Cancer:** ARI = 0.821
* **ORHD:** ARI = 0.783
> ![Wisconsin B.C. Dataset t-SNE](assets/Images/real-tsne.png)

## 🔬 Ablation Studies & Robustness

Extensive ablation studies confirm the necessity of the core components and evaluate the framework's behavior under stress.

### 1. Homological Dimensions ($H_0$ vs $H_1$)

To quantify the impact of different topological signatures, we evaluated TopoCon using only connected components ($H_0$), only loops ($H_1$), and their combination. While $H_0$ carries the primary clustering signal for dense real-world data, complex intertwined synthetic manifolds require the synergistic combination of both $H_0$ and $H_1$ to achieve peak performance.

> ![Homology Ablation](assets/Images/homology-ablation.png)

### 2. Topology-Aware Similarity

Replacing the Gaussian kernel with a uniform weight ($w_{ij} = 1$) drastically reduces clustering quality, proving the necessity of topology-guided fusion paths.

> ![Hyperparameter Ablation](assets/Images/ablation-kernel.png)

### 3. Noise Robustness (Torus-Line-Sphere Extremes)

We tested TopoCon's resilience on the **Torus-Line-Sphere** dataset under varying levels of Gaussian noise ($\rho$). The performance curve demonstrates stable structural separation at low noise levels, peaking at moderate local neighborhood graph sizes ($k$). However, as the graph becomes over-smoothed at excessively high $k$ values, the performance collapses chaotically as the structural voids are bridged by noise.

> ![Noise Robustness Curve](assets/Images/noise_robustness_ablation.png)

To visually highlight this structural breakdown, the following panel compares the ground truth against TopoCon's predictions at two environmental extremes: the clean baseline ($\rho = 0.0, \text{ARI} = 0.942$) versus a highly noisy state ($\rho = 0.3, \text{ARI} = 0.386$) where spatial bleeding obscures the manifold boundaries.

> ![Torus Line Sphere Extremes](assets/Images/noise-ablation.png)

<!--## 📜 Citation

If you find this code useful in your research, please consider citing our paper:

```bibtex
@article{pratihar2026topocon,
  title={Topological Convex Clustering: Where Persistent Homology meets Convex Optimization},
  author={Pratihar, Arghya and Das, Swagato and Das, Swagatam},
  journal={Indian Statistical Institute, Kolkata},
  year={2026}
```
-->
