# Iml_miniproject_movie_recommendation_system
# IMDb Film & Series Analysis: Search, Multi-Label ML, Neural Networks & Reinforcement Learning

An end-to-end AI and Machine Learning mini-project built on the **IMDb Most Popular Films and Series** dataset (6,178 titles spanning 1922–2023). The project demonstrates four core pillars of AI/ML—**Graph Search**, **Classical Machine Learning**, **Deep Learning (MLP)**, and **Reinforcement Learning (Q-Learning)**—within a single unified pipeline.

---

## 📊 Dataset Overview
* **Source:** IMDb Most Popular Films and Series (`imdb.csv`)
* **Total Records:** 6,178 titles (`4,446` Films, `1,732` Series)
* **Year Span:** 1922 – 2023
* **Features Used (11):** `Date`, `Duration`, `is_series`, `Certificate`, `Rate`, `Episodes`, `Nudity`, `Violence`, `Profanity`, `Alcohol`, `Frightening`
* **Target Labels (Top 10 Genres):** `Drama`, `Comedy`, `Action`, `Adventure`, `Crime`, `Thriller`, `Horror`, `Mystery`, `Romance`, `Fantasy`

---

## 🧩 Project Modules & Algorithms

### Module 0: Data Loading & Preprocessing
* Parses comma-separated genre strings into lists and drops entries with missing genres.
* Cleans numeric fields (`Rate`, `Votes`, `Episodes`) and imputes missing `Duration` values using the median.
* Applies ordinal encoding to content ratings (`No Rate` → 0 to `Severe` → 3) and age certificates (`G` → 0 to `NC-17` → 4).

### Module 1: Exploratory Data Analysis (EDA)
* Visualizes title counts per decade, top 15 genres, IMDb rating distribution, Film vs. Series split, certificate breakdown, and average content severity by genre.
* Computes a 12×12 **Genre Co-occurrence Matrix** to analyze how frequently genres overlap.

### Module 2: Graph Search Algorithms
* Constructs an undirected weighted **Genre Co-occurrence Graph** (`27` nodes, `189` edges) using `NetworkX`, where edge weight equals the number of titles sharing both genres.
* Compares three pathfinding algorithms between genre pairs:
  * **Breadth-First Search (BFS):** Guarantees the shortest path in hops.
  * **Depth-First Search (DFS):** Explores deep branches before backtracking.
  * **Greedy Best-First Search:** Uses co-occurrence weight as a heuristic to prioritize strongly related genres.

### Module 3: Classical Machine Learning (Multi-Label Classification)
* Formulates genre prediction as a **Multi-Label Classification** problem using `MultiLabelBinarizer` and `OneVsRestClassifier` (75% train / 25% test split).
* Evaluates **Bernoulli Naive Bayes**, **Logistic Regression**, and **Random Forest** using Hamming Loss, Micro-F1, and Macro-F1.

### Module 4: Neural Networks (MLP Classifier)
* Trains and compares three **Multi-Layer Perceptron (MLP)** architectures with ReLU activation inside a `OneVsRestClassifier`:
  * `MLP-Small`: `(64,)`
  * `MLP-Medium`: `(128, 64)`
  * `MLP-Large`: `(256, 128, 64)` with early stopping.

### Module 5: Reinforcement Learning (Q-Learning Recommendation Agent)
* Builds a custom environment (`GenreNavEnv`) on the Top-10 genre subgraph where an agent navigates from a random starting genre to a target genre (`Thriller`).
* **Rewards:** `+10` (reach goal), `-1` (per step), `-5` (revisit a genre).
* Trains a **Q-Learning** agent ($\alpha = 0.1$, $\gamma = 0.9$, $\epsilon$-greedy decaying from $1.0 \to 0.05$) over 4,000 episodes.

---

## 📈 Key Results

| Module | Model / Algorithm | Hamming Loss (↓) | Micro-F1 (↑) | Macro-F1 (↑) |
| :--- | :--- | :---: | :---: | :---: |
| **Classical ML** | Bernoulli Naive Bayes | 0.2069 | 0.3442 | 0.1554 |
| **Classical ML** | Logistic Regression | 0.1779 | 0.4619 | 0.2825 |
| **Classical ML** | **Random Forest (Best)** | **0.1165** | **0.6899** | **0.6146** |
| **Neural Network** | **MLP-Small (64)** | **0.1836** | **0.3811** | **0.2244** |
| **Neural Network** | MLP-Medium (128, 64) | 0.2740 | 0.3791 | 0.1484 |
| **Neural Network** | MLP-Large (256, 128, 64) | 0.1909 | 0.3073 | 0.0890 |

* **Reinforcement Learning (Q-Learning):** Achieved a **100.0% win rate** over the last 500 episodes, with an average reward of **8.78** and **1.22 steps** per episode.

---

## 🖼️ Generated Visual Outputs
* `01_eda.png` — 6-panel EDA dashboard
* `02_genre_cooccurrence.png` — Top-12 genre co-occurrence heatmap
* `03_search_comparison.png` — BFS vs. DFS vs. Best-First nodes expanded & path length
* `04_genre_graph.png` — Top-20 genre co-occurrence network graph
* `05_ml_results.png` — Classical ML metrics & Random Forest feature importance
* `06_nn_comparison.png` — Classical ML vs. Neural Network performance
* `07_rl_training.png` — Q-Learning reward, steps, and win-rate curves
* `08_q_table.png` — Learned Q-table heatmap

---

## ⚙️ Tech Stack & Setup
* **Language:** Python 3.12
* **Libraries:** `pandas`, `numpy`, `scikit-learn`, `networkx`, `matplotlib`, `seaborn`

### How to Run
1. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn networkx matplotlib seaborn
