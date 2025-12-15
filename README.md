# Fraud Detection with Graph Neural Networks (Elliptic Bitcoin Dataset)

This project implements a fraud detection pipeline on a large-scale Bitcoin transaction graph using **Graph Neural Networks (GNNs)**.  
It combines **graph-based learning** with **unsupervised anomaly detection** to identify illicit transactions in highly imbalanced, partially labeled data.

The project is designed as an end-to-end, notebook-driven workflow suitable for data science and data engineering portfolios.

---

## Project Highlights
- Built a transaction graph with **200K+ nodes and 230K+ edges**
- Applied **Isolation Forest** to detect feature-level anomalies
- Trained a **Graph Convolutional Network (GCN)** using graph structure
- Used **class-weighted loss and early stopping** to address class imbalance
- Evaluated with **confusion matrices, F1-score, and t-SNE visualizations**
- Demonstrated stable generalization across validation and test sets

---

## Dataset
The project uses the **Elliptic Bitcoin Fraud Dataset**, an anonymized transaction graph commonly used for AML and fraud research.

**Key characteristics**
- Nodes represent Bitcoin transactions
- Edges represent transaction flows
- Labels: `Illicit`, `Licit`, and `Unknown`
- Highly imbalanced (fraud is a minority class)

> ⚠️ Due to licensing and size constraints, the dataset is **not included** in this repository.  
> Please download it from the official Elliptic dataset source and place the files under `data/raw/`.

---

## Project Structure

```
fraud-detection-gnn-elliptic/
├─ notebooks/          # End-to-end workflow notebooks
├─ assets/plots/       # Saved figures (EDA, confusion matrices, t-SNE)
├─ models/             # Trained model artifacts (local / optional)
├─ data/
│  ├─ raw/             # Dataset goes here (not committed)
│  └─ processed/       # Generated graph objects (not committed)
├─ requirements.txt
├─ .gitignore
└─ README.md
```

---

## Environment Setup

Install the required dependencies:

```bash
pip install -r requirements.txt
```

> ⚠️ **Note on PyTorch Geometric**  
> PyTorch Geometric requires platform-specific wheels depending on your operating system, PyTorch version, and CUDA configuration.  
> If installation fails, please follow the official installation guide:  
> https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html

---

## Notebook Workflow
Run the notebooks **in order**:

1. **1_data_loading_elliptic.ipynb**  
   Load raw CSVs, validate schema, inspect label distribution

2. **2_graph_construction.ipynb**  
   Construct transaction graph using PyTorch Geometric

3. **3_gnn_training_elliptic.ipynb**  
   Baseline GNN training (e.g. GraphSAGE / GCN)

4. **4_gcn_training_hybrid.ipynb**  
   Hybrid approach: Isolation Forest + GCN with early stopping

5. **5_gradio_frontend.ipynb** *(optional)*  
   Simple interactive demo for model inference

---

## Model Approach (Hybrid Design)

### 1. Feature-Level Anomaly Detection
- Applied **Isolation Forest** on node features
- Flagged top 5% most anomalous transactions
- Used anomaly signals to enrich training labels

### 2. Graph-Based Learning
- Trained a **3-layer Graph Convolutional Network**
- Aggregates neighborhood information to capture transaction flow patterns
- Uses class-weighted loss to address label imbalance

### 3. Training Strategy
- Train / validation / test split (70 / 15 / 15)
- Early stopping based on validation accuracy
- Best model checkpoint saved automatically

---

## Results Summary
- **~90% validation and test accuracy**
- **Fraud recall ~82–83%**, capturing most illicit activity
- Stable precision/recall balance across validation and test sets
- t-SNE visualization shows meaningful separation between illicit and legitimate nodes

---

## Reproducibility Notes
- Random seeds fixed where applicable
- Model checkpoints are saved locally
- All results can be reproduced by running notebooks in order

---

## Future Improvements
- Threshold tuning to control false-positive rate
- Temporal graph modeling
- Inductive inference on unseen nodes
- Model deployment as a lightweight API

---

## References
- Weber et al., *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks*, KDD Workshop
- Elliptic Bitcoin Dataset
