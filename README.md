<div align="center">

# 📍 DCAG-L
### Dual-View Contextual Alignment Graph Learning with Local Reasoning

**A Graph-Enhanced Framework for Next Point-of-Interest Recommendation**

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Domain-Next%20POI%20Recommendation-2ea44f" alt="Next POI Recommendation"/>
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="MIT License"/>
</p>

</div>

---

## 🌟 Overview

**DCAG-L** is a graph-enhanced sequential recommendation framework for next point-of-interest (POI) recommendation. It combines users' sequential mobility patterns with candidate-aware local graph reasoning and transition-aware scoring to identify promising future destinations.

The framework integrates sequential, structural, and transition-based information through an adaptive multi-expert architecture. It also employs a three-view contrastive learning strategy to improve the alignment of complementary representations during training.

## 🏗️ Model Architecture

<div align="center">

<div align="center">

</div><img width="5600" height="3821" alt="architecture" src="https://github.com/user-attachments/assets/d0aa0c46-6e50-4aac-9353-eeb4e0f37059" />

<sub>Overall architecture of the proposed DCAG-L framework.</sub>

</div>

## ✨ Key Features

- **Sequential Preference Modelling:** Captures users' historical mobility patterns using a GRU-based encoder.
- **Directed Transition Graph:** Constructs a POI transition graph exclusively from training trajectories.
- **Candidate-Aware Local Reasoning:** Explores destination-specific neighbourhood information conditioned on the user's trajectory.
- **Edge-Aware Attention:** Incorporates six-dimensional edge features into local graph attention.
- **Adaptive Multi-Expert Architecture:** Integrates sequential, graph, and dynamic-transition experts through an adaptive gating mechanism.
- **Explicit Transition Modelling:** Incorporates first- and second-order transition signals into candidate scoring.
- **Contrastive Representation Learning:** Aligns sequential, graph, and future-target representations through a three-view learning strategy.
- **False-Negative Masking:** Prevents samples sharing the same target POI from being incorrectly treated as negatives.
- **Full-Catalog Evaluation:** Evaluates recommendation quality by ranking candidates across the complete POI catalog.

## 🔍 Methodology

### 1. Sequential Preference Modelling
A GRU-based encoder captures users' sequential preferences from their historical POI interactions.

### 2. Candidate-Aware Graph Reasoning
A directed POI transition graph is constructed using training trajectories. For each source POI, up to 128 outgoing neighbours are retained. The model uses trajectory-conditioned local attention and candidate-specific graph scoring to evaluate potential destinations.

### 3. Adaptive Multi-Expert Recommendation
Three complementary experts model sequential preferences, graph-based evidence, and dynamic transitions. An adaptive gating mechanism combines their outputs to generate candidate recommendation scores.

### 4. Three-View Contrastive Learning
The contrastive learning component aligns three complementary views:

- Masked sequential representations
- Augmented graph representations
- Future-target representations

A false-negative masking strategy improves contrastive supervision. Future-target information is used only during training and is not required during inference.

## 📊 Experimental Evaluation

DCAG-L is evaluated on three real-world datasets:

<div align="center">

| Dataset | Geographic Coverage |
|:---:|:---:|
| Foursquare-NYC | New York City |
| Foursquare-WA-BA | Washington–Baltimore |
| Gowalla-LA-SF | Los Angeles–San Francisco |

</div>

The proposed model is compared against **16 baseline methods** using full-catalog ranking evaluation.

### Evaluation Metrics

| Metric | Description |
|:---|:---|
| HR@1, HR@5, HR@10 | Hit Rate |
| NDCG@5, NDCG@10 | Normalized Discounted Cumulative Gain |
| MRR | Mean Reciprocal Rank |

## 🏆 Results

DCAG-L achieves the following relative improvements in NDCG@5 over the strongest baseline:

<div align="center">

| Dataset | Improvement |
|:---|---:|
| Foursquare-NYC | **4.2%** |
| Foursquare-WA-BA | **2.6%** |
| Gowalla-LA-SF | **7.1%** |

</div>

## 🛠️ Requirements

The implementation uses the following main technologies:

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn

For the complete list of dependencies, refer to `requirements.txt`.

## 📜 License

This project is released under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---
