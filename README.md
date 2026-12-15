# Dimensionality Reduction Assignment

## Overview
Dimensionality reduction transforms a dataset with many features into one with fewer features while retaining useful information. It can make data easier to visualize, reduce computation, remove noise or redundancy, and sometimes improve model performance.

This repository follows the assignment questions:

1. `Q1_Definition/` — meaning, purpose, and key terms.
2. `Q2_How_It_Works/` — the general workflow and a simple example.
3. `Q3_Feature_Selection/` — feature-selection methods and a runnable Python demonstration.
4. `Q4_Feature_Extraction/` — six feature-extraction algorithms, each with an explanation and Python demonstration.

## Folder structure

```text
Dimensionality_Reduction/
├── README.md
├── requirements.txt
├── Q1_Definition/
│   └── Definition_of_Dimensionality_Reduction.md
├── Q2_How_It_Works/
│   └── How_Dimensionality_Reduction_Works.md
├── Q3_Feature_Selection/
│   ├── Feature_Selection.md
│   └── feature_selection_demo.py
└── Q4_Feature_Extraction/
    ├── A_PCA/
    │   ├── PCA.md
    │   └── pca.py
    ├── B_LDA/
    │   ├── LDA.md
    │   └── lda.py
    ├── C_tSNE/
    │   ├── tSNE.md
    │   └── tsne.py
    ├── D_UMAP/
    │   ├── UMAP.md
    │   └── umap.py
    ├── E_Autoencoder/
    │   ├── Autoencoder.md
    │   └── autoencoder.py
    └── F_ICA/
        ├── ICA.md
        └── ica.py
```

## Installation

Use Python 3.10 or newer. From the project root, create and activate a virtual environment if desired, then install:

```bash
python -m venv .venv
# Windows Git Bash:
source .venv/Scripts/activate
# Windows Command Prompt:
# .venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the demonstrations

Run commands from the project root:

```bash
python Q3_Feature_Selection/feature_selection_demo.py
python Q4_Feature_Extraction/A_PCA/pca.py
python Q4_Feature_Extraction/B_LDA/lda.py
python Q4_Feature_Extraction/C_tSNE/tsne.py
python Q4_Feature_Extraction/D_UMAP/umap.py
python Q4_Feature_Extraction/E_Autoencoder/autoencoder.py
python Q4_Feature_Extraction/F_ICA/ica.py
```

Each script uses a public dataset bundled with scikit-learn (no manual dataset download is required) and prints useful results. Plotting scripts display a visualization.

## Important distinction

- **Feature selection** keeps a subset of the original columns. The selected features retain their original meaning.
- **Feature extraction** creates new features by transforming or combining the original columns. The new features may be harder to interpret.

## Conclusion

There is no single best dimensionality-reduction method for every dataset. The choice depends on whether labels are available, whether interpretability is important, the size and structure of the data, and whether the goal is model preparation or visualization. Use training data only when fitting transformations in a predictive machine-learning workflow, and apply the fitted transformation to validation/test data to avoid data leakage.
