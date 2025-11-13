# Project Development Prompts

This document outlines the development requirements and implementation steps for the L17 machine learning project, which focuses on sentence clustering using Word2Vec embeddings and dimensionality reduction techniques.

## Project Overview

The project implements a complete machine learning pipeline for clustering sentences about Mars colonization, using custom implementations of Word2Vec, K-Means clustering, PCA, and t-SNE algorithms built from scratch with NumPy.

## Development Requirements

### 1. Core Implementation

**Objective**: Replicate the L16 exercise functionality using pure NumPy implementations without scikit-learn.

**Requirements**:
- Implement all machine learning algorithms from scratch using NumPy
- Exclude visualization components initially
- Base implementation on the existing L16 exercise structure

### 2. Vectorization Strategy

**Objective**: Implement Word2Vec algorithm for sentence vectorization with text normalization.

**Requirements**:
- Replace TF-IDF with Word2Vec (CBOW approach)
- Implement text normalization (lowercase conversion, whitespace cleanup)
- Generate sentence embeddings by averaging word vectors
- Apply L2 normalization to all vectors

### 3. Dataset Management

**Objective**: Streamline the dataset to focus on clustering analysis.

**Requirements**:
- Remove the new_sentences.json file from the project
- Focus exclusively on clustering the original sentence dataset

### 4. Documentation

**Objective**: Maintain comprehensive documentation of all development prompts.

**Requirements**:
- Create a prompts documentation file at docs/PROMPTS.md
- Append each user instruction to this file for reference
- Maintain a complete development history

### 5. Build System Configuration

**Objective**: Establish a standardized build and execution system using Taskfile.

**Requirements**:
- Create Taskfile.yml with two primary tasks:
  - `install`: Dependency installation task
  - `default`: Program execution task
- Ensure cross-platform compatibility

### 6. Principal Component Analysis (PCA)

**Objective**: Implement PCA for dimensionality reduction and visualization.

**Requirements**:
- Create a dedicated Python file for PCA implementation
- Implement PCA from scratch using NumPy (eigenvalue decomposition)
- Visualize clustered data on the principal component axes
- Display explained variance for the principal components
- Display a Scree plot for the selected principal components.

### 7. t-SNE Implementation

**Objective**: Implement t-distributed Stochastic Neighbor Embedding for non-linear dimensionality reduction.

**Requirements**:
- Create a separate Python file for t-SNE implementation
- Implement t-SNE from scratch using NumPy
- Use perplexity-based affinity computation with binary search
- Optimize embedding using gradient descent with momentum
- Display both PCA and t-SNE visualizations in separate windows

### 8. Code Consolidation

**Objective**: Merge all implementations into a unified codebase.

**Requirements**:
- Consolidate all three Python files (K-Means, PCA, t-SNE) into dimension_reduction.py
- Maintain separate visualization windows for PCA and t-SNE results
- Ensure all functionality remains intact after merging
- Update Taskfile.yml to reference the new consolidated script

### 9. Documentation Refinement

**Objective**: Enhance project documentation with professional formatting and structure.

**Requirements**:
- Preserve original prompts in raw-prompts.md
- Create a professionally formatted PROMPTS.md document
- Organize requirements by category and objective
- Include clear, actionable specifications for each requirement

## Implementation Details

### Algorithms Implemented

1. **Word2Vec (CBOW)**: Continuous Bag of Words approach with negative sampling
2. **K-Means Clustering**: Iterative centroid-based clustering with convergence detection
3. **PCA**: Eigenvalue decomposition-based linear dimensionality reduction
4. **t-SNE**: Non-linear dimensionality reduction using Student t-distribution
5. **KNN Classifier**: K-Nearest Neighbors for classification (auxiliary implementation)

### Technical Stack

- **Language**: Python 3.8+
- **Core Library**: NumPy
- **Visualization**: Matplotlib
- **Build Tool**: Task (Taskfile)

## File Structure

```
L17/
├── dimension_reduction.py    # Main implementation file
├── sentences.json             # Training dataset
├── requirements.txt           # Python dependencies
├── Taskfile.yml              # Build and execution tasks
└── docs/
    ├── PROMPTS.md            # Professional documentation (this file)
    └── raw-prompts.md        # Original user prompts
```

## Usage Instructions

### Installation

```bash
task install
```

### Execution

```bash
task
```

This will execute the complete pipeline:
1. Load and preprocess sentences
2. Train Word2Vec embeddings
3. Perform K-Means clustering
4. Apply PCA and t-SNE dimensionality reduction
5. Display visualizations in separate windows

## Notes

- All algorithms are implemented from scratch using NumPy for educational purposes
- Visualizations are saved as PNG files (pca_clusters_plot.png, tsne_clusters_plot.png)
- The t-SNE algorithm may take several minutes to converge depending on dataset size
- Random seeds are fixed for reproducibility (random_state=42)
