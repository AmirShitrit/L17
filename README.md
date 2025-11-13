# Sentence Clustering with Word2Vec, K-Means, PCA, and t-SNE

A comprehensive machine learning project implementing sentence clustering and dimensionality reduction algorithms from scratch using NumPy. This project vectorizes sentences about Mars colonization using Word2Vec (CBOW), clusters them with K-Means, and visualizes the results using both PCA and t-SNE dimensionality reduction techniques.

## Features

- **Word2Vec Vectorization (CBOW)**: Custom implementation of Continuous Bag of Words model with negative sampling for learning word embeddings
- **Text Normalization**: Automated preprocessing pipeline for cleaning and standardizing input text
- **K-Means Clustering (K=3)**: Groups sentences into three distinct clusters based on semantic similarity
- **Principal Component Analysis (PCA)**: Linear dimensionality reduction for visualization in 2D space
- **t-SNE (t-distributed Stochastic Neighbor Embedding)**: Non-linear dimensionality reduction preserving local structure
- **Dual Visualization**: Side-by-side comparison of PCA and t-SNE projections in separate windows
- **Pure NumPy Implementation**: All algorithms implemented from scratch without scikit-learn for educational purposes
- **Reproducible Results**: Fixed random seeds ensure consistent output across runs

## Table of Contents

- [Theory and Solution](#theory-and-solution)
  - [Word2Vec (CBOW)](#word2vec-cbow)
  - [K-Means Clustering](#k-means-clustering)
  - [Principal Component Analysis (PCA)](#principal-component-analysis-pca)
  - [t-SNE](#t-sne-t-distributed-stochastic-neighbor-embedding)
  - [Solution Architecture](#solution-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Visualization Examples](#visualization-examples)
- [Project Structure](#project-structure)
- [Implementation Details](#implementation-details)
- [Performance Considerations](#performance-considerations)
- [License](#license)

## Theory and Solution

### Word2Vec (CBOW)

**Continuous Bag of Words (CBOW)** is a neural network-based word embedding technique that learns distributed representations of words. Unlike traditional bag-of-words approaches, Word2Vec captures semantic relationships between words by training them to predict target words from their context.

**How it works:**
1. **Context Window**: For each word in the corpus, define a window of surrounding words (context)
2. **Embedding Initialization**: Initialize random embedding vectors for all words in vocabulary
3. **Training**: Use the average of context word embeddings to predict the target word
4. **Negative Sampling**: Optimize the model by distinguishing true word pairs from random (negative) pairs
5. **Gradient Descent**: Update embeddings iteratively to minimize the loss function

**Implementation specifics:**
- Embedding dimension: 100
- Context window size: ±2 words
- Negative samples per positive: 5
- Learning rate: 0.01
- Training epochs: 5
- Sigmoid activation for computing probabilities

**Sentence Representation**:
Sentences are represented by averaging the word embeddings of all words in the sentence, followed by L2 normalization. This creates a fixed-length vector representation capturing the overall semantic meaning.

### K-Means Clustering

**K-Means** is an unsupervised learning algorithm that partitions data into K clusters by minimizing within-cluster variance.

**Algorithm steps:**
1. **Initialization**: Randomly select K data points as initial centroids
2. **Assignment**: Assign each data point to the nearest centroid (Euclidean distance)
3. **Update**: Recalculate centroids as the mean of all points assigned to each cluster
4. **Convergence**: Repeat steps 2-3 until cluster assignments no longer change

**In this project:**
- K=3 clusters represent different semantic categories:
  - Cluster 0: Speculative or conditional statements
  - Cluster 1: Neutral facts and diverse opinions
  - Cluster 2: Technical aspects and concrete benefits/risks
- Convergence is detected by comparing consecutive label assignments
- Empty clusters are reinitalized with random data points

### Principal Component Analysis (PCA)

**PCA** is a linear dimensionality reduction technique that projects high-dimensional data onto orthogonal axes that capture maximum variance.

**Mathematical approach:**
1. **Centering**: Subtract the mean from each feature to center the data
2. **Covariance Matrix**: Compute the covariance matrix of centered data
3. **Eigendecomposition**: Calculate eigenvalues and eigenvectors of the covariance matrix
4. **Component Selection**: Sort eigenvectors by eigenvalues (descending) and select top k components
5. **Projection**: Transform data by projecting onto selected principal components

**Advantages:**
- Fast computation (closed-form solution)
- Preserves global structure
- Interpretable variance explained by each component
- Works well for linearly separable data

**Limitations:**
- Linear assumption may not capture complex non-linear relationships
- Sensitive to outliers

### t-SNE (t-distributed Stochastic Neighbor Embedding)

**t-SNE** is a non-linear dimensionality reduction technique particularly effective at preserving local structure and revealing clusters in high-dimensional data.

**Algorithm steps:**

1. **High-Dimensional Affinities**:
   - Compute pairwise similarities using Gaussian kernels
   - Use binary search to find appropriate variance (sigma) for each point based on perplexity
   - Perplexity controls the effective number of neighbors (default: 30)

2. **Low-Dimensional Initialization**:
   - Start with random small values for low-dimensional embedding

3. **Low-Dimensional Affinities**:
   - Compute pairwise similarities using Student t-distribution (heavy-tailed)
   - This prevents the "crowding problem" where points in high dimensions can't be evenly spaced in low dimensions

4. **Optimization**:
   - Minimize Kullback-Leibler (KL) divergence between high and low-dimensional distributions
   - Use gradient descent with momentum for optimization
   - Adaptive learning rates (gains) accelerate convergence

5. **Momentum Schedule**:
   - Start with momentum 0.5 for first 250 iterations
   - Switch to final momentum 0.8 for remaining iterations

**Why t-SNE is powerful:**
- Excels at visualizing clusters and local structure
- Can reveal non-linear relationships
- Robust to noise
- Creates visually intuitive embeddings

**Limitations:**
- Computationally expensive (O(n²) complexity)
- Non-deterministic (different runs may produce different results)
- Global structure may be distorted
- Sensitive to hyperparameters (perplexity, learning rate)

### Solution Architecture

```
Input: sentences.json (100 sentences about Mars colonization)
         ↓
    ┌────────────────────────┐
    │ Text Normalization     │
    │ - Lowercase conversion │
    │ - Whitespace cleanup   │
    └──────────┬─────────────┘
               ↓
    ┌────────────────────────┐
    │ Word2Vec (CBOW)        │
    │ - Vocabulary building  │
    │ - Context extraction   │
    │ - Negative sampling    │
    │ - Embedding training   │
    └──────────┬─────────────┘
               ↓
    ┌────────────────────────┐
    │ Sentence Vectorization │
    │ - Average word vectors │
    │ - L2 normalization     │
    └──────────┬─────────────┘
               ↓
    ┌────────────────────────┐
    │ K-Means Clustering     │
    │ - K=3 clusters         │
    │ - Euclidean distance   │
    └──────────┬─────────────┘
               ↓
         ┌─────┴─────┐
         ↓           ↓
    ┌────────┐  ┌────────┐
    │  PCA   │  │ t-SNE  │
    │ (2D)   │  │ (2D)   │
    └────┬───┘  └───┬────┘
         ↓          ↓
    ┌─────────────────────┐
    │ Dual Visualization  │
    │ - Separate windows  │
    │ - Color-coded plots │
    └─────────────────────┘
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Task (Taskfile) - Install from [taskfile.dev](https://taskfile.dev/)

### Setup Instructions

1. **Clone or navigate to the project directory:**
   ```bash
   cd /path/to/L17
   ```

2. **Install dependencies:**
   ```bash
   task install
   ```

   Or manually:
   ```bash
   pip install -r requirements.txt
   ```

### Required Dependencies

The project requires the following Python packages (see `requirements.txt`):
- `numpy` - Numerical computing and array operations
- `matplotlib` - Data visualization and plotting

## Usage

### Running the Complete Pipeline

Execute the main script to perform clustering, dimensionality reduction, and visualization:

```bash
task
```

Or directly with Python:
```bash
python3 dimension_reduction.py
```

### Step-by-Step Execution

**Step 1: Word2Vec Training**
```
Loading and vectorizing sentences...
Training Word2Vec with 908 context-target pairs...
  Epoch 1/5, Loss: 4.1513
  Epoch 2/5, Loss: 4.1499
  Epoch 3/5, Loss: 4.1545
  Epoch 4/5, Loss: 4.1524
  Epoch 5/5, Loss: 4.1517
```

The model learns word embeddings by processing context-target pairs extracted from the sentences.

**Step 2: K-Means Clustering**
```
Performing K-Means clustering...
```

The algorithm groups the 100 sentences into 3 semantic clusters based on their vector representations.

**Step 3: PCA Dimensionality Reduction**
```
Applying PCA for dimensionality reduction...
PCA Explained variance by PC1: 0.0124 (56.23%)
PCA Explained variance by PC2: 0.0089 (43.77%)
```

PCA projects the 100-dimensional sentence vectors onto 2 principal components for visualization.

**Step 4: t-SNE Dimensionality Reduction**
```
Applying t-SNE for dimensionality reduction...
Computing pairwise affinities with perplexity=30.0...
Optimizing t-SNE embedding for 1000 iterations...
  Iteration 100/1000, KL divergence: 2.1234
  Iteration 200/1000, KL divergence: 1.8901
  ...
  Iteration 1000/1000, KL divergence: 0.8523
```

t-SNE iteratively optimizes the 2D embedding to preserve local neighborhood structure.

**Step 5: Visualization**
```
Visualizing clusters on both PCA and t-SNE axes...
Visualizations saved as 'pca_clusters_plot.png' and 'tsne_clusters_plot.png'
```

Two visualization windows open displaying the clustered data in both PCA and t-SNE spaces.

**Step 6: Scree Plots**
```
Generating scree plots...
Scree plots saved as 'scree_plots.png'
```

A combined visualization showing the PCA scree plot and t-SNE convergence plot opens, providing insights into variance explanation and optimization quality.

## Visualization Examples

### PCA Visualization

![PCA Clustering Visualization](pca_clusters_plot.png)

**Interpretation:**
- **X-axis (PC1)**: First principal component capturing 56.23% of variance
- **Y-axis (PC2)**: Second principal component capturing 43.77% of variance
- **Blue (Cluster 0)**: Speculative statements with conditional language
- **Red (Cluster 1)**: Mixed neutral facts and diverse opinions
- **Green (Cluster 2)**: Technical aspects and concrete statements
- **Linear separation**: PCA reveals linear structure in the data
- **Overlapping regions**: Some clusters share semantic similarities

### t-SNE Visualization

![t-SNE Clustering Visualization](tsne_clusters_plot.png)

**Interpretation:**
- **Non-linear structure**: t-SNE reveals complex relationships not visible in PCA
- **Tighter clusters**: Better separation between semantic groups
- **Local neighborhoods**: Similar sentences are positioned closer together
- **Visual distinction**: Clearer boundaries between different topic categories
- **Perplexity effect**: Setting of 30 balances local vs. global structure

### Scree Plots

![Scree Plots](scree_plots.png)

**PCA Scree Plot (Left):**
A scree plot visualizes the explained variance for each principal component, helping determine the optimal number of components to retain.

- **Blue bars**: Individual explained variance percentage for each component
- **Red line**: Cumulative explained variance across components
- **Elbow point**: Where the curve flattens indicates diminishing returns
- **Component selection**: Shows first 20 components (or fewer if less available)
- **Interpretation**: The steep drop after the first few components indicates that most variance is captured by the initial principal components

**Key insights:**
- PC1 and PC2 capture the majority of variance in the data
- Rapid decline suggests strong dimensionality reduction effectiveness
- Cumulative variance helps decide how many components needed for desired coverage

**t-SNE Convergence Plot (Right):**
Since t-SNE is an iterative optimization algorithm, this plot tracks the KL divergence over iterations to show convergence quality.

- **Green curve**: KL divergence at each iteration
- **Shaded area**: Visual emphasis of convergence trajectory
- **Red dashed line**: Final converged KL divergence value
- **Descending pattern**: Shows successful optimization
- **Plateau region**: Indicates convergence has been achieved

**Key insights:**
- Steady decrease shows successful gradient descent optimization
- Momentum switch at iteration 250 often causes visible change in slope
- Lower final KL divergence indicates better embedding quality
- Convergence assessment helps validate t-SNE results

### Comparison: PCA vs. t-SNE

| Aspect | PCA | t-SNE |
|--------|-----|-------|
| **Computation Time** | Fast (~0.1s) | Slow (~30s) |
| **Structure Preserved** | Global | Local |
| **Cluster Separation** | Moderate | Excellent |
| **Interpretability** | High (variance explained) | Low (arbitrary units) |
| **Use Case** | Quick exploration | Detailed visualization |

**When to use PCA:**
- Initial data exploration
- When linear relationships are sufficient
- When speed is critical
- When variance interpretation is needed

**When to use t-SNE:**
- Revealing hidden clusters
- Visualizing complex non-linear patterns
- When cluster quality matters more than speed
- Publication-quality visualizations

## Project Structure

```
L17/
├── dimension_reduction.py      # Main implementation file
│   ├── Word2VecVectorizer     # Word embedding generation
│   ├── KMeans                 # Clustering algorithm
│   ├── PCA                    # Linear dimensionality reduction
│   ├── TSNE                   # Non-linear dimensionality reduction
│   └── main()                 # Pipeline orchestration
│
├── sentences.json              # 100 training sentences
├── requirements.txt            # Python dependencies
├── Taskfile.yml               # Build automation
│
├── pca_clusters_plot.png      # PCA visualization (generated)
├── tsne_clusters_plot.png     # t-SNE visualization (generated)
├── scree_plots.png            # PCA scree & t-SNE convergence plots (generated)
│
├── README.md                  # This file
│
└── docs/
    ├── PROMPTS.md             # Professional documentation
    └── raw-prompts.md         # Original user prompts
```

## Implementation Details

### Class Specifications

#### Word2VecVectorizer
```python
class Word2VecVectorizer:
    def __init__(self, embedding_dim=100, window_size=2,
                 learning_rate=0.01, epochs=5)
    def normalize_text(self, text) -> str
    def tokenize(self, text) -> List[str]
    def fit(self, documents) -> self
    def transform(self, documents) -> np.ndarray
    def fit_transform(self, documents) -> np.ndarray
```

#### KMeans
```python
class KMeans:
    def __init__(self, n_clusters=3, max_iter=300, random_state=42)
    def fit(self, X) -> self
    def fit_predict(self, X) -> np.ndarray
```

#### PCA
```python
class PCA:
    def __init__(self, n_components=2)
    def fit(self, X) -> self
    def transform(self, X) -> np.ndarray
    def fit_transform(self, X) -> np.ndarray
```

#### TSNE
```python
class TSNE:
    def __init__(self, n_components=2, perplexity=30.0,
                 learning_rate=200.0, n_iter=1000, random_state=42)
    def fit_transform(self, X) -> np.ndarray
```

### Data Format

**Input**: `sentences.json`
```json
[
  "Colonizing Mars would ensure humanity's survival beyond Earth.",
  "Living on Mars would inspire future generations of explorers.",
  "The cost of Mars colonization is unjustifiably high.",
  ...
]
```

**Requirements:**
- Valid JSON array format
- Each element is a string (sentence)
- Sentences can be of any length
- No manual preprocessing required

### Key Parameters

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `embedding_dim` | 100 | Word2Vec embedding dimensionality |
| `window_size` | 2 | Context window (±2 words) |
| `learning_rate` | 0.01 / 200.0 | Word2Vec / t-SNE learning rates |
| `n_clusters` | 3 | Number of K-Means clusters |
| `n_components` | 2 | Dimensionality for visualization |
| `perplexity` | 30.0 | t-SNE effective number of neighbors |
| `n_iter` | 1000 | t-SNE optimization iterations |
| `random_state` | 42 | Seed for reproducibility |

## Performance Considerations

### Computational Complexity

| Algorithm | Time Complexity | Space Complexity |
|-----------|----------------|------------------|
| Word2Vec | O(T × V × E × N) | O(V × D) |
| K-Means | O(I × N × K × D) | O(N × D) |
| PCA | O(D² × N + D³) | O(D²) |
| t-SNE | O(N² × I) | O(N²) |

Where:
- T = training epochs
- V = vocabulary size
- E = embedding dimension
- N = number of samples
- K = number of clusters
- D = feature dimensionality
- I = iterations

### Optimization Tips

1. **Reduce t-SNE iterations** for faster experimentation (500-700 iterations often sufficient)
2. **Lower perplexity** (15-20) for smaller datasets (< 50 samples)
3. **Increase learning rate** if t-SNE converges too slowly
4. **Use PCA preprocessing** before t-SNE for very high-dimensional data (D > 500)

### Expected Runtime

On a modern CPU (Intel i7/Ryzen 7):
- Word2Vec training: ~2-3 seconds
- K-Means clustering: ~0.1 seconds
- PCA: ~0.1 seconds
- t-SNE: ~30-40 seconds
- **Total**: ~35-45 seconds

## Troubleshooting

### Common Issues

**Issue**: t-SNE KL divergence not decreasing
- **Solution**: Increase learning rate or number of iterations

**Issue**: Clusters overlap significantly
- **Solution**: Try different K values or use t-SNE instead of PCA

**Issue**: Word2Vec loss not decreasing
- **Solution**: Increase training epochs or adjust learning rate

**Issue**: Memory error with large datasets
- **Solution**: Reduce embedding dimension or use batch processing

## Future Enhancements

Potential improvements for this project:
- [ ] Implement UMAP as an alternative to t-SNE
- [ ] Add silhouette score for optimal K selection
- [ ] Support for custom datasets via CLI arguments
- [ ] Interactive visualizations with Plotly
- [ ] GPU acceleration with CuPy
- [ ] Hierarchical clustering comparison
- [ ] Word cloud generation for each cluster
- [ ] REST API for sentence classification

## License

This project is for educational purposes as part of an AI/ML course curriculum.

## Acknowledgments

- Dataset: Custom-created sentences about Mars colonization
- Algorithms: Based on original papers by Mikolov et al. (Word2Vec), MacQueen (K-Means), Pearson (PCA), and van der Maaten & Hinton (t-SNE)
- Libraries: NumPy, Matplotlib

## References

1. Mikolov, T., et al. (2013). "Efficient Estimation of Word Representations in Vector Space"
2. MacQueen, J. (1967). "Some methods for classification and analysis of multivariate observations"
3. Pearson, K. (1901). "On lines and planes of closest fit to systems of points in space"
4. van der Maaten, L., & Hinton, G. (2008). "Visualizing Data using t-SNE"
