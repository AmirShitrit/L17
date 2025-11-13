import json
import numpy as np
from collections import defaultdict
import re
import matplotlib.pyplot as plt


def load_sentences(filepath):
    """Load sentences from a JSON file."""
    with open(filepath, 'r') as file:
        return json.load(file)


class Word2VecVectorizer:
    """Word2Vec vectorizer implemented from scratch using numpy with CBOW approach."""

    def __init__(self, embedding_dim=100, window_size=2, learning_rate=0.01, epochs=5):
        self.embedding_dim = embedding_dim
        self.window_size = window_size
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.vocabulary = {}
        self.word_embeddings = None

    def normalize_text(self, text):
        """Normalize text: lowercase, remove extra whitespace."""
        text = text.lower()
        text = ' '.join(text.split())
        return text

    def tokenize(self, text):
        """Tokenize normalized text."""
        text = self.normalize_text(text)
        tokens = re.findall(r'\b\w+\b', text)
        return tokens

    def fit(self, documents):
        """Learn word embeddings from documents using simplified CBOW."""
        # Build vocabulary
        word_set = set()
        for doc in documents:
            tokens = self.tokenize(doc)
            word_set.update(tokens)

        # Create vocabulary mapping
        self.vocabulary = {word: idx for idx, word in enumerate(sorted(word_set))}
        vocab_size = len(self.vocabulary)

        # Initialize word embeddings randomly
        np.random.seed(42)
        self.word_embeddings = np.random.randn(vocab_size, self.embedding_dim) * 0.01

        # Prepare training data (context-target pairs)
        training_data = []
        for doc in documents:
            tokens = self.tokenize(doc)
            for i, target_word in enumerate(tokens):
                if target_word not in self.vocabulary:
                    continue

                # Get context words within window
                start = max(0, i - self.window_size)
                end = min(len(tokens), i + self.window_size + 1)
                context_words = [tokens[j] for j in range(start, end) if j != i and tokens[j] in self.vocabulary]

                if context_words:
                    training_data.append((context_words, target_word))

        # Train embeddings using simplified CBOW
        print(f"Training Word2Vec with {len(training_data)} context-target pairs...")
        for epoch in range(self.epochs):
            np.random.shuffle(training_data)
            total_loss = 0

            for context_words, target_word in training_data:
                # Get context embeddings and average them
                context_indices = [self.vocabulary[w] for w in context_words]
                context_vectors = self.word_embeddings[context_indices]
                context_avg = np.mean(context_vectors, axis=0)

                # Get target embedding
                target_idx = self.vocabulary[target_word]
                target_vector = self.word_embeddings[target_idx]

                # Compute loss (negative sampling approximation)
                pos_score = np.dot(context_avg, target_vector)
                pos_loss = -np.log(self._sigmoid(pos_score) + 1e-10)

                # Negative samples
                neg_samples = 5
                neg_indices = np.random.choice(vocab_size, neg_samples, replace=False)
                neg_loss = 0
                for neg_idx in neg_indices:
                    if neg_idx != target_idx:
                        neg_vector = self.word_embeddings[neg_idx]
                        neg_score = np.dot(context_avg, neg_vector)
                        neg_loss += -np.log(1 - self._sigmoid(neg_score) + 1e-10)

                total_loss += pos_loss + neg_loss

                # Gradient descent update
                pos_grad = (self._sigmoid(pos_score) - 1) * self.learning_rate
                self.word_embeddings[target_idx] += pos_grad * context_avg

                for ctx_idx in context_indices:
                    self.word_embeddings[ctx_idx] += pos_grad * target_vector / len(context_indices)

                for neg_idx in neg_indices:
                    if neg_idx != target_idx:
                        neg_vector = self.word_embeddings[neg_idx]
                        neg_score = np.dot(context_avg, neg_vector)
                        neg_grad = self._sigmoid(neg_score) * self.learning_rate

                        self.word_embeddings[neg_idx] += neg_grad * context_avg
                        for ctx_idx in context_indices:
                            self.word_embeddings[ctx_idx] += neg_grad * neg_vector / len(context_indices)

            if (epoch + 1) % 1 == 0:
                avg_loss = total_loss / len(training_data)
                print(f"  Epoch {epoch + 1}/{self.epochs}, Loss: {avg_loss:.4f}")

        # Normalize embeddings
        norms = np.linalg.norm(self.word_embeddings, axis=1, keepdims=True)
        self.word_embeddings = self.word_embeddings / (norms + 1e-10)

        return self

    def _sigmoid(self, x):
        """Sigmoid activation function with numerical stability."""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def transform(self, documents):
        """Transform documents to sentence vectors (average of word embeddings)."""
        n_docs = len(documents)
        sentence_vectors = np.zeros((n_docs, self.embedding_dim))

        for doc_idx, doc in enumerate(documents):
            tokens = self.tokenize(doc)
            word_vectors = []

            for token in tokens:
                if token in self.vocabulary:
                    word_idx = self.vocabulary[token]
                    word_vectors.append(self.word_embeddings[word_idx])

            # Average word vectors to get sentence vector
            if word_vectors:
                sentence_vectors[doc_idx] = np.mean(word_vectors, axis=0)

        # Normalize sentence vectors
        norms = np.linalg.norm(sentence_vectors, axis=1, keepdims=True)
        sentence_vectors = sentence_vectors / (norms + 1e-10)

        return sentence_vectors

    def fit_transform(self, documents):
        """Fit and transform in one step."""
        self.fit(documents)
        return self.transform(documents)


class KMeans:
    """K-Means clustering implemented from scratch using numpy."""

    def __init__(self, n_clusters=3, max_iter=300, random_state=42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state
        self.centroids = None
        self.labels = None

    def fit(self, X):
        """Fit K-Means clustering."""
        np.random.seed(self.random_state)
        n_samples, n_features = X.shape

        # Initialize centroids randomly from data points
        random_indices = np.random.choice(n_samples, self.n_clusters, replace=False)
        self.centroids = X[random_indices].copy()

        for iteration in range(self.max_iter):
            # Assign each point to nearest centroid
            old_labels = self.labels
            self.labels = self._assign_clusters(X)

            # Update centroids
            new_centroids = np.zeros((self.n_clusters, n_features))
            for k in range(self.n_clusters):
                cluster_points = X[self.labels == k]
                if len(cluster_points) > 0:
                    new_centroids[k] = cluster_points.mean(axis=0)
                else:
                    new_centroids[k] = X[np.random.choice(n_samples)]

            self.centroids = new_centroids

            # Check convergence
            if old_labels is not None and np.array_equal(old_labels, self.labels):
                break

        return self

    def _assign_clusters(self, X):
        """Assign each point to the nearest centroid."""
        distances = self._euclidean_distance(X, self.centroids)
        return np.argmin(distances, axis=1)

    def _euclidean_distance(self, X, centroids):
        """Calculate Euclidean distance between points and centroids."""
        n_samples = X.shape[0]
        n_centroids = centroids.shape[0]
        distances = np.zeros((n_samples, n_centroids))

        for i in range(n_centroids):
            distances[:, i] = np.sqrt(np.sum((X - centroids[i])**2, axis=1))

        return distances

    def fit_predict(self, X):
        """Fit and return cluster labels."""
        self.fit(X)
        return self.labels


class PCA:
    """Principal Component Analysis implemented from scratch using numpy."""

    def __init__(self, n_components=2):
        self.n_components = n_components
        self.mean = None
        self.components = None
        self.explained_variance = None
        self.explained_variance_all = None

    def fit(self, X):
        """Fit PCA by computing principal components."""
        # Center the data
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean

        # Compute covariance matrix
        n_samples = X.shape[0]
        covariance_matrix = (X_centered.T @ X_centered) / (n_samples - 1)

        # Compute eigenvalues and eigenvectors
        eigenvalues, eigenvectors = np.linalg.eig(covariance_matrix)

        # Sort eigenvectors by eigenvalues in descending order
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        # Store all eigenvalues for scree plot
        self.explained_variance_all = np.real(eigenvalues)

        # Store the first n_components eigenvectors
        self.components = eigenvectors[:, :self.n_components].T
        self.explained_variance = eigenvalues[:self.n_components]

        return self

    def transform(self, X):
        """Transform data to the principal component space."""
        X_centered = X - self.mean
        return X_centered @ self.components.T

    def fit_transform(self, X):
        """Fit and transform in one step."""
        self.fit(X)
        return self.transform(X)


class TSNE:
    """t-SNE (t-distributed Stochastic Neighbor Embedding) implemented from scratch using numpy."""

    def __init__(self, n_components=2, perplexity=30.0, learning_rate=200.0, n_iter=1000, random_state=42):
        self.n_components = n_components
        self.perplexity = perplexity
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.random_state = random_state
        self.kl_divergence_history = []

    def fit_transform(self, X):
        """Fit and transform data using t-SNE."""
        np.random.seed(self.random_state)
        n_samples = X.shape[0]

        # Compute pairwise affinities in high-dimensional space
        print(f"Computing pairwise affinities with perplexity={self.perplexity}...")
        P = self._compute_pairwise_affinities(X)

        # Initialize low-dimensional embedding
        Y = np.random.randn(n_samples, self.n_components) * 0.0001

        # Momentum and gains for gradient descent
        momentum = 0.5
        final_momentum = 0.8
        momentum_switch_iter = 250

        Y_velocity = np.zeros_like(Y)
        gains = np.ones_like(Y)

        # Reset KL divergence history
        self.kl_divergence_history = []

        # Gradient descent optimization
        print(f"Optimizing t-SNE embedding for {self.n_iter} iterations...")
        for iteration in range(self.n_iter):
            # Compute pairwise affinities in low-dimensional space
            Q = self._compute_low_dim_affinities(Y)

            # Compute and store KL divergence
            kl_divergence = self._compute_kl_divergence(P, Q)
            self.kl_divergence_history.append(kl_divergence)

            # Compute gradient
            gradient = self._compute_gradient(P, Q, Y)

            # Update gains for adaptive learning rate
            gains = (gains + 0.2) * ((gradient > 0) != (Y_velocity > 0)) + \
                    (gains * 0.8) * ((gradient > 0) == (Y_velocity > 0))
            gains = np.maximum(gains, 0.01)

            # Update momentum
            if iteration == momentum_switch_iter:
                momentum = final_momentum

            # Update Y with momentum
            Y_velocity = momentum * Y_velocity - self.learning_rate * gains * gradient
            Y = Y + Y_velocity

            # Center the embedding
            Y = Y - np.mean(Y, axis=0)

            # Print progress
            if (iteration + 1) % 100 == 0:
                print(f"  Iteration {iteration + 1}/{self.n_iter}, KL divergence: {kl_divergence:.4f}")

        return Y

    def _compute_pairwise_affinities(self, X):
        """Compute pairwise affinities using Gaussian kernel with binary search for sigma."""
        n_samples = X.shape[0]
        P = np.zeros((n_samples, n_samples))

        # Compute pairwise squared distances
        sum_X = np.sum(X**2, axis=1)
        D = sum_X[:, np.newaxis] + sum_X[np.newaxis, :] - 2 * X @ X.T

        # For each point, find the appropriate sigma using binary search
        target_entropy = np.log(self.perplexity)
        for i in range(n_samples):
            # Binary search for sigma
            beta_min = -np.inf
            beta_max = np.inf
            beta = 1.0

            for _ in range(50):  # Maximum 50 iterations for binary search
                # Compute P_i|j with current beta
                P_i = np.exp(-D[i] * beta)
                P_i[i] = 0
                sum_P_i = np.sum(P_i)

                if sum_P_i == 0:
                    P_i = np.ones(n_samples) / (n_samples - 1)
                    P_i[i] = 0
                    sum_P_i = 1.0

                P_i = P_i / sum_P_i

                # Compute entropy
                H = -np.sum(P_i[P_i > 0] * np.log2(P_i[P_i > 0]))

                # Adjust beta based on entropy
                H_diff = H - target_entropy
                if np.abs(H_diff) < 1e-5:
                    break

                if H_diff > 0:
                    beta_min = beta
                    if beta_max == np.inf:
                        beta = beta * 2
                    else:
                        beta = (beta + beta_max) / 2
                else:
                    beta_max = beta
                    if beta_min == -np.inf:
                        beta = beta / 2
                    else:
                        beta = (beta + beta_min) / 2

            P[i] = P_i

        # Symmetrize and normalize
        P = (P + P.T) / (2 * n_samples)
        P = np.maximum(P, 1e-12)

        return P

    def _compute_low_dim_affinities(self, Y):
        """Compute pairwise affinities in low-dimensional space using Student t-distribution."""
        n_samples = Y.shape[0]

        # Compute pairwise squared distances
        sum_Y = np.sum(Y**2, axis=1)
        D = sum_Y[:, np.newaxis] + sum_Y[np.newaxis, :] - 2 * Y @ Y.T

        # Student t-distribution with 1 degree of freedom
        Q = 1 / (1 + D)
        np.fill_diagonal(Q, 0)

        # Normalize
        Q = Q / np.sum(Q)
        Q = np.maximum(Q, 1e-12)

        return Q

    def _compute_gradient(self, P, Q, Y):
        """Compute gradient of KL divergence."""
        n_samples = Y.shape[0]

        # Compute pairwise differences
        PQ_diff = P - Q

        # Compute pairwise squared distances
        sum_Y = np.sum(Y**2, axis=1)
        D = sum_Y[:, np.newaxis] + sum_Y[np.newaxis, :] - 2 * Y @ Y.T

        # Compute (1 + ||y_i - y_j||^2)^-1
        inv_dist = 1 / (1 + D)
        np.fill_diagonal(inv_dist, 0)

        # Compute gradient
        gradient = np.zeros_like(Y)
        for i in range(n_samples):
            diff = Y[i] - Y
            gradient[i] = 4 * np.sum((PQ_diff[i, :, np.newaxis] * inv_dist[i, :, np.newaxis]) * diff, axis=0)

        return gradient

    def _compute_kl_divergence(self, P, Q):
        """Compute KL divergence between P and Q."""
        return np.sum(P * np.log(P / Q))


def visualize_both(X_pca, X_tsne, labels, num_clusters):
    """Visualize clusters on both PCA and t-SNE axes in separate windows."""
    colors = ['blue', 'red', 'green', 'orange', 'purple']

    # Create PCA plot
    fig1 = plt.figure(figsize=(12, 8))
    for cluster_id in range(num_clusters):
        cluster_points = X_pca[labels == cluster_id]
        plt.scatter(
            cluster_points[:, 0],
            cluster_points[:, 1],
            c=colors[cluster_id],
            label=f'Cluster {cluster_id}',
            alpha=0.6,
            s=100,
            edgecolors='black',
            linewidth=0.5
        )
    plt.xlabel('First Principal Component', fontsize=12)
    plt.ylabel('Second Principal Component', fontsize=12)
    plt.title('K-Means Clustering Visualization on PCA Axes', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig1.savefig('pca_clusters_plot.png', dpi=300)

    # Create t-SNE plot
    fig2 = plt.figure(figsize=(12, 8))
    for cluster_id in range(num_clusters):
        cluster_points = X_tsne[labels == cluster_id]
        plt.scatter(
            cluster_points[:, 0],
            cluster_points[:, 1],
            c=colors[cluster_id],
            label=f'Cluster {cluster_id}',
            alpha=0.6,
            s=100,
            edgecolors='black',
            linewidth=0.5
        )
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    plt.title('K-Means Clustering Visualization on t-SNE Axes', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig2.savefig('tsne_clusters_plot.png', dpi=300)

    print("\nVisualizations saved as 'pca_clusters_plot.png' and 'tsne_clusters_plot.png'")
    plt.show()


def create_scree_plots(pca, tsne):
    """Create scree plots for PCA and convergence plot for t-SNE."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # PCA Scree Plot
    explained_variance = pca.explained_variance_all
    total_variance = np.sum(explained_variance)
    variance_ratio = explained_variance / total_variance * 100
    cumulative_variance_ratio = np.cumsum(variance_ratio)

    n_components_to_show = min(20, len(explained_variance))
    x_values = np.arange(1, n_components_to_show + 1)

    ax1_twin = ax1.twinx()

    bars = ax1.bar(x_values, variance_ratio[:n_components_to_show],
                    alpha=0.6, color='steelblue', edgecolor='black', linewidth=0.5,
                    label='Individual Variance')
    line = ax1_twin.plot(x_values, cumulative_variance_ratio[:n_components_to_show],
                          color='darkred', marker='o', linewidth=2, markersize=6,
                          label='Cumulative Variance')

    ax1.set_xlabel('Principal Component', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Explained Variance (%)', fontsize=12, fontweight='bold')
    ax1_twin.set_ylabel('Cumulative Variance (%)', fontsize=12, fontweight='bold')
    ax1.set_title('PCA Scree Plot', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.set_xticks(x_values)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=10)

    # t-SNE Convergence Plot
    iterations = np.arange(1, len(tsne.kl_divergence_history) + 1)
    ax2.plot(iterations, tsne.kl_divergence_history,
             color='darkgreen', linewidth=2, alpha=0.8)
    ax2.fill_between(iterations, tsne.kl_divergence_history,
                      alpha=0.3, color='lightgreen')

    ax2.set_xlabel('Iteration', fontsize=12, fontweight='bold')
    ax2.set_ylabel('KL Divergence', fontsize=12, fontweight='bold')
    ax2.set_title('t-SNE Convergence Plot', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    final_kl = tsne.kl_divergence_history[-1]
    ax2.axhline(y=final_kl, color='red', linestyle='--', linewidth=1,
                label=f'Final KL: {final_kl:.4f}')
    ax2.legend(loc='upper right', fontsize=10)

    plt.tight_layout()
    fig.savefig('scree_plots.png', dpi=300)
    print("\nScree plots saved as 'scree_plots.png'")
    plt.show()


def main():
    # Parameters
    num_clusters = 3

    # Load and vectorize sentences
    print("Loading and vectorizing sentences...")
    sentences = load_sentences('sentences.json')

    vectorizer = Word2VecVectorizer(embedding_dim=100, window_size=2, learning_rate=0.01, epochs=5)
    sentence_vectors = vectorizer.fit_transform(sentences)

    # Perform K-Means clustering
    print("\nPerforming K-Means clustering...")
    kmeans = KMeans(n_clusters=num_clusters, random_state=42)
    labels = kmeans.fit_predict(sentence_vectors)

    # Apply PCA for dimensionality reduction
    print("\nApplying PCA for dimensionality reduction...")
    pca = PCA(n_components=2)
    sentence_vectors_pca = pca.fit_transform(sentence_vectors)

    # Print PCA explained variance
    total_variance = np.sum(pca.explained_variance)
    print(f"PCA Explained variance by PC1: {pca.explained_variance[0]:.4f} ({pca.explained_variance[0]/total_variance*100:.2f}%)")
    print(f"PCA Explained variance by PC2: {pca.explained_variance[1]:.4f} ({pca.explained_variance[1]/total_variance*100:.2f}%)")

    # Apply t-SNE for dimensionality reduction
    print("\nApplying t-SNE for dimensionality reduction...")
    tsne = TSNE(n_components=2, perplexity=30.0, learning_rate=200.0, n_iter=1000, random_state=42)
    sentence_vectors_tsne = tsne.fit_transform(sentence_vectors)

    # Visualize clusters on both PCA and t-SNE axes
    print("\nVisualizing clusters on both PCA and t-SNE axes...")
    visualize_both(sentence_vectors_pca, sentence_vectors_tsne, labels, num_clusters)

    # Create scree plots
    print("\nGenerating scree plots...")
    create_scree_plots(pca, tsne)

    print("\n" + "="*80)
    print("PCA and t-SNE visualization complete!")
    print("="*80)


if __name__ == '__main__':
    main()
