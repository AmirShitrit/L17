import json
import numpy as np
from collections import defaultdict
import re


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
        # Remove extra whitespace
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
                # Positive sample (target word)
                pos_score = np.dot(context_avg, target_vector)
                pos_loss = -np.log(self._sigmoid(pos_score) + 1e-10)

                # Negative samples (random words)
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
                # Positive gradient
                pos_grad = (self._sigmoid(pos_score) - 1) * self.learning_rate
                self.word_embeddings[target_idx] += pos_grad * context_avg

                # Context gradient
                for ctx_idx in context_indices:
                    self.word_embeddings[ctx_idx] += pos_grad * target_vector / len(context_indices)

                # Negative gradients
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
                    # If cluster is empty, reinitialize with random point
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


class KNeighborsClassifier:
    """K-Nearest Neighbors classifier implemented from scratch using numpy."""

    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        """Store training data."""
        self.X_train = X
        self.y_train = y
        return self

    def predict(self, X):
        """Predict class labels for samples in X."""
        predictions = []

        for x in X:
            # Calculate distances to all training points
            distances = np.sqrt(np.sum((self.X_train - x)**2, axis=1))

            # Get indices of k nearest neighbors
            k_indices = np.argsort(distances)[:self.n_neighbors]

            # Get labels of k nearest neighbors
            k_nearest_labels = self.y_train[k_indices]

            # Return most common label (majority vote)
            unique, counts = np.unique(k_nearest_labels, return_counts=True)
            prediction = unique[np.argmax(counts)]
            predictions.append(prediction)

        return np.array(predictions)


def group_by_cluster(sentences, labels, num_clusters):
    """Group sentences by their cluster labels."""
    clusters = {i: [] for i in range(num_clusters)}
    for sentence, label in zip(sentences, labels):
        clusters[label].append(sentence)
    return clusters


def display_clusters(clusters):
    """Display clusters with their sentences."""
    for cluster_id, sentences in clusters.items():
        print(f"\n{'='*80}")
        print(f"CLUSTER {cluster_id} ({len(sentences)} sentences)")
        print('='*80)
        for sentence in sentences:
            print(f"  - {sentence}")


def print_new_sentence_assignments(new_sentences, labels):
    """Print cluster assignments for new sentences."""
    print(f"\n{'='*80}")
    print(f"NEW SENTENCE CLUSTER ASSIGNMENTS ({len(new_sentences)} sentences)")
    print('='*80)
    for sentence, label in zip(new_sentences, labels):
        print(f"Cluster {label}: {sentence}")


def main():
    # Parameters
    num_clusters = 3

    # Load and vectorize original sentences
    print("Loading and vectorizing sentences...")
    sentences = load_sentences('sentences.json')

    # Use Word2Vec for vectorization
    vectorizer = Word2VecVectorizer(embedding_dim=100, window_size=2, learning_rate=0.01, epochs=5)
    sentence_vectors = vectorizer.fit_transform(sentences)

    # Perform K-Means clustering
    print("\nPerforming K-Means clustering...")
    kmeans = KMeans(n_clusters=num_clusters, random_state=42)
    labels = kmeans.fit_predict(sentence_vectors)

    # Display clusters
    clusters = group_by_cluster(sentences, labels, num_clusters)
    display_clusters(clusters)

    print("\n" + "="*80)
    print("Clustering complete!")
    print("="*80)


if __name__ == '__main__':
    main()
