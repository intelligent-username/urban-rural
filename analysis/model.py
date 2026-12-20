from typing import Optional
import numpy as np
from numpy.typing import NDArray

class LogisticRegression:
    """Binary logistic regression with full-batch gradient descent."""

    weights: NDArray[np.float64]
    # w_0
    intercept: float
    step: int
    steps_limit: int

    # Number of data points
    n: int

    # Learning rate
    lr: float

    # Number of times we're willing to tolerate NOT
    # seeing an improvement in validation before
    # stopping early.
    tolerance: int
    divs: int
    currLoss: float
    prevLoss: float

    # Learning rate decay?
    ld: float

    # CLASSIFICATION threshold
    threshold: float

    def __init__(self, weights: Optional[NDArray[np.float64]] = None, 
                       intercept: float = 0.0,
                       n: int = 1,
                       p: int = 1,
                       steps_limit: int = 10000,
                       tolerance: int = 5,
                       ld: float = 0.001,
                       threshold: float = 0.5):
        """Allocate p weights by default. Training infers n from the data."""

        if weights is None:
            weights = np.zeros(p)

        self.weights = weights
        self.intercept = intercept

        self.steps_limit = steps_limit
        self.step = 0
        self.lr = 0.01
        self.tolerance = tolerance
        self.divs = 0
        self.currLoss = float("inf")
        self.prevLoss = float("inf")
        self.ld = ld
        self.n = n
        self.threshold = threshold
        self.stats = {}


    def train(self, 
              X, y,
              X_val=None, y_val=None):
        """Restore the weights with lowest validation loss, or training loss if validation is omitted."""

        if (X_val is None) != (y_val is None):
            raise ValueError("Provide both X_val and y_val")
        if X_val is None:
            X_val, y_val = X, y
        if np.shape(y) != (len(X),) or not len(X):
            raise ValueError("Expected one label per training row")
        self.n = X.shape[0]
        self.step = self.divs = 0
        self.currLoss = self.loss_function(self.predict_prob(X_val), y_val)
        best_loss = reference = self.currLoss
        best_weights, best_intercept = self.weights.copy(), self.intercept

        while self.check_conditions():
            self.gradient_descent(X, y)
            self.step += 1
            self.prevLoss = self.currLoss
            self.currLoss = self.loss_function(self.predict_prob(X_val), y_val)
            if self.currLoss < best_loss:
                best_loss = self.currLoss
                best_weights, best_intercept = self.weights.copy(), self.intercept
            # Only improvements larger than ld reset patience.
            if self.currLoss < reference * (1 - self.ld):
                reference = self.currLoss
                self.divs = 0
            else:
                self.divs += 1

        self.weights, self.intercept = best_weights, best_intercept
        self.currLoss = best_loss

    def evaluate(self, X, y):
        """Return binary metrics and a confusion matrix with actual classes in rows."""
        probs = self.predict_prob(X)
        y = np.asarray(y)
        loss = self.loss_function(probs, y)
        pred = probs > self.threshold
        tn, fp, fn, tp = np.bincount(2 * y.astype(int) + pred, minlength=4)
        return {
            "loss": loss,
            "accuracy": (tp + tn) / len(y),
            "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "confusion_matrix": np.array([[tn, fp], [fn, tp]]),
        }

    def save(self, path, stats=None):
        """Save weights, bias, threshold and feature scales."""
        stats = self.stats if stats is None else stats
        with open(path, "wb") as file:
            np.savez(file, weights=self.weights, intercept=self.intercept,
                     threshold=self.threshold, features=np.array(list(stats), dtype=str),
                     scales=np.array(list(stats.values()), dtype=float))

    @classmethod
    def load(cls, path):
        """Load a model. Apply model.stats to raw features before prediction."""
        with np.load(path, allow_pickle=False) as data:
            model = cls(weights=data["weights"], intercept=float(data["intercept"]),
                        threshold=float(data["threshold"]))
            model.stats = dict(zip(data["features"].tolist(), map(tuple, data["scales"].tolist())))
        return model

    def predict(self, X):
        """Return True for probabilities above the threshold."""
        return self.predict_prob(X) > self.threshold


    def predict_prob(self, X):
        """Return the probability of class 1."""
        z = X @ self.weights + self.intercept
        return self.sigmoid(z)


        
    def gradient_descent(self, X: NDArray[np.float64], y: NDArray[np.float64]):
        """Update weights and bias in place."""
        w, b = self.loss_gradient(X, self.predict_prob(X), y)
        self.weights -= self.lr * w
        self.intercept -= self.lr * b
        

    def check_conditions(self):
        return self.step < self.steps_limit and self.divs < self.tolerance

    def loss_function(self, p: np.ndarray, a: np.ndarray) -> float:
        """Return mean binary cross-entropy for probabilities p and labels a."""
        a = np.asarray(a)
        if a.ndim != 1 or a.shape != np.shape(p) or not len(a):
            raise ValueError("Expected matching nonempty 1-D predictions and labels")
        p = np.clip(p, 1e-15, 1 - 1e-15)  # Avoid log(0)
        t1 = a * np.log(p)
        t2 = (1 - a) * np.log(1 - p)

        return -np.mean(t1 + t2)


    def loss_gradient(self, X: np.ndarray, predictions: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, float]:
        """Return the weight and bias gradients."""
        error = predictions - a
        grad_w = (1 / self.n) * X.T @ error
        grad_b = (1 / self.n) * np.sum(error)
        
        return grad_w, grad_b
        

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

if __name__ == "__main__":
    print("This is the model definition module")
    print("(P.S.: import it instead of runnning it)")
