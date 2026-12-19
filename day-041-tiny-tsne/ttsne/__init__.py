"""tiny-tsne: t-SNE from scratch in NumPy."""

from .affinity import joint_probabilities, joint_probabilities_nn
from .metrics import kl_divergence, knn_accuracy, trustworthiness
from .tsne import TSNE, pca_init

__all__ = [
    "TSNE",
    "pca_init",
    "joint_probabilities",
    "joint_probabilities_nn",
    "kl_divergence",
    "knn_accuracy",
    "trustworthiness",
]
__version__ = "0.1.0"
