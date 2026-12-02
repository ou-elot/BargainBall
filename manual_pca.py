"""Small NumPy PCA implementation for standardized 2D input arrays."""

import numpy as np


class ManualPCA:
    """PCA using NumPy's SVD, with sklearn-compatible variance selection."""

    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, values):
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1:
            raise ValueError("PCA input must be a 2D matrix with at least two rows.")
        if not np.isfinite(values).all():
            raise ValueError("PCA input must contain only finite values.")

        self.n_samples_, self.n_features_in_ = values.shape
        self.mean_ = values.mean(axis=0)
        centered = values - self.mean_
        _, singular_values, right_vectors = np.linalg.svd(
            centered,
            full_matrices=False,
        )

        # Match the deterministic sign convention used by common PCA libraries:
        # make the largest-magnitude loading in each component positive.
        largest_loading = np.argmax(np.abs(right_vectors), axis=1)
        signs = np.sign(
            right_vectors[np.arange(len(right_vectors)), largest_loading]
        )
        signs[signs == 0] = 1.0
        right_vectors = right_vectors * signs[:, np.newaxis]

        explained_variance = singular_values**2 / (self.n_samples_ - 1)
        total_variance = explained_variance.sum()
        if total_variance <= 0:
            raise ValueError("PCA input has no variance.")
        explained_ratio = explained_variance / total_variance

        if isinstance(self.n_components, float):
            if not 0 < self.n_components <= 1:
                raise ValueError("A variance threshold must be in (0, 1].")
            count = int(
                np.searchsorted(
                    np.cumsum(explained_ratio),
                    self.n_components,
                    side="left",
                )
                + 1
            )
        else:
            count = int(self.n_components)
            if count < 1 or count > min(values.shape):
                raise ValueError("n_components is outside the valid range.")

        self.n_components_ = count
        self.components_ = right_vectors[:count].copy()
        self.explained_variance_ = explained_variance[:count].copy()
        self.explained_variance_ratio_ = explained_ratio[:count].copy()
        self.all_explained_variance_ratio_ = explained_ratio.copy()
        self.noise_variance_ = float(explained_variance[count:].mean()) if count < len(explained_variance) else 0.0
        return self

    def transform(self, values):
        if not hasattr(self, "components_"):
            raise RuntimeError("Call fit before transform.")
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.n_features_in_:
            raise ValueError("Transform input has the wrong feature count.")
        if not np.isfinite(values).all():
            raise ValueError("Transform input must contain only finite values.")
        return (values - self.mean_) @ self.components_.T

    def fit_transform(self, values):
        return self.fit(values).transform(values)

    def inverse_transform(self, coordinates):
        if not hasattr(self, "components_"):
            raise RuntimeError("Call fit before inverse_transform.")
        coordinates = np.asarray(coordinates, dtype=np.float64)
        if coordinates.ndim != 2 or coordinates.shape[1] != self.n_components_:
            raise ValueError("Inverse-transform input has the wrong component count.")
        return coordinates @ self.components_ + self.mean_
