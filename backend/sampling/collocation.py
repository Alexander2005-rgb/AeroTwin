import numpy as np
from scipy.stats import qmc


class CollocationSampler:

    def __init__(self, dim=3, seed=42):

        if dim not in (2, 3):
            raise ValueError("Dimension must be 2 or 3")

        self.dim = dim
        self.rng = np.random.default_rng(seed)

    def sample(self, n, method="random"):

        if n <= 0:
            raise ValueError("Number of points must be positive")

        if method == "random":

            points = self.rng.random(
                (n, self.dim + 1)
            )

        elif method == "lhs":

            sampler = qmc.LatinHypercube(
                d=self.dim + 1,
                seed=int(
                    self.rng.integers(0, 2**32 - 1)
                )
            )

            points = sampler.random(n)

        else:
            raise ValueError("Unknown sampling method")

        # Avoid accidental boundary coordinates
        return np.clip(
            points, 1e-6, 1 - 1e-6
        ).astype(np.float32)

    def interior(self, n, method="random"):

        return self.sample(n, method)

    def boundary(self, n, method="random"):

        points = self.sample(n, method)

        # 2 faces for every spatial dimension
        faces = np.arange(n) % (2 * self.dim)
        self.rng.shuffle(faces)

        axes = faces // 2
        values = faces % 2

        points[np.arange(n), axes] = values

        return points

    def initial(self, n, method="random"):

        points = self.sample(n, method)

        # Last column is time
        points[:, -1] = 0.0

        return points

    def generate(
        self,
        n_domain=4096,
        n_boundary=1024,
        n_initial=1024,
        method="random"
    ):

        return {
            "interior": self.interior(
                n_domain, method
            ),
            "boundary": self.boundary(
                n_boundary, method
            ),
            "initial": self.initial(
                n_initial, method
            )
        }