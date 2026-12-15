import numpy as np
import pytest

from sampling.collocation import CollocationSampler


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("method", ["random", "lhs"])
def test_sampling(dim, method):

    sampler = CollocationSampler(
        dim=dim,
        seed=42
    )

    points = sampler.generate(
        n_domain=1000,
        n_boundary=200,
        n_initial=200,
        method=method
    )

    interior = points["interior"]
    boundary = points["boundary"]
    initial = points["initial"]

    assert interior.shape == (
        1000, dim + 1
    )

    assert boundary.shape == (
        200, dim + 1
    )

    assert initial.shape == (
        200, dim + 1
    )

    # Interior coordinates must be inside the domain
    assert np.all(interior > 0)
    assert np.all(interior < 1)

    # Every boundary point must touch a spatial face
    spatial = boundary[:, :-1]

    assert np.all(
        np.any(
            (spatial == 0) |
            (spatial == 1),
            axis=1
        )
    )

    # All initial points must have time = 0
    assert np.all(initial[:, -1] == 0)


def test_reproducibility():

    first = CollocationSampler(
        dim=3, seed=42
    ).interior(1000)

    second = CollocationSampler(
        dim=3, seed=42
    ).interior(1000)

    assert np.array_equal(
        first, second
    )