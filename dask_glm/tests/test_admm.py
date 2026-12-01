import dask.array as da
import numpy as np
import pytest
from dask import persist

from dask_glm.algorithms import admm, local_update
from dask_glm.families import Logistic, Normal
from dask_glm.regularizers import L1
from dask_glm.utils import make_y, to_dask_cupy_array_xy


@pytest.mark.parametrize("N", [1000, pytest.param(10000, marks=pytest.mark.slow)])
@pytest.mark.parametrize(
    "beta",
    [
        np.array([-1.5, 3]),
        np.array([35, 2, 0, -3.2]),
        np.array([-1e-2, 1e-4, 1.0, 2e-3, -1.2]),
    ],
)
@pytest.mark.parametrize("family", [Logistic, Normal])
def test_local_update(N, beta, family):
    M = beta.shape[0]
    X = np.random.random((N, M))
    y = np.random.random(N) > 0.4
    u = np.zeros(M)
    z = np.random.random(M)
    rho = 1e7

    def create_local_gradient(func):
        def wrapped(beta, X, y, z, u, rho):
            return func(beta, X, y) + rho * (beta - z + u)

        return wrapped

    def create_local_f(func):
        def wrapped(beta, X, y, z, u, rho):
            return func(beta, X, y) + (rho / 2) * np.dot(beta - z + u, beta - z + u)

        return wrapped

    f = create_local_f(family.pointwise_loss)
    fprime = create_local_gradient(family.pointwise_gradient)

    result = local_update(X, y, beta, z, u, rho, f=f, fprime=fprime)

    assert np.allclose(result, z, atol=2e-3)


@pytest.mark.slow
@pytest.mark.parametrize("N", [1000, 10000])
@pytest.mark.parametrize("nchunks", [5, 10])
@pytest.mark.parametrize("p", [1, 5, 10])
@pytest.mark.parametrize("is_cupy", [True, False])
def test_admm_with_large_lamduh(N, p, nchunks, is_cupy):
    X = da.random.random((N, p), chunks=(N // nchunks, p))
    beta = np.random.random(p)
    y = make_y(X, beta=np.array(beta), chunks=(N // nchunks,))

    if is_cupy:
        cupy = pytest.importorskip("cupy")
        X, y = to_dask_cupy_array_xy(X, y, cupy)

    X, y = persist(X, y)
    z = admm(X, y, regularizer=L1(), lamduh=1e5, rho=20, max_iter=500)

    assert np.allclose(z, np.zeros(p), atol=1e-4)


@pytest.mark.parametrize("row_chunk", [6, 2])
def test_admm_with_chunked_features(row_chunk):
    X = da.from_array(np.tile(np.eye(2), (3, 1)), chunks=(row_chunk, 1))
    y = X @ np.array([2.0, -3.0])

    beta = admm(
        X, y, family=Normal, lamduh=3, normalize=False, abstol=1e-8, reltol=1e-8
    )

    # Each feature occurs three times, so the L1 penalty shrinks it by 3 / (2 * 3).
    np.testing.assert_allclose(beta, [1.5, -2.5], atol=1e-6)
