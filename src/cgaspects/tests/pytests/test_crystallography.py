"""Cell volume and fractional/Cartesian/reciprocal conversions.

Every case is checked against a reference built independently of the
closed-form matrices: the metric tensor G and its Cholesky factor. The
triclinic cells matter most. An error in the cross term of the volume (or a
missing transpose) is exactly zero whenever two angles are 90 degrees, so
orthogonal and monoclinic cells alone cannot catch it.
"""

import numpy as np
import pytest

from cgaspects.gui.utils.crystallography import Cell, Crystallography

CELLS = {
    "cubic": (10, 10, 10, 90, 90, 90),
    "monoclinic": (13.65, 9.26, 8.47, 90, 100.28, 90),
    "hexagonal": (10, 10, 15, 90, 90, 120),
    "rhombohedral": (8, 8, 8, 75, 75, 75),
    "triclinic": (7.0, 8.5, 11.2, 82, 76, 64),
    "triclinic_obtuse": (5, 6, 7, 110, 115, 120),
    "triclinic_near_flat": (5, 5, 5, 60, 60, 119),
}


def metric(a, b, c, alpha, beta, gamma):
    ca, cb, cg = np.cos(np.radians([alpha, beta, gamma]))
    return np.array(
        [
            [a * a, a * b * cg, a * c * cb],
            [a * b * cg, b * b, b * c * ca],
            [a * c * cb, b * c * ca, c * c],
        ]
    )


def reference_rows(params):
    """Lattice vectors as rows (a along x, b in xy): Cholesky of G."""
    return np.linalg.cholesky(metric(*params))


@pytest.fixture(params=list(CELLS), ids=list(CELLS))
def case(request):
    params = CELLS[request.param]
    return params, Crystallography(Cell(*params))


def test_volume_matches_metric_determinant(case):
    params, cryst = case
    expected = np.sqrt(np.linalg.det(metric(*params)))
    assert cryst.volume == pytest.approx(expected, rel=1e-12)
    assert Crystallography.get_volume(params) == pytest.approx(expected, rel=1e-12)


def test_get_volume_vectorised():
    box = np.array(list(CELLS.values()), dtype=float)
    expected = [np.sqrt(np.linalg.det(metric(*p))) for p in box]
    np.testing.assert_allclose(Crystallography.get_volume(box), expected, rtol=1e-12)
    np.testing.assert_allclose(Crystallography.get_volume(box.T), expected, rtol=1e-12)


def test_direct_matrix_reproduces_cell(case):
    params, cryst = case
    np.testing.assert_allclose(cryst.direct, reference_rows(params), atol=1e-10)
    a_vec, b_vec, c_vec = cryst.direct
    lengths = np.linalg.norm(cryst.direct, axis=1)
    np.testing.assert_allclose(lengths, params[:3], rtol=1e-12)

    def angle(u, v):
        return np.degrees(np.arccos(u @ v / (np.linalg.norm(u) * np.linalg.norm(v))))

    np.testing.assert_allclose(
        [angle(b_vec, c_vec), angle(a_vec, c_vec), angle(a_vec, b_vec)], params[3:], atol=1e-9
    )


def test_frac_cart_round_trip(case):
    params, cryst = case
    rng = np.random.default_rng(0)
    frac = rng.uniform(-1, 2, (200, 3))
    cart = cryst.frac_to_cart(frac)
    np.testing.assert_allclose(cart, frac @ reference_rows(params), atol=1e-10)
    np.testing.assert_allclose(cryst.cart_to_frac(cart), frac, atol=1e-12)


def test_miller_normals_and_round_trip(case):
    params, cryst = case
    rows = reference_rows(params)
    recip = np.linalg.inv(rows).T  # rows are a*, b*, c*
    g = np.arange(-2, 3)
    hkl = np.array(np.meshgrid(g, g, g)).reshape(3, -1).T
    hkl = hkl[np.any(hkl != 0, axis=1)].astype(float)

    normals = cryst.miller_to_cart_normal(hkl)
    np.testing.assert_allclose(normals, hkl @ recip, atol=1e-12)
    np.testing.assert_allclose(cryst.cart_to_miller(normals), hkl, atol=1e-10)
