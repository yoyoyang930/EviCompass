"""Numerical invariants and acquisition-accounting checks from the manuscript."""
from dataclasses import replace
import unittest

import numpy as np

from evicompass.numeric import (
    AnalysisConfiguration, b3_wavelet, cell_intervals, choose_readout_cells,
    dfrft, discrete_hermite_basis, localization_energies, ordered_cell_summaries,
    paired_readout, readout_scalar_count, reflect_indices,
    validate_reference_compatibility, wavelet_raw_support, wavelet_support_radius,
)


class WaveletTests(unittest.TestCase):
    def test_reconstruction_and_constant_parent(self):
        rng = np.random.default_rng(8)
        for n in (16, 17, 32, 64, 128):
            with self.subTest(length=n):
                x = rng.normal(size=(2, n))
                components = b3_wavelet(x)
                self.assertEqual(tuple(components), ("A3", "D1", "D2", "D3"))
                np.testing.assert_allclose(sum(components.values()), x, atol=1e-14)
                constant = b3_wavelet(np.full(n, 7.25))
                np.testing.assert_array_equal(constant["A3"], 7.25)
                for detail in ("D1", "D2", "D3"):
                    np.testing.assert_array_equal(constant[detail], 0.0)

    def test_support_matches_actual_filter_dependencies_at_edges(self):
        # Impulses expose dependencies independently of the support mapper.
        for n in (16, 17, 32, 64, 128):
            operators = b3_wavelet(np.eye(n))
            for scale, operator in operators.items():
                for start, stop in ((0, 1), (0, 3), (n - 1, n), (n // 2, n // 2 + 1)):
                    with self.subTest(length=n, scale=scale, crop=(start, stop)):
                        actual = np.flatnonzero(np.any(np.abs(operator[:, start:stop]) > 1e-15,
                                                      axis=1))
                        support = wavelet_raw_support(n, start, stop, scale)
                        np.testing.assert_array_equal(support, actual)
                        self.assertTrue(np.all((support >= 0) & (support < n)))

    def test_local_support_radius_and_interior(self):
        self.assertEqual([wavelet_support_radius(j) for j in range(4)], [0, 2, 6, 14])
        np.testing.assert_array_equal(wavelet_raw_support(128, 50, 54, "D3"),
                                      np.arange(36, 68))
        np.testing.assert_array_equal(wavelet_raw_support(128, 0, 1, "A3"), np.arange(15))
        np.testing.assert_array_equal(wavelet_raw_support(128, 12, 17, "A0"), np.arange(12, 17))

    def test_reflection_matches_numpy_not_edge_repetition(self):
        values = np.arange(16)
        indices = np.arange(-40, 56)
        np.testing.assert_array_equal(values[reflect_indices(indices, 16)],
                                      np.pad(values, (40, 40), mode="reflect"))

    def test_parent_boundary_is_material(self):
        # Decomposing a crop changes its boundary conditions: crop AFTER filtering.
        values = np.linspace(-1, 3, 128) ** 2
        full = b3_wavelet(values)["D3"][32:64]
        cropped = b3_wavelet(values[32:64])["D3"]
        self.assertGreater(np.max(np.abs(full - cropped)), 0.01)


class FractionalTransformTests(unittest.TestCase):
    def test_real_hermite_basis_orders_and_dft_eigenvalues(self):
        for n in (16, 17, 32, 64, 128):
            with self.subTest(length=n):
                basis, orders = discrete_hermite_basis(n)
                expected = np.arange(n) if n % 2 else np.r_[np.arange(n - 1), n]
                np.testing.assert_array_equal(orders, expected)
                self.assertFalse(np.iscomplexobj(basis))
                np.testing.assert_allclose(basis.T @ basis, np.eye(n), atol=1e-13)
                np.testing.assert_allclose(np.fft.fft(basis, axis=0, norm="ortho"),
                                            basis * np.exp(-0.5j * np.pi * orders), atol=2e-13)

    def test_identity_centered_dft_additivity_inverse_and_energy(self):
        rng = np.random.default_rng(7)
        for n in (16, 17, 32, 64, 128):
            x = rng.normal(size=(2, n)) + 1j * rng.normal(size=(2, n))
            with self.subTest(length=n):
                np.testing.assert_allclose(dfrft(x, 0), x, atol=3e-13)
                expected = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(x, axes=-1),
                                                     axis=-1, norm="ortho"), axes=-1)
                np.testing.assert_allclose(dfrft(x, 1), expected, atol=3e-13)
                for alpha, beta in ((0.5, 1.25), (-0.5, 0.5), (1.25, 3.75)):
                    np.testing.assert_allclose(dfrft(dfrft(x, alpha), beta),
                                                dfrft(x, alpha + beta), atol=5e-13)
                    rotated = dfrft(x, alpha)
                    np.testing.assert_allclose(dfrft(rotated, -alpha), x, atol=5e-13)
                    np.testing.assert_allclose(np.sum(np.abs(rotated) ** 2, axis=-1),
                                                np.sum(np.abs(x) ** 2, axis=-1), rtol=2e-13)

    def test_repeated_half_order_and_four_period(self):
        x = np.arange(17, dtype=float)
        np.testing.assert_allclose(dfrft(dfrft(x, 0.5), 0.5), dfrft(x, 1), atol=1e-12)
        np.testing.assert_allclose(dfrft(x, 4), x, atol=1e-12)
        np.testing.assert_allclose(dfrft(x, 0.5), dfrft(x, 4.5), atol=1e-12)


class ReadoutTests(unittest.TestCase):
    def test_ordered_summaries_keep_sign_phase_rms_and_maximum(self):
        x = np.array([1 + 2j, -3 + 4j, 5 - 6j, 7 + 8j])
        expected = np.array([[-1, 3, np.sqrt(15), 5], [6, 1, np.sqrt(87), np.sqrt(113)]])
        np.testing.assert_allclose(ordered_cell_summaries(x, 2), expected)
        np.testing.assert_array_equal(cell_intervals(17, 3), [[0, 6], [6, 12], [12, 17]])

    def test_paired_zero_and_nonzero_order(self):
        x = np.linspace(-2, 3, 32)
        temporal = ordered_cell_summaries(x, 4).reshape(-1)
        np.testing.assert_allclose(paired_readout(x, 0, 4), temporal)
        paired = paired_readout(x, 0.5, 4)
        self.assertEqual(paired.size, 32)
        np.testing.assert_allclose(paired[:16], temporal)
        np.testing.assert_allclose(paired[16:], ordered_cell_summaries(dfrft(x, 0.5), 4).reshape(-1))

    def test_budget_chooses_common_cells_and_counts_actual_returns(self):
        rng = np.random.default_rng(1)
        for operands in (1, 2, 3):
            for alpha in (0, 0.5, 1, 1.25):
                for budget in (0, 3, 7, 8, 17, 64, 128):
                    q = choose_readout_cells(budget, operands, alpha, [32] * operands)
                    if q == 0:
                        self.assertLess(budget, readout_scalar_count(operands, alpha, 1))
                    else:
                        result = paired_readout(rng.normal(size=(operands, 32)), alpha, q)
                        self.assertEqual(result.size, readout_scalar_count(operands, alpha, q))
                        self.assertLessEqual(result.size, budget)
                        self.assertGreater(readout_scalar_count(operands, alpha, q + 1), budget)
        self.assertEqual(choose_readout_cells(128, 2, 0, 32), 16)
        self.assertEqual(choose_readout_cells(128, 2, 1, 32), 8)
        self.assertEqual(choose_readout_cells(128, 1, 0, 32, max_cells=8), 8)
        self.assertEqual(choose_readout_cells(1024, 2, 1, [16, 32]), 16)

    def test_localization_all_scales_order_and_weighted_energy(self):
        components = b3_wavelet(np.random.default_rng(5).normal(size=(2, 17)))
        names, intervals, energies = localization_energies(components, bins=8)
        self.assertEqual(names, ("A3", "D1", "D2", "D3"))
        self.assertEqual(energies.shape, (2, 4, 8))
        widths = intervals[:, 1] - intervals[:, 0]
        for index, scale in enumerate(names):
            np.testing.assert_allclose(np.sum(energies[:, index] * widths, axis=-1),
                                        np.sum(components[scale] ** 2, axis=-1), atol=1e-13)


class ValidationTests(unittest.TestCase):
    def test_reference_geometry(self):
        target = AnalysisConfiguration(1.0, 32, "D2", 0.5, 8, parent_length=128)
        reference = replace(target, parent_start=1000, parent_length=64)
        self.assertTrue(validate_reference_compatibility(target, reference))
        for field, value in (("sampling_interval", 2.0), ("local_length", 64),
                             ("scale", "D1"), ("order", 1.0), ("cells", 4),
                             ("boundary", "wrap"), ("levels", 2), ("filter_id", "other")):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    validate_reference_compatibility(target, replace(reference, **{field: value}))

    def test_invalid_input_rejected(self):
        with self.assertRaises(ValueError):
            b3_wavelet([1, np.nan])
        with self.assertRaises(ValueError):
            dfrft(np.arange(16), np.inf)
        with self.assertRaises(ValueError):
            ordered_cell_summaries(np.arange(4), 5)
        with self.assertRaises(ValueError):
            wavelet_raw_support(16, 0, 17, "D1")
        with self.assertRaises(ValueError):
            choose_readout_cells(128, 2, 0.5, [32])


if __name__ == "__main__":
    unittest.main()
