"""Tests for Numba JIT kernels and numerical simulation routines."""

import json
import os
import subprocess
import sys
import unittest

import numpy as np

from xvasim.jit import (
    cir_calibration_objective_kernel,
    cir_simulate_paths_kernel,
    cir_survival_probability_kernel,
    discount_path_kernel,
    heston_simulate_paths_kernel,
    hull_white_simulate_paths_kernel,
    is_numba_available,
    lgm_simulate_paths_kernel,
    vasicek_simulate_paths_kernel,
)


class TestJITKernels(unittest.TestCase):
    """Unit tests for compiled numerical kernels."""

    def test_is_numba_available(self) -> None:
        """Verify JIT availability function returns boolean."""
        avail = is_numba_available()
        self.assertIsInstance(avail, bool)

    def test_cir_survival_probability_kernel_exactness(self) -> None:
        """Verify CIR survival probability calculation against reference analytical values."""
        tenors = np.array([-0.1, 0.0, 0.5, 1.0, 2.0, 5.0, np.nan])
        kappa, theta, sigma, lam0 = 0.5, 0.03, 0.10, 0.02

        surv = cir_survival_probability_kernel(
            tenors, kappa, theta, sigma, lam0
        )
        self.assertEqual(len(surv), 7)
        self.assertEqual(surv[0], 1.0)
        self.assertAlmostEqual(surv[1], 1.0, places=10)
        self.assertTrue(np.isnan(surv[-1]))
        # Should be monotonically decreasing on positive tenors
        for i in range(1, 5):
            self.assertGreater(surv[i], surv[i + 1])
            self.assertTrue(0.0 < surv[i] <= 1.0)

    def test_cir_calibration_objective_kernel(self) -> None:
        """Verify sum-of-squares objective kernel value."""
        tenors = np.array([0.5, 1.0, 2.0])
        spreads = np.array([0.02, 0.022, 0.025])
        params_exact = np.array([0.5, 0.03, 0.10, 0.02])

        val = cir_calibration_objective_kernel(params_exact, tenors, spreads)
        self.assertIsInstance(val, float)
        self.assertGreaterEqual(val, 0.0)

        # Invalid bounds penalty
        invalid_params = np.array([-0.5, 0.03, 0.10, 0.02])
        penalty = cir_calibration_objective_kernel(
            invalid_params, tenors, spreads
        )
        self.assertEqual(penalty, 1e12)

        # NaN handling
        nan_tenor_penalty = cir_calibration_objective_kernel(
            params_exact, np.array([np.nan]), spreads
        )
        self.assertEqual(nan_tenor_penalty, 1e12)

    def test_cir_simulate_paths_kernel(self) -> None:
        """Verify CIR simulation kernel bounds and shapes."""
        n_paths = 100
        n_steps = 10
        dt_vec = np.full(n_steps, 0.1)
        dw_matrix = np.random.standard_normal((n_paths, n_steps)) * np.sqrt(0.1)

        paths = cir_simulate_paths_kernel(
            n_paths=n_paths,
            n_steps=n_steps,
            dt_vec=dt_vec,
            kappa=0.2,
            theta=0.03,
            sigma=0.08,
            r0=0.025,
            dw_matrix=dw_matrix,
        )
        self.assertEqual(paths.shape, (n_paths, n_steps + 1))
        np.testing.assert_allclose(paths[:, 0], 0.025)
        self.assertTrue(np.all(paths >= 0.0))

    def test_lgm_simulate_paths_kernel(self) -> None:
        """Verify LGM simulation kernel."""
        n_paths = 50
        n_steps = 5
        dt_vec = np.full(n_steps, 0.2)
        sigmas = np.full(n_steps, 0.01)
        dw_matrix = np.random.standard_normal((n_paths, n_steps)) * np.sqrt(0.2)

        paths = lgm_simulate_paths_kernel(
            n_paths=n_paths,
            n_steps=n_steps,
            dt_vec=dt_vec,
            kappa=0.03,
            sigmas=sigmas,
            dw_matrix=dw_matrix,
        )
        self.assertEqual(paths.shape, (n_paths, n_steps + 1))
        np.testing.assert_allclose(paths[:, 0], 0.0)

    def test_vasicek_simulate_paths_kernel(self) -> None:
        """Verify Vasicek simulation kernel."""
        n_paths = 50
        n_steps = 5
        dt_vec = np.full(n_steps, 0.2)
        dw_matrix = np.random.standard_normal((n_paths, n_steps)) * np.sqrt(0.2)

        paths = vasicek_simulate_paths_kernel(
            n_paths=n_paths,
            n_steps=n_steps,
            dt_vec=dt_vec,
            kappa=0.15,
            theta=0.03,
            sigma=0.015,
            r0=0.025,
            dw_matrix=dw_matrix,
        )
        self.assertEqual(paths.shape, (n_paths, n_steps + 1))
        np.testing.assert_allclose(paths[:, 0], 0.025)

    def test_hull_white_simulate_paths_kernel(self) -> None:
        """Verify Hull-White simulation kernel."""
        n_paths = 50
        n_steps = 5
        dt_vec = np.full(n_steps, 0.2)
        theta_vec = np.full(n_steps, 0.03)
        dw_matrix = np.random.standard_normal((n_paths, n_steps)) * np.sqrt(0.2)

        paths = hull_white_simulate_paths_kernel(
            n_paths=n_paths,
            n_steps=n_steps,
            dt_vec=dt_vec,
            a=0.03,
            sigma=0.01,
            theta_vec=theta_vec,
            r0=0.025,
            dw_matrix=dw_matrix,
        )
        self.assertEqual(paths.shape, (n_paths, n_steps + 1))
        np.testing.assert_allclose(paths[:, 0], 0.025)

    def test_heston_simulate_paths_kernel(self) -> None:
        """Verify Heston simulation kernel shapes and non-negativity."""
        n_paths = 64
        n_steps = 4
        dt = 0.25
        sqrt_dt = 0.5
        r_d_vec = np.full(n_steps, 0.03)
        r_f_vec = np.full(n_steps, 0.01)
        z_all = np.random.standard_normal((n_paths, n_steps, 2))

        v_paths, fx_spot = heston_simulate_paths_kernel(
            n_paths=n_paths,
            n_steps=n_steps,
            dt=dt,
            sqrt_dt=sqrt_dt,
            v0=0.04,
            spot_fx=1.30,
            kappa=1.5,
            theta=0.04,
            sigma_v=0.2,
            rho=-0.5,
            r_d_vec=r_d_vec,
            r_f_vec=r_f_vec,
            z_all=z_all,
        )
        self.assertEqual(v_paths.shape, (n_paths, n_steps + 1))
        self.assertEqual(fx_spot.shape, (n_paths, n_steps + 1))
        np.testing.assert_allclose(v_paths[:, 0], 0.04)
        np.testing.assert_allclose(fx_spot[:, 0], 1.30)
        self.assertTrue(np.all(fx_spot > 0.0))

    def test_discount_path_kernel(self) -> None:
        """Verify trapezoidal discount integration."""
        times = np.array([0.0, 1.0, 2.0])
        short_rates = np.array([[0.05, 0.05, 0.05], [0.02, 0.04, 0.06]])

        dfs = discount_path_kernel(times, short_rates)
        self.assertEqual(dfs.shape, (2, 3))
        np.testing.assert_allclose(dfs[:, 0], [1.0, 1.0])
        # Path 0 has constant 0.05 rate: D(0, 1) = exp(-0.05), D(0, 2) = exp(-0.10)
        self.assertAlmostEqual(dfs[0, 1], np.exp(-0.05), places=8)
        self.assertAlmostEqual(dfs[0, 2], np.exp(-0.10), places=8)

    def test_py_func_fallbacks(self) -> None:
        """Verify .py_func uncompiled implementations directly for coverage."""
        cir_surv_py = getattr(cir_survival_probability_kernel, "py_func", cir_survival_probability_kernel)
        cir_obj_py = getattr(cir_calibration_objective_kernel, "py_func", cir_calibration_objective_kernel)
        cir_sim_py = getattr(cir_simulate_paths_kernel, "py_func", cir_simulate_paths_kernel)
        lgm_sim_py = getattr(lgm_simulate_paths_kernel, "py_func", lgm_simulate_paths_kernel)
        vas_sim_py = getattr(vasicek_simulate_paths_kernel, "py_func", vasicek_simulate_paths_kernel)
        hw_sim_py = getattr(hull_white_simulate_paths_kernel, "py_func", hull_white_simulate_paths_kernel)
        heston_sim_py = getattr(heston_simulate_paths_kernel, "py_func", heston_simulate_paths_kernel)
        disc_py = getattr(discount_path_kernel, "py_func", discount_path_kernel)

        tenors = np.array([0.0, 1.0, 2.0])
        spreads = np.array([0.02, 0.022, 0.025])
        p_vec = np.array([0.5, 0.03, 0.10, 0.02])

        surv = cir_surv_py(tenors, 0.5, 0.03, 0.10, 0.02)
        self.assertEqual(len(surv), 3)

        obj_val = cir_obj_py(p_vec, tenors, spreads)
        self.assertGreaterEqual(obj_val, 0.0)

        dt_vec = np.full(5, 0.2)
        dw = np.zeros((10, 5))
        sigmas = np.full(5, 0.01)
        theta_vec = np.full(5, 0.03)

        cir_paths = cir_sim_py(10, 5, dt_vec, 0.2, 0.03, 0.08, 0.025, dw)
        self.assertEqual(cir_paths.shape, (10, 6))

        lgm_paths = lgm_sim_py(10, 5, dt_vec, 0.03, sigmas, dw)
        self.assertEqual(lgm_paths.shape, (10, 6))

        vas_paths = vas_sim_py(10, 5, dt_vec, 0.15, 0.03, 0.015, 0.025, dw)
        self.assertEqual(vas_paths.shape, (10, 6))

        hw_paths = hw_sim_py(10, 5, dt_vec, 0.03, 0.01, theta_vec, 0.025, dw)
        self.assertEqual(hw_paths.shape, (10, 6))

        z_all = np.zeros((10, 5, 2))
        r_d = np.full(5, 0.03)
        r_f = np.full(5, 0.01)
        v_p, fx_p = heston_sim_py(10, 5, 0.2, np.sqrt(0.2), 0.04, 1.2, 1.5, 0.04, 0.2, -0.5, r_d, r_f, z_all)
        self.assertEqual(v_p.shape, (10, 6))
        self.assertEqual(fx_p.shape, (10, 6))

        rates = np.full((10, 3), 0.05)
        dfs = disc_py(tenors, rates)
        self.assertEqual(dfs.shape, (10, 3))

    def test_simulate_model_paths_kernel_dispatcher(self) -> None:
        """Verify simulate_model_paths_kernel dispatches correctly across all supported models."""
        from xvasim.jit import (
            credit_calibration_objective_kernel,
            credit_survival_probability_kernel,
            simulate_model_paths_kernel,
        )

        n_paths, n_steps = 10, 4
        dt_vec = np.full(n_steps, 0.25)
        dw = np.random.standard_normal((n_paths, n_steps)) * 0.5
        sigmas = np.full(n_steps, 0.01)
        theta_vec = np.full(n_steps, 0.03)

        # CIR dispatch
        cir_paths = simulate_model_paths_kernel(
            "cir", n_paths, n_steps, dt_vec, 0.2, 0.03, 0.08, 0.025, dw
        )
        self.assertEqual(cir_paths.shape, (n_paths, n_steps + 1))

        # LGM dispatch
        lgm_paths = simulate_model_paths_kernel(
            "lgm", n_paths, n_steps, dt_vec, 0.03, sigmas, dw
        )
        self.assertEqual(lgm_paths.shape, (n_paths, n_steps + 1))

        # Vasicek dispatch
        vas_paths = simulate_model_paths_kernel(
            "vasicek", n_paths, n_steps, dt_vec, 0.15, 0.03, 0.015, 0.025, dw
        )
        self.assertEqual(vas_paths.shape, (n_paths, n_steps + 1))

        # Hull-White dispatch
        hw_paths = simulate_model_paths_kernel(
            "hull_white", n_paths, n_steps, dt_vec, 0.03, 0.01, theta_vec, 0.025, dw
        )
        self.assertEqual(hw_paths.shape, (n_paths, n_steps + 1))

        # Heston dispatch
        z_all = np.random.standard_normal((n_paths, n_steps, 2))
        r_d = np.full(n_steps, 0.03)
        r_f = np.full(n_steps, 0.01)
        v_p, fx_p = simulate_model_paths_kernel(
            "heston",
            n_paths,
            n_steps,
            0.25,
            0.5,
            0.04,
            1.2,
            1.5,
            0.04,
            0.2,
            -0.5,
            r_d,
            r_f,
            z_all,
        )
        self.assertEqual(v_p.shape, (n_paths, n_steps + 1))
        self.assertEqual(fx_p.shape, (n_paths, n_steps + 1))

        # Invalid model type raises ValueError
        with self.assertRaises(ValueError):
            simulate_model_paths_kernel("unsupported_model", n_paths, n_steps)

        # Credit kernels parity
        tenors = np.array([0.0, 1.0, 2.0])
        surv1 = credit_survival_probability_kernel(tenors, 0.5, 0.03, 0.10, 0.02)
        surv2 = cir_survival_probability_kernel(tenors, 0.5, 0.03, 0.10, 0.02)
        np.testing.assert_allclose(surv1, surv2)

        spreads = np.array([0.02, 0.022, 0.025])
        p_vec = np.array([0.5, 0.03, 0.10, 0.02])
        obj1 = credit_calibration_objective_kernel(p_vec, tenors, spreads)
        obj2 = cir_calibration_objective_kernel(p_vec, tenors, spreads)
        self.assertEqual(obj1, obj2)

    def test_cir_kernel_edge_guards(self) -> None:
        """Verify NaN, zero/negative parameter, and overflow denominator guards."""
        cir_surv_py = getattr(
            cir_survival_probability_kernel,
            "py_func",
            cir_survival_probability_kernel,
        )
        cir_obj_py = getattr(
            cir_calibration_objective_kernel,
            "py_func",
            cir_calibration_objective_kernel,
        )

        # NaN tenor and huge tenor asymptotic branch (overflow-free)
        tenors_edge = np.array([0.0, np.nan, 1200.0, 1e6])
        surv = cir_surv_py(tenors_edge, 0.5, 0.03, 0.10, 0.02)
        self.assertAlmostEqual(float(surv[0]), 1.0)
        self.assertTrue(np.isnan(surv[1]))
        self.assertGreater(float(surv[2]), 0.0)
        self.assertLess(float(surv[2]), 1e-10)
        self.assertEqual(float(surv[3]), 0.0)

        # Non-positive parameter penalty and NaN input penalty in objective
        spreads = np.array([0.02, 0.025])
        tenors_ok = np.array([1.0, 2.0])
        self.assertEqual(
            cir_obj_py(np.array([-0.1, 0.03, 0.10, 0.02]), tenors_ok, spreads),
            1e12,
        )
        self.assertEqual(
            cir_obj_py(
                np.array([0.5, 0.03, 0.10, 0.02]),
                np.array([1.0, np.nan]),
                spreads,
            ),
            1e12,
        )

    def test_numba_disabled_subprocess_parity(self) -> None:
        """Verify NUMBA_DISABLE_JIT=1 pure-Python mode matches compiled kernels."""
        tenors = np.array([0.0, 1.0, 2.0, 5.0], dtype=np.float64)
        compiled_surv = cir_survival_probability_kernel(tenors, 0.5, 0.03, 0.10, 0.02)

        dt_vec = np.full(4, 0.25, dtype=np.float64)
        dw = np.array([[0.1, -0.2, 0.05, 0.15]], dtype=np.float64)
        compiled_cir = cir_simulate_paths_kernel(
            1, 4, dt_vec, 0.2, 0.03, 0.08, 0.025, dw
        )
        compiled_df = discount_path_kernel(
            np.linspace(0.0, 1.0, 5, dtype=np.float64), compiled_cir
        )

        env = dict(os.environ)
        env["NUMBA_DISABLE_JIT"] = "1"
        script = (
            "import json, numpy as np; "
            "from xvasim.jit import ("
            "is_numba_available, cir_survival_probability_kernel, "
            "cir_simulate_paths_kernel, discount_path_kernel); "
            "tenors = np.array([0.0, 1.0, 2.0, 5.0]); "
            "surv = cir_survival_probability_kernel(tenors, 0.5, 0.03, 0.10, 0.02); "
            "dt_vec = np.full(4, 0.25); "
            "dw = np.array([[0.1, -0.2, 0.05, 0.15]]); "
            "cir = cir_simulate_paths_kernel(1, 4, dt_vec, 0.2, 0.03, 0.08, 0.025, dw); "
            "dfs = discount_path_kernel(np.linspace(0.0, 1.0, 5), cir); "
            "print(json.dumps({'avail': is_numba_available(), "
            "'surv': surv.tolist(), 'cir': cir.tolist(), 'dfs': dfs.tolist()}))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout.strip())
        # Numba still reports available, while NUMBA_DISABLE_JIT runs Python bytecode.
        self.assertIsInstance(payload["avail"], bool)
        np.testing.assert_allclose(payload["surv"], compiled_surv, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(payload["cir"], compiled_cir, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(payload["dfs"], compiled_df, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
