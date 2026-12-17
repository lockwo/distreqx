"""Tests for `_lognormal.py`."""

from unittest import TestCase

import jax
import jax.numpy as jnp
import numpy as np
from parameterized import parameterized  # type: ignore

from distreqx.distributions import LogNormal


class LogNormalTest(TestCase):
    @parameterized.expand(
        [
            ("1d std normal params", (jnp.array(0), jnp.array(1))),
            ("2d std normal params", (jnp.zeros(2), jnp.ones(2))),
            ("rank 2 std normal params", (jnp.zeros((3, 2)), jnp.ones((3, 2)))),
        ]
    )
    def test_event_shape(self, name, distr_params):
        loc, scale = distr_params
        self.assertEqual(loc.shape, LogNormal(loc, scale).event_shape)

    @parameterized.expand(
        [
            ("1d std normal params", (jnp.array(0.0), jnp.array(1.0))),
            ("2d std normal params", (jnp.zeros(2), jnp.ones(2))),
            ("rank 2 std normal params", (jnp.zeros((3, 2)), jnp.ones((3, 2)))),
        ]
    )
    def test_sample_shape(self, name, distr_params):
        key = jax.random.key(0)
        self.assertEqual(
            distr_params[0].shape,
            LogNormal(distr_params[0], distr_params[1]).sample(key).shape,
        )

    @parameterized.expand(
        [
            ("scalar_loc", 0, jnp.ones(3), (3,)),
            ("scalar_scale", jnp.zeros(3), 1, (3,)),
            ("broadcast_axes", jnp.zeros((2, 1)), jnp.ones((1, 3)), (2, 3)),
            ("broadcast_ranks", jnp.zeros((2, 1)), jnp.ones(3), (2, 3)),
        ]
    )
    def test_broadcast_parameters(self, name, loc, scale, shape):
        key = jax.random.key(0)
        dist = LogNormal(loc, scale)
        expanded = LogNormal(
            jnp.broadcast_to(loc, shape), jnp.broadcast_to(scale, shape)
        )
        sample, log_prob = dist.sample_and_log_prob(key)

        self.assertEqual(dist.event_shape, shape)
        np.testing.assert_array_equal(dist.sample(key), expanded.sample(key))
        np.testing.assert_array_equal(sample, expanded.sample(key))
        np.testing.assert_allclose(log_prob, expanded.log_prob(sample), rtol=1e-6)
        np.testing.assert_array_equal(dist.median(), expanded.median())

    @parameterized.expand(
        [
            ("1d std normal params", (jnp.array(0), jnp.array(1))),
            ("2d std normal params", (jnp.zeros(2), jnp.ones(2))),
            ("rank 2 std normal params", (jnp.zeros((3, 2)), jnp.ones((3, 2)))),
        ]
    )
    @jax.numpy_rank_promotion("raise")
    def test_sample_and_log_prob(self, name, distr_params):
        distr_params = (
            jnp.asarray(distr_params[0], dtype=jnp.float32),
            jnp.asarray(distr_params[1], dtype=jnp.float32),
        )
        key = jax.random.key(0)
        dist = LogNormal(distr_params[0], distr_params[1])
        result = dist.sample_and_log_prob(key)
        self.assertEqual(
            distr_params[0].shape,
            result[0].shape,
        )
        self.assertEqual(
            distr_params[0].shape,
            result[1].shape,
        )

    @parameterized.expand(
        [
            ("1d std normal params", (jnp.array(0), jnp.array(1))),
            ("2d std normal params", (jnp.zeros(2), jnp.ones(2))),
            ("rank 2 std normal params", (jnp.zeros((3, 2)), jnp.ones((3, 2)))),
        ]
    )
    def test_method_with_input(self, name, distr_params):
        distr_params = (
            jnp.asarray(distr_params[0], dtype=jnp.float32),
            jnp.asarray(distr_params[1], dtype=jnp.float32),
        )
        # LogNormal domain is x > 0, so we use exp(loc) to ensure positive test values
        value = jnp.exp(jnp.asarray(distr_params[0], dtype=jnp.float32))
        dist = LogNormal(distr_params[0], distr_params[1])
        for method in [
            "log_prob",
            "prob",
            "cdf",
            "log_cdf",
            "survival_function",
            "log_survival_function",
        ]:
            with self.subTest(method):
                result = getattr(dist, method)(value)
                self.assertEqual(value.shape, result.shape)

    @parameterized.expand(
        [
            ("entropy", (0.0, 1.0), "entropy"),
            ("mean", (0, 1), "mean"),
            ("mean from 1d params", ([-1, 1], [1, 2]), "mean"),
            ("variance", (0, 1), "variance"),
            ("variance from np params", (np.ones(2), np.ones(2)), "variance"),
            ("stddev", (0, 1), "stddev"),
            ("stddev from rank 2 params", (np.ones((2, 3)), np.ones((2, 3))), "stddev"),
            ("mode", (0, 1), "mode"),
        ]
    )
    def test_method(self, name, distr_params, function_string):
        distr_params = (
            jnp.asarray(distr_params[0], dtype=jnp.float32),
            jnp.asarray(distr_params[1], dtype=jnp.float32),
        )
        dist = LogNormal(distr_params[0], distr_params[1])
        result = getattr(dist, function_string)()
        self.assertEqual(distr_params[0].shape, result.shape)

    @parameterized.expand(
        [
            ("no broadcast", ([0.0, 1.0, -0.5], [0.5, 1.0, 1.5])),
        ]
    )
    def test_median(self, name, distr_params):
        distr_params = (
            jnp.asarray(distr_params[0], dtype=jnp.float32),
            jnp.asarray(distr_params[1], dtype=jnp.float32),
        )
        dist = LogNormal(distr_params[0], distr_params[1])
        # Median of LogNormal is exp(loc)
        expected_median = jnp.exp(distr_params[0])
        np.testing.assert_allclose(dist.median(), expected_median, rtol=1e-3)

    @parameterized.expand(
        [
            ("kl", "kl_divergence"),
            ("cross-ent", "cross_entropy"),
        ]
    )
    def test_with_two_distributions(self, name, function_string):
        dist1_kwargs = {
            "loc": jnp.array(np.random.randn(3, 2)),
            "scale": jnp.asarray([[0.8, 0.2], [0.1, 1.2], [1.4, 3.1]]),
        }
        dist2_kwargs = {
            "loc": jnp.array(np.random.randn(3, 2)),
            "scale": jnp.array(0.1 + np.random.rand(3, 2)),
        }
        dist1 = LogNormal(**dist1_kwargs)
        dist2 = LogNormal(**dist2_kwargs)

        result = getattr(dist1, function_string)(dist2)
        self.assertEqual(dist1_kwargs["loc"].shape, result.shape)
        result = getattr(dist1, function_string)(dist1)
        self.assertEqual(dist1_kwargs["loc"].shape, result.shape)
        if name == "kl":
            np.testing.assert_allclose(
                jnp.zeros_like(dist1_kwargs["loc"]), result, atol=1e-6
            )
        elif name == "cross-ent":
            np.testing.assert_allclose(dist1.entropy(), result, rtol=1e-5)

    @parameterized.expand(
        [
            ("1d std normal params", (jnp.array(0.0), jnp.array(1.0))),
            ("2d std normal params", (jnp.zeros(2), jnp.ones(2))),
            ("rank 2 std normal params", (jnp.zeros((3, 2)), jnp.ones((3, 2)))),
        ]
    )
    def test_icdf_shape(self, name, distr_params):
        distr_params = (
            jnp.asarray(distr_params[0], dtype=jnp.float32),
            jnp.asarray(distr_params[1], dtype=jnp.float32),
        )
        value = 0.5 * jnp.ones_like(distr_params[0])
        dist = LogNormal(distr_params[0], distr_params[1])
        result = dist.icdf(value)
        self.assertEqual(value.shape, result.shape)

    def test_icdf_values(self):
        loc = jnp.array([0.0, 1.0, -0.5])
        scale = jnp.array([1.0, 2.0, 0.5])
        dist = LogNormal(loc, scale)

        # icdf(cdf(x)) should be x. For LogNormal, x must be strictly positive.
        x = jnp.array([0.5, 1.0, 0.8])
        np.testing.assert_allclose(dist.icdf(dist.cdf(x)), x, rtol=1e-5)

        # cdf(icdf(u)) should be u
        u = jnp.array([0.1, 0.5, 0.9])
        np.testing.assert_allclose(dist.cdf(dist.icdf(u)), u, rtol=1e-5)

    def test_vmap_inputs(self):
        def log_prob_sum(dist, x):
            return dist.log_prob(x).sum()

        dist = LogNormal(jnp.arange(3 * 4 * 5).reshape((3, 4, 5)), jnp.ones((3, 4, 5)))
        # For LogNormal, inputs must be strictly positive
        x = jnp.ones((3, 4, 5))

        with self.subTest("no vmap"):
            actual = log_prob_sum(dist, x)
            expected = dist.log_prob(x).sum()
            np.testing.assert_allclose(actual, expected)

        with self.subTest("axis=0"):
            actual = jax.vmap(log_prob_sum, in_axes=0)(dist, x)
            expected = dist.log_prob(x).sum(axis=(1, 2))
            np.testing.assert_allclose(actual, expected)

        with self.subTest("axis=1"):
            actual = jax.vmap(log_prob_sum, in_axes=1)(dist, x)
            expected = dist.log_prob(x).sum(axis=(0, 2))
            np.testing.assert_allclose(actual, expected)

    def test_vmap_outputs(self):
        def summed_dist(loc, scale):
            return LogNormal(loc.sum(keepdims=True), scale.sum(keepdims=True))

        loc = jnp.arange((3 * 4 * 5), dtype=jnp.float32).reshape((3, 4, 5))
        scale = jnp.ones((3, 4, 5), dtype=jnp.float32)

        actual = jax.vmap(summed_dist)(loc, scale)
        expected = LogNormal(
            loc.sum(axis=(1, 2), keepdims=True), scale.sum(axis=(1, 2), keepdims=True)
        )

        np.testing.assert_equal(actual.event_shape, expected.event_shape)

        x = jnp.array([[[1.0]], [[2.0]], [[3.0]]])
        np.testing.assert_allclose(actual.log_prob(x), expected.log_prob(x), rtol=1e-6)
