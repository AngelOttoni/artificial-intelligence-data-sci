"""Check every parameter independently of the learning curve."""

import unittest

import numpy as np

from src.mlp import derivative, forward, gradients, initialize, sigmoid, train


class NetworkTests(unittest.TestCase):
    def test_activation(self):
        with np.errstate(over='raise'):
            values = sigmoid(np.array([-1000., 0., 1000.]))
        np.testing.assert_equal(values, [0., .5, 1.])
        np.testing.assert_equal(derivative(values), [0., .25, 0.])

    def test_forward(self):
        p = initialize(42)
        self.assertEqual([a.shape for a in p.values()],
                         [(3, 10), (1, 10), (10, 1), (1, 1)])
        for a in p.values():
            a.fill(0)
        p['w2'].fill(.2)
        hidden, output = forward(np.ones((2, 3)), p)
        np.testing.assert_allclose(hidden, .5)
        np.testing.assert_allclose(output, 1 / (1 + np.exp(-1)))

    def test_all_gradients(self):
        p = initialize(42)
        x, target = np.array([[.2, .7, .4]]), np.array([[.8]])
        grad = gradients(x, target, p)
        step = 1e-5

        def loss():
            return .5 * (forward(x, p)[1].item() - target.item()) ** 2

        for key, array in p.items():
            numeric = np.empty_like(array)
            for index in np.ndindex(array.shape):
                original = array[index]
                array[index] = original + step
                upper = loss()
                array[index] = original - step
                numeric[index] = (upper - loss()) / (2 * step)
                array[index] = original
            np.testing.assert_allclose(grad[key], numeric, rtol=1e-6, atol=1e-9)

    def test_update_and_strict_threshold(self):
        data = np.array([[.2, .7, .4, .8]])
        p = initialize(42)
        grad = gradients(data[:, :3], data[:, 3:], p)
        updated, history, _ = train(data, 42, .01, 1., 2)
        self.assertEqual(len(history), 2)
        for key in p:
            np.testing.assert_allclose(updated[key], p[key] - .01 * grad[key])
        self.assertEqual(train(data, 42, .01, history[-1], 1)[2],
                         'max_epochs_reached')
