"""Online backpropagation for a 3–10–1 logistic network."""

import numpy as np

Parameters = dict[str, np.ndarray]
SHAPES = {'w1': (3, 10), 'b1': (1, 10), 'w2': (10, 1), 'b2': (1, 1)}


def initialize(seed: int) -> Parameters:
    """Draw all weights and biases from an independent PCG64 stream."""
    rng = np.random.Generator(np.random.PCG64(seed))
    return {key: rng.uniform(-0.5, 0.5, shape) for key, shape in SHAPES.items()}


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Evaluate the logistic function without exponential overflow."""
    return np.exp(-np.logaddexp(0.0, -z))


def derivative(output: np.ndarray) -> np.ndarray:
    """Compute the logistic derivative from its activation."""
    return output * (1 - output)


def forward(x: np.ndarray, p: Parameters) -> tuple[np.ndarray, np.ndarray]:
    """Return hidden and output activations for row-wise inputs."""
    hidden = sigmoid(x @ p['w1'] + p['b1'])
    return hidden, sigmoid(hidden @ p['w2'] + p['b2'])


def gradients(x: np.ndarray, target: np.ndarray, p: Parameters) -> Parameters:
    """Differentiate half squared error for one row before any updates."""
    hidden, output = forward(x, p)
    delta2 = (target - output) * derivative(output)
    delta1 = (delta2 @ p['w2'].T) * derivative(hidden)
    return {'w1': -x.T @ delta1, 'b1': -delta1,
            'w2': -hidden.T @ delta2, 'b2': -delta2}


def train(data: np.ndarray, seed: int, learning_rate: float,
          epsilon: float, max_epochs: int) -> tuple[Parameters, list, str]:
    """Record the initial cost and each completed epoch at fixed weights."""
    x, target = data[:, :3], data[:, 3:]
    params = initialize(seed)

    def cost() -> float:
        value = float(np.mean((target - forward(x, params)[1]) ** 2) / 2)
        if not np.isfinite(value):
            raise FloatingPointError("Non-finite training cost")
        return value

    history = [cost()]
    for _ in range(max_epochs):
        for i in range(len(data)):
            grad = gradients(x[i:i + 1], target[i:i + 1], params)
            for key in params:
                params[key] -= learning_rate * grad[key]
        history.append(cost())
        if history[-1] < epsilon:
            return params, history, 'target_reached'
    return params, history, 'max_epochs_reached'
