"""Classic cart-pole (Barto, Sutton & Anderson 1983), pure Python. The CPU stand-in
environment for Isaac Lab: small enough to train in seconds, real enough that the
policy has to learn."""
from __future__ import annotations

import math
import random

MAX_STEPS = 500
_G, _MC, _MP, _L, _F, _DT = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02


def act(weights: list[float], state: tuple[float, float, float, float]) -> int:
    return 1 if sum(w * s for w, s in zip(weights, state)) > 0 else 0


def episode(weights: list[float], seed: int) -> int:
    """Steps survived (reward) for one episode; MAX_STEPS means balanced to the end."""
    rng = random.Random(seed)
    x, x_dot, theta, theta_dot = (rng.uniform(-0.05, 0.05) for _ in range(4))
    for step in range(MAX_STEPS):
        force = _F if act(weights, (x, x_dot, theta, theta_dot)) else -_F
        cos, sin = math.cos(theta), math.sin(theta)
        temp = (force + _MP * _L * theta_dot ** 2 * sin) / (_MC + _MP)
        theta_acc = (_G * sin - cos * temp) / (_L * (4.0 / 3.0 - _MP * cos ** 2 / (_MC + _MP)))
        x_acc = temp - _MP * _L * theta_acc * cos / (_MC + _MP)
        x, x_dot = x + _DT * x_dot, x_dot + _DT * x_acc
        theta, theta_dot = theta + _DT * theta_dot, theta_dot + _DT * theta_acc
        if abs(x) > 2.4 or abs(theta) > 12 * math.pi / 180:
            return step + 1
    return MAX_STEPS
