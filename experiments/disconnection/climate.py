"""Radiative equilibrium, imposed irradiance and the four growth rules."""

from pathlib import Path

N, KILL, MU = 8000, 800, 0.008
S, SIG, TARGET, K, Q, L0 = 917.0, 5.67e-8, 295.5, 0.003265, 20.0, 1.26
GRAY = 1.0 - TARGET**4 * SIG / (S * L0)
P = {"slow": 1000, "fast": 40}
LIGHTS = ("constant", "down", "up", "slow", "fast")
NSEED = 16
RAMP = 4000
PRE = 1000
HERE = Path(__file__).resolve().parent


def T(A, L):
    return (S * L * (1.0 - A) / SIG) ** 0.25


def sense(rule, A, a, L, temp):
    if rule == "model":
        return temp + Q * (A - a)
    if rule == "linked":
        return temp + Q * (GRAY - a)
    if rule == "gray":
        return T(GRAY, L) + Q * (GRAY - a)
    if rule == "own":
        return T(a, L)
    raise ValueError(rule)
