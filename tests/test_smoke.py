"""Smoke tests for the stage-2 synthetic experiments (fast; run with `pytest -q`)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments", "stage2_identifiability"))

from stage2_identifiability import (build_lattice, true_conductances, make_sources,  # noqa: E402
                                    forward, build_M, null_dim)


def _setup(N=10, J=5, seed=0):
    L = build_lattice(N)
    c, crosses = true_conductances(L)
    rng = np.random.default_rng(seed)
    kappa = np.exp(rng.uniform(np.log(5), np.log(200), size=J))
    S = make_sources(L, J, rng)
    W = forward(L, c, kappa, np.ones(J), S)
    return L, c, crosses, kappa, S, W


def test_true_parameters_solve_linear_system():
    L, c, _, kappa, S, W = _setup()
    M = build_M(L, W, S)
    theta = np.concatenate([c, kappa, np.ones(len(kappa))])
    rel = np.linalg.norm(M @ theta) / np.linalg.norm(abs(M) @ abs(theta))
    assert rel < 1e-10


def test_single_ligand_is_not_identifiable():
    L, c, _, kappa, S, W = _setup(J=1)
    nd, _, _ = null_dim(build_M(L, W, S))
    assert nd > 1


def test_enough_ligands_give_one_dim_null_space():
    # counting bound: nJ >= E + 2J - 1 ; N=10 -> n=100, E=342 -> J >= 3.5 ; use J=5
    L, c, _, kappa, S, W = _setup(N=10, J=5)
    nd, _, _ = null_dim(build_M(L, W, S))
    assert nd == 1
