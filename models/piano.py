"""PIANO -- Path-Integral Adaptive Neural ODE.

Canonical import surface for the method. PIANO instantiates the vector-field
template f_theta(H, t) = gamma (.) sigma(M_theta(H, t) H W) with

    * a state-adaptive path-integral operator
          M_theta(H, t) = sum_{k=0}^L alpha_k(H, t) Atilde^k
      whose per-hop weights alpha(H, t) = softmax(MLP[pool(H) || tau(t)]) live on
      the simplex and are re-predicted at every solver step;
    * a linear-in-edges Horner evaluation (O(L|E|d) per call); and
    * a differentiable subgraph-centrality gate gamma.

This module simply re-exports the implementation that lives in
``models.adapigode`` / ``models.adapigode_particles`` under the PIANO name.
"""

from .adapigode import (
    PIANO,
    PIANOGraph,
    PIANOVectorField,
    create_piano_graph_model,
    create_piano_model,
)
from .adapigode_particles import (
    PIANOParticles,
    PIANOParticleVectorField,
    create_piano_particles_model,
)
from .operators import (
    CentralityGate,
    PathIntegralOperator,
    StateAdaptiveAttention,
    precompute_diag_powers,
)

__all__ = [
    "PIANO",
    "PIANOGraph",
    "PIANOParticles",
    "PIANOVectorField",
    "PIANOParticleVectorField",
    "create_piano_model",
    "create_piano_graph_model",
    "create_piano_particles_model",
    "PathIntegralOperator",
    "StateAdaptiveAttention",
    "CentralityGate",
    "precompute_diag_powers",
]
