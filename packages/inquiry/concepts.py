"""Universal Scientific Concepts Registry for CHIMERA.

Links mathematical formulations across Physics, Chemistry, Biology, and Complex Systems.
"""

from typing import Dict
from packages.inquiry.models import ScientificConcept

UNIVERSAL_CONCEPTS: Dict[str, ScientificConcept] = {
    "negative_feedback": ScientificConcept(
        concept_id="negative_feedback",
        name="Negative Feedback & Damped Restitution",
        domain="Universal",
        description="A stabilizing regulatory mechanism where deviation from an equilibrium generates a counter-acting restoring force or rate.",
        exemplars=[
            "Harmonic Oscillator / Damped Spring (Physics)",
            "Le Chatelier principle & End-product inhibition (Chemistry)",
            "Homeostatic thermoregulation & Lotka-Volterra predator damping (Biology)"
        ],
        mathematical_signatures=[
            "d²x/dt² = -k*x - b*v",
            "d[S]/dt = -k*[S]",
            "dx/dt = r*x*(1 - x/K)"
        ]
    ),
    "conservation_symmetry": ScientificConcept(
        concept_id="conservation_symmetry",
        name="Conservation Law & Continuous Symmetry",
        domain="Universal",
        description="Quantities remaining invariant under continuous transformations (Noether's Theorem, mass balance, energy conservation).",
        exemplars=[
            "Total Energy & Linear Momentum (Physics)",
            "Stoichiometric Atomic Balance (Chemistry)",
            "Total Biomass in Closed Microcosm (Biology)"
        ],
        mathematical_signatures=[
            "dH/dt = 0",
            "sum(dC_i/dt) = 0",
            "div(J) + d rho/dt = 0"
        ]
    ),
    "autocatalysis_amplification": ScientificConcept(
        concept_id="autocatalysis_amplification",
        name="Autocatalytic Positive Feedback & Self-Amplification",
        domain="Universal",
        description="A process where a product acts as a catalyst for its own production, causing exponential growth or limit cycles.",
        exemplars=[
            "Chain reactions & Nuclear fission (Physics)",
            "Formose reaction & Belousov-Zhabotinsky oscillator (Chemistry)",
            "Exponential population growth & Gene regulatory cascades (Biology)"
        ],
        mathematical_signatures=[
            "dx/dt = k*x*y",
            "dx/dt = k*x²*y",
            "dx/dt = alpha*x"
        ]
    ),
    "phase_transition_bifurcation": ScientificConcept(
        concept_id="phase_transition_bifurcation",
        name="Phase Transition & Nonlinear Bifurcation",
        domain="Universal",
        description="Qualitative structural transformation in global system behavior triggered by a continuous shift in an order parameter.",
        exemplars=[
            "Liquid-Gas transition & Ferromagnetic Curie point (Physics)",
            "Chemical clock onset & Hopf bifurcation in Brusselator (Chemistry)",
            "Tipping points in ecology & Collective flocking transitions (Biology)"
        ],
        mathematical_signatures=[
            "dz/dt = (mu - mu_c)*z - |z|²*z",
            "d²x/dt² + (x² - 1)*dx/dt + x = 0"
        ]
    ),
    "scale_invariance_power_law": ScientificConcept(
        concept_id="scale_invariance_power_law",
        name="Scale Invariance & Power-Law Dynamics",
        domain="Universal",
        description="Self-similar behavior exhibiting no characteristic scale, characteristic of critical phenomena and fractal structures.",
        exemplars=[
            "Gravitational 1/r² force & Turbulence cascade (Physics)",
            "Fractal aggregation in colloid synthesis (Chemistry)",
            "Kleiber's 3/4 metabolic scaling law (Biology)"
        ],
        mathematical_signatures=[
            "f(lambda * x) = lambda^k * f(x)",
            "P(k) ~ k^(-gamma)"
        ]
    )
}
