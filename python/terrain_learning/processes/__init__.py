"""Natural Process Learning (NPL): deterministic, budget-recording synthetic
landscape evolution simulations used to generate process-conditioned data."""
from .npl import (  # noqa: F401
    DEFAULT_PROCESS_CONFIG, ProcessSequence,
    generate_process_dataset, simulate_coastal_evolution,
    simulate_karst_dissolution, simulate_landscape_evolution,
    simulate_volcanic_cone, tectonic_uplift_field,
)
