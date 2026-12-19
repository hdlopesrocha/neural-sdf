"""Terrain SDF Learning research package.

The package learns compact signed-distance representations of real-world
terrain: dataset management, ground-truth generation, neural implicit SDFs,
a typed symbolic SDF grammar with primitive discovery, a hybrid evolutionary
engine, active learning, topology evaluation, neural octree / LoD hierarchies
and portable model export for the native C++20/Vulkan runtime.
"""

__version__ = "0.1.0"

from .config import ProjectPaths, load_config  # noqa: F401

__all__ = ["ProjectPaths", "load_config", "__version__"]
