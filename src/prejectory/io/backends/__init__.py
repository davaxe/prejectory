"""Writer backends used by the runtime.

Built-in backends:

- `pickle` writes one pickled `SceneRecord` per scene
- `packed` writes scene-contiguous part files with a NumPy index
- `null` executes the full pipeline but discards scene data
"""

from prejectory.io.backends.provider import build_writer_factory

__all__ = ["build_writer_factory"]
