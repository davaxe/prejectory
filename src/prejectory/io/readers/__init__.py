"""Framework-neutral readers for persisted dataset outputs.

All readers in this package share the same output contract: they yield
[`SceneRecord`][prejectory.io.SceneRecord] instances, which are
storage-agnostic in-memory representations of scene records.

## Import guide

``python
from prejectory.io.readers import DatasetReader
from prejectory.io.readers import PackedReader, PickleReader
``

## Related modules

- [`prejectory.io`][] for storage contracts and export configuration
- [`prejectory.io.adapters`][] for optional adapter layers built on top of
  readers
"""

from prejectory.io.base import DatasetReader
from prejectory.io.readers.packed import PackedReader
from prejectory.io.readers.pickle import PickleReader

__all__ = ["DatasetReader", "PackedReader", "PickleReader"]
