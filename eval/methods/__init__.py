"""Method plugins; importing this package registers them.

Every subpackage of ``eval/methods/`` is imported, so adding a method only needs a new directory
whose ``__init__.py`` defines the method and calls ``register_method`` (see ``kent/``).
"""

from __future__ import annotations

import importlib
import pkgutil

__all__ = sorted(m.name for m in pkgutil.iter_modules(__path__) if m.ispkg)

for _name in __all__:
    importlib.import_module(f"{__name__}.{_name}")
