"""PolicyPilot: cited, date-aware policy assistant for Harborline Bank disputes teams."""

from importlib.metadata import version

# Single source of truth is pyproject.toml, read from the installed project metadata.
__version__ = version("policypilot-project")

__all__ = ["__version__"]
