"""prewatch: open-source video QC. Watch your video before your audience does."""

__version__ = "0.1.0.dev0"

from .findings import Finding, Report  # noqa: F401
from .run import check  # noqa: F401
