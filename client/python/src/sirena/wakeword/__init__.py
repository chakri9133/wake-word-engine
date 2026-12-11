"""sirena-wakeword: run wake word models (training: `sirena.wakeword_train`)."""

from importlib.metadata import PackageNotFoundError, version

from .listener import Detection, WakeWordListener
from .model import WakeWordModel

try:
    __version__ = version("sirena-wakeword")
except PackageNotFoundError:
    __version__ = "2.1.0"

__all__ = ["Detection", "WakeWordListener", "WakeWordModel", "__version__"]
