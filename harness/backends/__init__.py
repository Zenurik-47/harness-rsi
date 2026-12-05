"""Generation backends: scripted (demo), HTTP (OpenAI-compatible), TTE (native), replay (episode)."""
from .base import Backend, BackendError
from .scripted import ScriptedBackend
from .http import HttpBackend
from .tte import TTEBackend
from .replay import ReplayBackend

__all__ = ["Backend", "BackendError", "ScriptedBackend", "HttpBackend", "TTEBackend", "ReplayBackend"]
