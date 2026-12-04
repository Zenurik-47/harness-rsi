"""Generation backends: scripted (demo), HTTP (real model), replay (episode)."""
from .base import Backend, BackendError
from .scripted import ScriptedBackend
from .http import HttpBackend
from .replay import ReplayBackend

__all__ = ["Backend", "BackendError", "ScriptedBackend", "HttpBackend", "ReplayBackend"]
