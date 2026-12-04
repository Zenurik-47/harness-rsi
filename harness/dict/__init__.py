"""Dictionary ingestion and retrieval (contract 2.4.2)."""
from .model import Variable, Dictionary, load_dictionary, save_dictionary
from .ingest import ingest_file, parse_seer_text, extract_text
from .normalize import apply_overrides, normalize_name
from .index import DictIndex, build_bundle

__all__ = [
    "Variable", "Dictionary", "load_dictionary", "save_dictionary",
    "ingest_file", "parse_seer_text", "extract_text",
    "apply_overrides", "normalize_name", "DictIndex", "build_bundle",
]
