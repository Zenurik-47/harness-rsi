"""L3 cross-generation Harness evolution subsystem."""
from .freeze import (FROZEN_FILES, compute_freeze_manifest,
                     verify_freeze_manifest)
from .split import build_split_manifest
from .patch import (apply_patch_to_state, default_state, validate_patch)
from .proposer import build_failure_digest, propose_candidates
from .runner import decide_promotion, run_l3, score_episode

__all__ = [
    "FROZEN_FILES",
    "compute_freeze_manifest",
    "verify_freeze_manifest",
    "build_split_manifest",
    "apply_patch_to_state",
    "default_state",
    "validate_patch",
    "build_failure_digest",
    "propose_candidates",
    "decide_promotion",
    "run_l3",
    "score_episode",
]
