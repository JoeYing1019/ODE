import functools
import logging
import os
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_PATCH_MARKER = "_rllm_none_step_resume_patch_applied"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _prepend_sys_path(entry: Path) -> None:
    entry_str = str(entry)
    if not entry_str:
        return
    if entry_str in sys.path:
        sys.path.remove(entry_str)
    sys.path.insert(0, entry_str)


def _prepend_pythonpath_env(entry: Path) -> None:
    entry_str = str(entry)
    if not entry_str:
        return
    existing = os.environ.get("PYTHONPATH", "")
    parts = [part for part in existing.split(os.pathsep) if part]
    parts = [part for part in parts if part != entry_str]
    os.environ["PYTHONPATH"] = os.pathsep.join([entry_str, *parts])


def prepend_repo_paths() -> dict[str, str]:
    repo_root = _repo_root()
    paths = {
        "repo_root": str(repo_root),
        "rllm_root": str(repo_root / "rllm"),
        "verl_root": str(repo_root / "rllm" / "verl"),
        "megatron_root": str(repo_root / "Megatron-LM"),
        "mbridge_root": str(repo_root / "mbridge"),
    }
    for key in ["mbridge_root", "repo_root", "rllm_root", "verl_root", "megatron_root"]:
        path = Path(paths[key])
        if path.exists():
            _prepend_sys_path(path)
            _prepend_pythonpath_env(path)
    return paths


def sanitize_distrib_optimizer_state_dict(state_dict: Any) -> Any:
    if not isinstance(state_dict, dict):
        return state_dict

    def _sanitize_param_groups(container: Any) -> None:
        if not isinstance(container, dict):
            return
        param_groups = container.get("param_groups")
        if not isinstance(param_groups, list):
            return
        for param_group in param_groups:
            if isinstance(param_group, dict) and param_group.get("step", "__missing__") is None:
                param_group.pop("step", None)

    _sanitize_param_groups(state_dict)
    _sanitize_param_groups(state_dict.get("optimizer"))
    return state_dict


def patch_distributed_optimizer_module(distrib_optimizer_module: Any) -> str:
    dist_opt_cls = distrib_optimizer_module.DistributedOptimizer
    if getattr(dist_opt_cls, _PATCH_MARKER, False):
        return distrib_optimizer_module.__file__

    original_state_dict = dist_opt_cls.state_dict
    original_load_state_dict = dist_opt_cls.load_state_dict

    @functools.wraps(original_state_dict)
    def patched_state_dict(self, *args, **kwargs):
        state_dict = original_state_dict(self, *args, **kwargs)
        return sanitize_distrib_optimizer_state_dict(state_dict)

    @functools.wraps(original_load_state_dict)
    def patched_load_state_dict(self, state_dict, *args, **kwargs):
        sanitize_distrib_optimizer_state_dict(state_dict)
        return original_load_state_dict(self, state_dict, *args, **kwargs)

    dist_opt_cls.state_dict = patched_state_dict
    dist_opt_cls.load_state_dict = patched_load_state_dict
    setattr(dist_opt_cls, _PATCH_MARKER, True)

    logger.warning(
        "Applied Megatron DistributedOptimizer resume patch from %s",
        distrib_optimizer_module.__file__,
    )
    print(
        "[rllm.patch] Applied Megatron DistributedOptimizer resume patch from "
        f"{distrib_optimizer_module.__file__}"
    )
    return distrib_optimizer_module.__file__


def apply_megatron_distributed_optimizer_patch() -> str:
    prepend_repo_paths()

    import megatron.core.optimizer.distrib_optimizer as distrib_optimizer_module

    return patch_distributed_optimizer_module(distrib_optimizer_module)
