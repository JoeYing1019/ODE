import os
from pathlib import Path

PPO_RAY_RUNTIME_ENV = {
    "env_vars": {
        "TOKENIZERS_PARALLELISM": "true",
        "NCCL_DEBUG": "WARN",
        "VLLM_LOGGING_LEVEL": "WARN",
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "true",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "VLLM_USE_V1": "1",
        # To prevent hanging or crash during synchronization of weights between actor and rollout
        # in disaggregated mode. See:
        # https://docs.vllm.ai/en/latest/usage/troubleshooting.html?h=nccl_cumem_enable#known-issues
        # https://github.com/vllm-project/vllm/blob/c6b0a7d3ba03ca414be1174e9bd86a97191b7090/vllm/worker/worker_base.py#L445
        "NCCL_CUMEM_ENABLE": "0",
    },
}

FORWARD_PREFIXES = [
    "RLLM_",
    "VLLM_",
    "SGL_",
    "SGLANG_",
    "HF_",
    "TOKENIZERS_",
    "DATASETS_",
    "TORCH_",
    "PYTORCH_",
    "DEEPSPEED_",
    "MEGATRON_",
    "NCCL_",
    "CUDA_",
    "CUBLAS_",
    "CUDNN_",
    "NV_",
    "NVIDIA_",
]

FORWARD_EXACT_VARS = [
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
    "TOOL_HTTPS_PROXY",
    "REQUESTS_CA_BUNDLE",
    "SSL_CERT_FILE",
    "PYTHONPATH",
]


def _merge_path_entries(*values: str | None) -> str:
    merged = []
    seen = set()
    for value in values:
        if not value:
            continue
        for entry in str(value).split(os.pathsep):
            entry = entry.strip()
            if not entry or entry in seen:
                continue
            seen.add(entry)
            merged.append(entry)
    return os.pathsep.join(merged)


def _get_repo_pythonpath() -> str:
    repo_root = Path(__file__).resolve().parents[4]
    megatron_root = repo_root / "Megatron-LM"
    rllm_root = repo_root / "rllm"
    verl_root = rllm_root / "verl"
    mbridge_root = repo_root / "mbridge"
    return _merge_path_entries(
        str(megatron_root),
        str(verl_root),
        str(rllm_root),
        str(mbridge_root),
        str(repo_root),
        os.environ.get("PYTHONPATH"),
    )


def _get_forwarded_env_vars():
    """
    Get the forwarded environment variables. The `RLLM_EXCLUDE` environment variable can be used to
    exclude specific environment variables or all variables with a specific prefix.

    Example:
    ```
    RLLM_EXCLUDE=VLLM*,CUDA*,NCCL_IB_DISABLE
    ```
    will exclude all variables with prefix `VLLM_`, `CUDA_`, and `NCCL_IB_DISABLE`.

    By default, all environment variables with prefix in `FORWARD_PREFIXES` are forwarded.
    """
    if os.environ.get("RLLM_EXCLUDE", None) is not None:
        rllm_exclude = str(os.environ.get("RLLM_EXCLUDE")).split(",")
    else:
        rllm_exclude = []

    forward_prefix = FORWARD_PREFIXES.copy()

    exclude_vars = set()
    for name in rllm_exclude:
        if "*" in name:  # denote a prefix match, e.g. "VLLM*"
            forward_prefix.remove(name.replace("*", "_"))
        else:
            exclude_vars.add(name)

    forwarded = {
        k: v
        for k, v in os.environ.items()
        if (
            any(k.startswith(p) for p in forward_prefix)
            or k in FORWARD_EXACT_VARS
        )
        and k not in exclude_vars
    }
    return forwarded


def get_ppo_ray_runtime_env():
    env = PPO_RAY_RUNTIME_ENV["env_vars"].copy()
    env.update(_get_forwarded_env_vars())
    env["PYTHONPATH"] = _get_repo_pythonpath()
    # Do not use worker_process_setup_hook here. Ray resolves that hook before the
    # remote worker's repo package layout is fully normalized, which makes imports
    # like `rllm...` brittle across different working_dir roots. The Megatron
    # resume patch is applied lazily inside megatron_workers.py instead.
    return {
        "env_vars": env,
    }
