"""Environment for a native collector stage: an explicit allowlist, never the user's full environment.

A stage job file records the variables the collector runtime depends on, and the guard starts the
collector with only those plus the operating-system basics a Windows process needs. Nothing
secret-like (API keys, tokens, passwords, credentials) is recorded or passed on.
"""
from __future__ import annotations

import re

SECRET_NAME = re.compile(r'KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH|COOKIE', re.I)

# Variables the collector runtime reads; values come from the stage plan.
STAGE_VARS = ('PYTHONPATH', 'PATH', 'METAMON_CACHE_DIR', 'HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'WANDB_MODE',
              'PYTHONDONTWRITEBYTECODE', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
              'TORCHDYNAMO_DISABLE', 'LOCAL_INTEL_STORE_PATH', 'EXTERNAL_CURATED_STORE_PATH', 'CUDA_VISIBLE_DEVICES')

# Operating-system variables inherited from the launching session (Windows needs these to start
# Python, Node and CUDA processes; torch's compile cache calls getpass.getuser(), which on Windows
# reads USERNAME and has no fallback). Matched case-insensitively.
BASE_VARS = ('USERNAME', 'SYSTEMROOT', 'WINDIR', 'COMSPEC', 'PATHEXT', 'TEMP', 'TMP', 'SYSTEMDRIVE', 'NUMBER_OF_PROCESSORS',
             'PROCESSOR_ARCHITECTURE', 'PROCESSOR_IDENTIFIER', 'PROCESSOR_LEVEL', 'PROCESSOR_REVISION', 'OS',
             'PROGRAMDATA', 'PROGRAMFILES', 'PROGRAMFILES(X86)', 'PROGRAMW6432', 'COMMONPROGRAMFILES',
             'COMMONPROGRAMFILES(X86)', 'COMMONPROGRAMW6432', 'USERPROFILE', 'LOCALAPPDATA', 'APPDATA',
             'HOMEDRIVE', 'HOMEPATH')


def check_names(env):
    """Raise if any variable name looks secret-like."""
    bad = sorted(k for k in env if SECRET_NAME.search(k))
    if bad:
        raise ValueError(f'secret-like variable names in a collector environment: {bad}')
    return env


def stage_env(plan_env):
    """The recorded stage environment: exactly STAGE_VARS, taken from the plan. Missing ones raise."""
    missing = [k for k in STAGE_VARS if k not in plan_env]
    if missing:
        raise KeyError(f'stage plan lacks required variables: {missing}')
    return check_names({k: str(plan_env[k]) for k in STAGE_VARS})


def process_env(stage, inherited):
    """The collector's process environment: BASE_VARS from the session, then the recorded stage variables."""
    wanted = {k.upper() for k in BASE_VARS}
    base = {k: v for k, v in inherited.items() if k.upper() in wanted}
    return check_names(base | dict(stage))


def assert_no_secret_values(text, environ, min_length=8):
    """Raise if the value of any secret-like variable in `environ` appears in `text` (a record about to be written).
    The error names the variable, never its value."""
    for k, v in environ.items():
        if SECRET_NAME.search(k) and v and len(v) >= min_length and v in text:
            raise ValueError(f'the value of {k} would be written to a record')
    return text
