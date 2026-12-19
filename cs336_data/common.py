from functools import lru_cache
import math
import os
from pathlib import Path

import modal

MODAL_SHARED_PATH = Path("/shared-data")


@lru_cache(maxsize=1)
def get_shared_assets_path() -> Path:
    if modal.is_local():
        (local_path := Path("local-shared-data").resolve()).mkdir(exist_ok=True, parents=True)
        return local_path
    else:
        return MODAL_SHARED_PATH


def detect_effective_cpus() -> int:
    """Detect effective CPU count respecting Linux cgroup v1/v2 quotas."""
    try:
        avail = len(os.sched_getaffinity(0))
    except AttributeError:
        avail = os.cpu_count() or 1

    # cgroup v1
    try:
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text().strip())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text().strip())
        if quota > 0 and period > 0:
            avail = min(avail, max(1, math.ceil(quota / period)))
    except OSError:
        pass

    # cgroup v2
    try:
        parts = Path("/sys/fs/cgroup/cpu.max").read_text().strip().split()
        if len(parts) == 2 and parts[0] != "max":
            quota, period = int(parts[0]), int(parts[1])
            if quota > 0 and period > 0:
                avail = min(avail, max(1, math.ceil(quota / period)))
    except OSError:
        pass

    return max(1, avail)
