#!/usr/bin/env python3
"""Phase 4: run the unchanged E0 re-evaluation (phase3_reeval_mia_cv.main, read-only) on the Phase 4 run directories.

E0's family classifier only knows phase1_* / phase3_k3_* / core_only / kl dirs. This wrapper prepends, in-process only,
  CORE <- ^phase4_core_                          (phase4_core_matched.py: full and core-only trajectories)
  K1   <- ^phase4_(k1|ff_k1|hdepth_k1|fft_k1)_                (multi-seed, FF control, Huginn depth, FFT)
  K3   <- ^phase4_(k3_enron|ff_k3|hdepth_k3|fft_k3|echr_)      (Enron seeds incl. DP-SGD, FF, depth, FFT, ECHR)
(the patterns live in phase4_feature_ablation.PHASE4_FAMILY_PATTERNS)
and then calls E0 with the given arguments. Defaults (only if not passed): --out-dir <runs>/phase4_reeval_mia_cv,
--families K1,K3,CORE, --only '^(K1|K2|K3|CORE)/phase4_' (the Phase 1-3 conditions stay in the frozen E0 summary).
Everything else -- SGKF x 10, cluster bootstrap, blind DiD, label / trajectory nulls on --perm-scope key, caching --
is E0 itself; pass --perm-scope none for a fast pass without the permutation nulls.

Usage:
  python scripts/phase4_reeval.py --list
  python scripts/phase4_reeval.py --n-jobs 30
  python scripts/phase4_reeval.py --only '^K3/phase4_k3_enron10k_' --perm-scope none --n-jobs 30
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase3_reeval_mia_cv as rv  # noqa: E402  (read-only)
from phase4_feature_ablation import PHASE4_FAMILY_PATTERNS  # noqa: E402


def has(argv, flag: str) -> bool:
    return any(a == flag or a.startswith(flag + "=") for a in argv)


def main() -> None:
    argv = sys.argv[1:]
    if not has(argv, "--out-dir"):
        from loop_privacy.config import RUNS_DIR  # noqa: PLC0415

        argv += ["--out-dir", str(Path(RUNS_DIR) / "phase4_reeval_mia_cv")]
    if not has(argv, "--families"):
        argv += ["--families", "K1,K3,CORE"]
    if not has(argv, "--only"):
        argv += ["--only", "^(K1|K2|K3|CORE)/phase4_"]
    rv.FAMILY_PATTERNS = tuple(PHASE4_FAMILY_PATTERNS) + tuple(rv.FAMILY_PATTERNS)  # this process only
    sys.argv = [sys.argv[0]] + argv
    rv.main()


if __name__ == "__main__":
    main()
