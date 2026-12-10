"""Trajectory Laundering: kinematic filtering and retargeting of UMI demos.

EECS/ME C106A final project -- Sanjay Sundaram, Maxwell Armstrong, Kenny Lineker.

Pipeline stages, in order:

    0. ingest    -- normalize schema, resample, unify frames      (episode.py)
    1. gate      -- causality, continuity, smoothness, gripper    (gates.py)
    2. repair    -- despike, SE(3) smooth, gap-fill, retime       (repair.py)
    3. retarget  -- workspace fit, IK feasibility, relaxation     (retarget.py)
    4. emit      -- ACCEPT / REPAIRED / REJECT + manifest         (pipeline.py)
    5. validate  -- Hexfellow sim through the deploy stack      (hexsim.py, bottle_task.py)

The task is unscrewing a water-bottle cap on the Hexfellow Maver X4.
"""

__version__ = "0.2.0"

import os as _os

# One numerical-library thread per process. The pipeline parallelizes across
# processes; letting every worker also spawn a BLAS/Accelerate thread pool put
# hundreds of spinning threads on 8 cores (load average 354) and turned a
# 10-minute search into 13+ hours. Must run before numpy is imported.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")
