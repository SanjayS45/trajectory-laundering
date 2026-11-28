"""Trajectory Laundering: kinematic filtering and retargeting of UMI demos.

EECS/ME C106A final project -- Sanjay Sundaram, Maxwell Armstrong, Kenny Lineker.

Pipeline stages, in order:

    0. ingest    -- normalize schema, resample, unify frames      (episode.py)
    1. gate      -- causality, continuity, smoothness, gripper    (gates.py)
    2. repair    -- despike, SE(3) smooth, gap-fill, retime       (repair.py)
    3. retarget  -- workspace fit, IK feasibility, relaxation     (retarget.py)
    4. emit      -- ACCEPT / REPAIRED / REJECT + manifest         (pipeline.py)
    5. validate  -- MuJoCo replay, then hardware                  (simulate.py)
"""

__version__ = "0.1.0"
