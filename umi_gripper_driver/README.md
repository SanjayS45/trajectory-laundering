# UMI gripper driver

This Python package is used by the scripts in `../maver-mac`. See the
[maver-mac guide](../maver-mac/README.md) for setup and usage. The identifiers
and calibration values in `facts.py` describe specific grippers and must be
verified for your hardware.

Hardware operation requires a mounting file with a `recorded_by`, `date`, and
`grippers` mapping from known UIDs to objects containing `hand` (`left` or
`right`) and `shear_sign` (`1` or `-1`). The driver looks first for `mount.json`
in the configured state directory, then for `configs/umi_mount.json` at the
repository root. Neither the correct mounting nor calibration can be inferred
from this repository; determine and verify them for your own robot before use.
The mounting file is ignored by Git because it is specific to the installation.
