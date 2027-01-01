"""NatuRust: the NatuPy breast sway model for adult 3D characters, computed in Rust."""
from ._naturust import (
    BiomechanicsV2, BodyProfile, CausalDriveFilter, MeshFrameError, MeshTracker, NotAdultError,
    ProfileModel, SwayModel, VertexMap, VertexMapAdvanced,
    arm_swing, drive_from_poses, drive_from_timed_poses,
)

GRAVITY = 9.80665
VOLUMES_ML = (100.0, 200.0, 300.0, 400.0, 534.21, 635.07, 743.54, 859.93, 984.55)
MAX_VOLUME_ML = VOLUMES_ML[-1]
CONDITIONS = ("none", "bra", "sports", "bikini")
POINTS = ("T1", "T2", "U1", "U2", "U3", "U4", "U5", "M1", "M2", "M3", "M4", "M5",
          "N1", "N2", "N3", "N4", "N5", "B2", "B3")
AT_REST = (0.0, -GRAVITY, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
SOFTNESS_RANGE = (1.0, 2.0)
DAMPING_RANGE = (0.25, 1.0)

__version__ = "0.1.0"
__all__ = ["AT_REST", "CONDITIONS", "DAMPING_RANGE", "GRAVITY", "MAX_VOLUME_ML", "POINTS", "SOFTNESS_RANGE", "VOLUMES_ML",
           "NotAdultError", "SwayModel", "arm_swing", "drive_from_poses", "VertexMap",
           "drive_from_timed_poses", "CausalDriveFilter", "VertexMapAdvanced", "MeshFrameError", "MeshTracker",
           "BodyProfile", "ProfileModel", "BiomechanicsV2"]
