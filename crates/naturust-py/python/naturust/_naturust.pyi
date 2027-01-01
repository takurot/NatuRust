from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal, NoReturn, SupportsFloat, SupportsIndex, TypedDict, Union, final

import numpy as np
import numpy.typing as npt

__all__ = ["BiomechanicsV2", "BodyProfile", "CausalDriveFilter", "MeshFrameError", "MeshTracker", "NotAdultError",
           "ProfileModel", "SwayModel", "VertexMap",
           "VertexMapAdvanced", "arm_swing", "drive_from_poses", "drive_from_timed_poses"]

_Vector = tuple[float, float, float]
_Float = Union[SupportsFloat, SupportsIndex, str, bytes]
_Displacement = Union[Mapping[str, npt.ArrayLike], npt.ArrayLike]

class NotAdultError(ValueError): ...

@final
class BodyProfile:
    def __new__(
        cls,
        volume_ml: SupportsFloat,
        condition: str,
        *,
        side: str = "L",
        softness: SupportsFloat = 1.0,
        damping: SupportsFloat = 1.0,
    ) -> BodyProfile: ...
    @property
    def version(self) -> int: ...
    @property
    def model_id(self) -> str: ...
    @property
    def experimental(self) -> bool: ...
    @property
    def volume_ml(self) -> float: ...
    @property
    def condition(self) -> str: ...
    @property
    def side(self) -> str: ...
    @property
    def softness(self) -> float: ...
    @property
    def damping(self) -> float: ...
    @property
    def volume_bounds_ml(self) -> tuple[float, float]: ...

@final
class ProfileModel:
    def __new__(cls, profile: BodyProfile, *, adult: bool | None = None) -> ProfileModel: ...
    @property
    def profile(self) -> BodyProfile: ...
    @property
    def rest(self) -> dict[str, _Vector]: ...
    def positions(self, displacement: _Displacement) -> dict[str, _Vector]: ...
    def reset(self) -> None: ...
    def step(self, dt: _Float, drive: Iterable[_Float], arm: SupportsFloat = 0.0) -> dict[str, _Vector]: ...
    def run(
        self, dt: _Float, drives: npt.ArrayLike, arms: npt.ArrayLike | None = None
    ) -> np.ndarray[Any, np.dtype[np.float64]]: ...

@final
class SwayModel:
    def __new__(
        cls,
        volume_ml: SupportsFloat,
        condition: str,
        *,
        adult: bool | None = None,
        side: str = ...,
        softness: SupportsFloat | None = None,
        damping: SupportsFloat | None = None,
    ) -> SwayModel: ...
    def tune(self, *, softness: SupportsFloat | None = None, damping: SupportsFloat | None = None) -> None: ...
    def reset(self) -> None: ...
    def step(self, dt: SupportsFloat, drive: Iterable[_Float], arm: _Float = ...) -> dict[str, _Vector]: ...
    def run(
        self, dt: _Float, drives: npt.ArrayLike, arms: npt.ArrayLike | None = None
    ) -> np.ndarray[Any, np.dtype[np.float64]]: ...
    def positions(self, displacement: Mapping[str, _Vector]) -> dict[str, _Vector]: ...
    @property
    def rest(self) -> dict[str, _Vector]: ...
    @property
    def volume_ml(self) -> float: ...
    @property
    def condition(self) -> str: ...
    @property
    def side(self) -> str: ...
    @property
    def softness(self) -> float: ...
    @property
    def damping(self) -> float: ...
    def __copy__(self) -> SwayModel: ...
    def __deepcopy__(self, memo: Any, /) -> SwayModel: ...

@final
class BiomechanicsV2:
    def __new__(
        cls,
        volume_ml: SupportsFloat,
        condition: str,
        *,
        adult: bool | None = None,
        side: str = "L",
        softness: SupportsFloat | None = None,
        damping: SupportsFloat | None = None,
        residual: str = "no_history",
        relaxation_seconds: float | None = None,
        stiffness_fraction: float | None = None,
    ) -> BiomechanicsV2: ...
    def reset(self) -> None: ...
    def step(self, dt: _Float, drive: Iterable[_Float], arm: _Float | None = None) -> dict[str, _Vector]: ...
    def run(
        self, dt: _Float, drives: npt.ArrayLike, arms: npt.ArrayLike | None = None
    ) -> np.ndarray[Any, np.dtype[np.float64]]: ...
    def positions(self, displacement: Mapping[str, _Vector]) -> dict[str, _Vector]: ...
    @property
    def rest(self) -> dict[str, _Vector]: ...
    @property
    def volume_ml(self) -> float: ...
    @property
    def condition(self) -> str: ...
    @property
    def side(self) -> str: ...
    @property
    def softness(self) -> float: ...
    @property
    def damping(self) -> float: ...
    @property
    def schema_version(self) -> int: ...
    def __copy__(self) -> BiomechanicsV2: ...
    def __deepcopy__(self, memo: Any, /) -> BiomechanicsV2: ...

@final
class VertexMap:
    def __new__(
        cls,
        vertices: npt.ArrayLike,
        tip: npt.ArrayLike,
        rest: _Displacement,
        *,
        size: float = 1.0,
        spread: float = 0.022,
        reach: float = 0.05,
    ) -> VertexMap: ...
    def __len__(self) -> int: ...
    def weights(self, vertex: SupportsIndex) -> dict[str, float]: ...
    def apply(
        self, displacement: _Displacement, rotation: npt.ArrayLike | None = None
    ) -> np.ndarray[Any, np.dtype[np.float64]]: ...

def arm_swing(left_deg: float, right_deg: float) -> float: ...
def drive_from_poses(
    positions: Sequence[Sequence[float]] | np.ndarray[Any, Any],
    rotations: Sequence[Sequence[Sequence[float]]] | np.ndarray[Any, Any],
    fps: float,
    loop: object = None,
) -> list[list[float]]: ...

@final
class CausalDriveFilter:
    def __new__(
        cls,
        *,
        cutoff_hz: float | None = None,
        max_gap_s: float = 0.1,
        max_speed_m_s: float = 20.0,
        max_angular_speed_rad_s: float = 40.0,
    ) -> CausalDriveFilter: ...
    def push(
        self,
        time_s: float,
        position_m: Iterable[float],
        rotation_matrix: Iterable[Iterable[float]],
    ) -> tuple[float, list[float]] | None: ...
    def reset(self) -> None: ...

def drive_from_timed_poses(
    times_s: Iterable[float],
    positions: Iterable[Iterable[float]],
    rotations: Iterable[Iterable[Iterable[float]]],
    fps: float,
    *,
    loop_period_s: float | None = None,
    cutoff_hz: float | None = None,
    max_gap_s: float = 0.1,
    max_speed_m_s: float = 20.0,
    max_angular_speed_rad_s: float = 40.0,
) -> tuple[list[float], list[list[float]]]: ...

class _MeshDiagnostics(TypedDict):
    max_edge_strain: float | None
    volume_error: float | None
    inverted_triangles: int
    penetrating_vertices: int
    self_intersections: int | None

class _MeshPinDistanceViolation(TypedDict):
    vertices: tuple[int, int]
    distance_m: float | None
    limit_m: float | None

class _MeshPinConflicts(TypedDict):
    stretch: _MeshPinDistanceViolation | None
    compression: _MeshPinDistanceViolation | None
    plane_vertex: int | None

class _TrackedMeshDiagnostics(_MeshDiagnostics):
    status: Literal["exact", "partial", "held"]
    rejection: str | None
    incompatible_pins: bool
    recovery_limited: bool
    pin_conflicts: _MeshPinConflicts

class MeshFrameError(ValueError):
    diagnostics: _MeshDiagnostics | None

@final
class VertexMapAdvanced:
    def __new__(
        cls,
        vertices: npt.ArrayLike,
        triangles: npt.ArrayLike,
        fixed: npt.ArrayLike,
        landmarks: npt.ArrayLike,
        *,
        max_edge_strain: float = 0.5,
        collision_plane: npt.ArrayLike | None = None,
    ) -> VertexMapAdvanced: ...
    def __len__(self) -> int: ...
    @property
    def storage_bytes(self) -> int: ...
    def apply(
        self, displacement: _Displacement
    ) -> tuple[np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.float64]], _MeshDiagnostics]: ...
    def tracker(self, *, max_recovery_step_m: float | None = None) -> MeshTracker: ...

@final
class MeshTracker:
    def __new__(cls, _factory_only: NoReturn, /) -> MeshTracker: ...
    def step(
        self, displacement: _Displacement
    ) -> tuple[np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.float64]], _TrackedMeshDiagnostics]: ...
    def reset(self) -> None: ...
