#![forbid(unsafe_code)]

mod biomechanics_v2;
mod coefficients;
mod drive;
mod dynamics;
mod error;
mod history;
mod math;
mod model;
mod motion;
mod profile;
mod readout;
mod readout400;
mod types;
mod vertex_map;
mod vertex_map_advanced;

pub use biomechanics_v2::{BiomechanicsV2, V2Config, V2_SCHEMA_VERSION};
pub use drive::{arm_swing, drive_from_poses};
pub use error::Error;
pub use model::SwayModel;
pub use motion::{drive_from_timed_poses, CausalDriveFilter, MotionLimits, PoseSample, TimedDrive};
pub use profile::{BodyProfile, ProfileModel};
pub use types::{
    Condition, Drive, Options, Point, Points, Side, Volume, DAMPING_RANGE, GRAVITY, MAX_VOLUME_ML,
    SOFTNESS_RANGE, VOLUMES_ML,
};
pub use vertex_map::{VertexMap, VertexMapOptions};
pub use vertex_map_advanced::{
    AdvancedMeshFrame, AdvancedMeshOptions, MeshDiagnostics, MeshFrameViolation, MeshMapError,
    MeshPinConflicts, MeshPinDistanceViolation, MeshTracker, MeshTrackingStatus, TrackedMeshFrame,
    VertexMapAdvanced,
};
