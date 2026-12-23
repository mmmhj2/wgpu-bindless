//! Helpers shared by tests.

// Silence the warning as some methods are not used for all cases
#![allow(dead_code)]

use std::{num::NonZero, path::PathBuf};

use nalgebra::{Point3, Vector3};

use rust_renderer::{
    app::{build_event_loop, DefaultAppHandler},
    asset::asset_types::texture_asset::{
        Sampler, TexelData, TextureAsset, TextureDimension, TextureFormat,
    },
    renderer::{
        resources::{lighting::Light, shadow::ShadowConfig},
        window::RendererState,
    },
};

/// Build a one-frame animation texture from column-major joint matrices.
///
/// `columns` holds four columns per joint, laid out exactly like the baked
/// animation asset: `width = joint_count * 4`, `height = 1`.
pub fn joint_matrix_texture(columns: &[[f32; 4]]) -> TextureAsset {
    assert_eq!(columns.len() % 4, 0, "every joint needs four columns");
    let joint_count = columns.len() / 4;

    let mut texels = Vec::with_capacity(columns.len() * 4 * 2);
    for column in columns {
        for channel in *column {
            texels.extend_from_slice(&half::f16::from_f32(channel).to_ne_bytes());
        }
    }

    TextureAsset {
        format: TextureFormat::Rgba16Float,
        dimension: TextureDimension::d2(
            NonZero::new(joint_count as u32 * 4).unwrap(),
            NonZero::new(1).unwrap(),
        ),
        sampler: Sampler::default(),
        texels: TexelData::Plain(texels.into_boxed_slice()),
    }
}

/// Column-major identity matrix.
pub const IDENTITY_COLUMNS: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// One frame of `joint_count` identity joint matrices, i.e. the bind pose.
pub fn rest_pose_texture(joint_count: usize) -> TextureAsset {
    let columns: Vec<[f32; 4]> = (0..joint_count)
        .flat_map(|_| IDENTITY_COLUMNS)
        .collect();
    joint_matrix_texture(&columns)
}

/// Run `RState` until it has rendered `max_frames` frames.
///
/// Returns the number of successful render callbacks, or `None` when no
/// windowing system is available and the test should be skipped.
pub fn run_windowed<RState: RendererState + 'static>(max_frames: u32) -> Option<u32> {
    let event_loop = match build_event_loop::<RState>() {
        Ok(event_loop) => event_loop,
        Err(error) => {
            eprintln!("skipping windowed test: could not create an event loop ({error})");
            return None;
        }
    };

    let mut app = DefaultAppHandler::<RState>::with_max_frames(max_frames);
    event_loop
        .run_app(&mut app)
        .expect("the event loop should run to completion");

    Some(app.frames_rendered())
}

#[cfg(target_os="windows")]
fn get_temp_dir() -> PathBuf {
    // Route to LocalLow to avoid integrity problems.
    std::path::PathBuf::from(std::env::var("USERPROFILE").expect("USERPROFILE envvar should be present"))
        .join("AppData")
        .join("LocalLow")
        .join("Temp")
}

#[cfg(not(target_os="windows"))]
fn get_temp_dir() -> PathBuf {
    std::env::temp_dir()
}

/// Create a temporary workspace and then execute a function.
///
/// The directory created will be named `rust_renderer_{suffix}`. The path to
/// the new directory will be passed into `func` as the argument.
pub fn create_temp_workspace<T>(suffix: &str, func: T) -> PathBuf
where
    T: FnOnce(&std::path::Path),
{
    // TODO: use a better crate and avoid reinventing the wheel.
    let dir = get_temp_dir().join(format!("rust_renderer_{suffix}"));
    if dir.exists() {
        std::fs::remove_dir_all(&dir).ok();
    }
    std::fs::create_dir_all(&dir).expect(format!("failed to create directory {}", dir.to_string_lossy()).as_str());

    func(&dir);
    dir
}

/// Four spot lights arranged around `target`; every one is a valid shadow
/// caster and must receive one of the four shadow slots.
pub fn four_spots(target: Point3<f32>) -> Vec<Light> {
    let offsets = [
        (Vector3::new(-4.0, 2.4, 4.0), [1.0, 0.5, 0.2]),
        (Vector3::new(4.0, 2.4, 4.0), [0.2, 0.5, 1.0]),
        (Vector3::new(-2.8, 4.0, -4.0), [0.3, 1.0, 0.4]),
        (Vector3::new(2.8, 4.0, -4.0), [1.0, 0.9, 0.6]),
    ];
    offsets
        .into_iter()
        .map(|(offset, color)| {
            let position = target + offset;
            let direction = (target - position).normalize();
            Light::spot(position, direction, color, 20.0, 20.0, 0.1, 0.45)
        })
        .collect()
}

/// Shadow-map configuration shared by the shadow tests: small maps keep the
/// depth-only passes cheap while still exercising four distinct slots.
pub fn shadow_config() -> ShadowConfig {
    ShadowConfig {
        map_size: 256,
        ..Default::default()
    }
}
