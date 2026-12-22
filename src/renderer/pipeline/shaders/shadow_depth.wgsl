// Standalone depth-only shadow pass shader.

@group(0) @binding(0)
var<uniform> shadow_data: array<ShadowData, 4>;
@group(1) @binding(0)
var<storage, read> model_matrices: array<mat4x4<f32>>;

struct ShadowData {
    light_vp: mat4x4<f32>,
    params: vec4<f32>,
    info: vec4<u32>,
};


struct ShadowImmediates {
    shadow_index: u32,
};
var<immediate> shadow_immediates: ShadowImmediates;

@vertex
fn vs_main(
    @location(0) position: vec3<f32>,
    @builtin(instance_index) instance_index: u32,
) -> @builtin(position) vec4<f32> {
    let model = model_matrices[instance_index];
    return shadow_data[shadow_immediates.shadow_index].light_vp
        * model
        * vec4<f32>(position, 1.0);
}

struct ShadowFragmentOutput {
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_main(@builtin(position) position: vec4<f32>) -> ShadowFragmentOutput {
    let depth = clamp(
        position.z + shadow_data[shadow_immediates.shadow_index].params.w,
        0.0,
        1.0,
    );
    var out: ShadowFragmentOutput;
    out.depth = depth;
    return out;
}
