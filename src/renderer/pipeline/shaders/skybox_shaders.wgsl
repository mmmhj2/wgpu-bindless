
const VERTICES = array(
    vec3f(-1.0f,  1.0f, -1.0f),
    vec3f(-1.0f, -1.0f, -1.0f),
    vec3f( 1.0f, -1.0f, -1.0f),
    vec3f( 1.0f, -1.0f, -1.0f),
    vec3f( 1.0f,  1.0f, -1.0f),
    vec3f(-1.0f,  1.0f, -1.0f),

    vec3f(-1.0f, -1.0f,  1.0f),
    vec3f(-1.0f, -1.0f, -1.0f),
    vec3f(-1.0f,  1.0f, -1.0f),
    vec3f(-1.0f,  1.0f, -1.0f),
    vec3f(-1.0f,  1.0f,  1.0f),
    vec3f(-1.0f, -1.0f,  1.0f),

    vec3f( 1.0f, -1.0f, -1.0f),
    vec3f( 1.0f, -1.0f,  1.0f),
    vec3f( 1.0f,  1.0f,  1.0f),
    vec3f( 1.0f,  1.0f,  1.0f),
    vec3f( 1.0f,  1.0f, -1.0f),
    vec3f( 1.0f, -1.0f, -1.0f),

    vec3f(-1.0f, -1.0f,  1.0f),
    vec3f(-1.0f,  1.0f,  1.0f),
    vec3f( 1.0f,  1.0f,  1.0f),
    vec3f( 1.0f,  1.0f,  1.0f),
    vec3f( 1.0f, -1.0f,  1.0f),
    vec3f(-1.0f, -1.0f,  1.0f),

    vec3f(-1.0f,  1.0f, -1.0f),
    vec3f( 1.0f,  1.0f, -1.0f),
    vec3f( 1.0f,  1.0f,  1.0f),
    vec3f( 1.0f,  1.0f,  1.0f),
    vec3f(-1.0f,  1.0f,  1.0f),
    vec3f(-1.0f,  1.0f, -1.0f),

    vec3f(-1.0f, -1.0f, -1.0f),
    vec3f(-1.0f, -1.0f,  1.0f),
    vec3f( 1.0f, -1.0f, -1.0f),
    vec3f( 1.0f, -1.0f, -1.0f),
    vec3f(-1.0f, -1.0f,  1.0f),
    vec3f( 1.0f, -1.0f,  1.0f)
);

struct Camera {
    view_matrix: mat4x4<f32>,
    proj_matrix: mat4x4<f32>,
    vp_matrix: mat4x4<f32>
};
@group(1) @binding(0)
var<uniform> camera: Camera;

struct SkyboxImmediates {
    texture_index: u32,
    sampler_index: u32
};
var<immediate> skybox_immediates: SkyboxImmediates;

struct VertexOutput {
    @builtin(position) clip_position: vec4f,
    @location(0) uvw: vec3f
}

@vertex
fn vs_main(
    @builtin(vertex_index) gl_VertexIndex: u32
) -> VertexOutput {
    var out: VertexOutput;
    out.uvw = VERTICES[gl_VertexIndex];
    var view_dir = camera.view_matrix * vec4f(VERTICES[gl_VertexIndex], 0.0);
    out.clip_position = camera.proj_matrix * vec4f(view_dir.xyz, 1.0);
    out.clip_position = out.clip_position.xyww;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return textureSample(
        bindless_textures_cube[skybox_immediates.texture_index],
        bindless_samplers[skybox_immediates.sampler_index],
        in.uvw
    );
}
