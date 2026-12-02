
// NOTE: The following interface definitions are preliminary and subject to incompatible changes.

struct Position {
    // We cannot use `vec3` due to possible alignment problem.
    position: array<f32, 3>
}

struct Color {
    color: array<f32, 4>
}

struct Normal {
    normal: array<f32, 3>
}

struct Tangent {
    tangent: array<f32, 4>
}

struct Uv0 {
    uv0: array<f32, 2>
}

@group(1) @binding(0)
var<storage, read> position_in: array<Position>;
@group(1) @binding(1)
var<storage, read> color_in: array<Color>;
@group(1) @binding(2)
var<storage, read> normal_in: array<Normal>;
@group(1) @binding(3)
var<storage, read> tangent_in: array<Tangent>;
@group(1) @binding(4)
var<storage, read> uv0_in: array<Uv0>;
@group(1) @binding(5)
var<storage, read_write> position_out: array<Position>;
@group(1) @binding(6)
var<storage, read_write> color_out: array<Color>;
@group(1) @binding(7)
var<storage, read_write> normal_out: array<Normal>;
@group(1) @binding(8)
var<storage, read_write> tangent_out: array<Tangent>;
@group(1) @binding(9)
var<storage, read_write> uv0_out: array<Uv0>;

@group(1) @binding(10)
var<storage, read> bone_indices: array<vec4<u32>>;
@group(1) @binding(11)
var<storage, read> bone_weights: array<vec4<f32>>;

struct Immediate {
    // Packed texture and sampler index.
    anim_tex: u32,
    // frame id of the animation
    frame: f32
};
var<immediate> imm : Immediate;

/// Maximum number of joint influences read per vertex.
const MAX_INFLUENCES: u32 = 4u;

/// Rebuild one joint matrix from the baked animation texture.
///
/// The texture is laid out as `width = joint_count * 4`, `height = frames`.
/// Each joint owns four consecutive texels holding the four *columns* of its
/// object-space skinning matrix, so no filtering is involved: this is a plain
/// texel fetch, not a sample.
fn load_joint_matrix(joint: u32) -> mat4x4<f32> {
    // The immediate packs the texture index in the low half.
    let texture = bindless_textures[imm.anim_tex & 0xFFFFu];
    let x = i32(joint * 4u);
    let y1 = i32(floor(imm.frame));
    // Wrapping around should be handled by animation asset importer
    let y2 = y1 + 1;
    let alpha = fract(imm.frame);
    // At 30 FPS the distortion from matrix lerp are most likely negligeable.
    return mat4x4<f32>(
        mix(textureLoad(texture, vec2<i32>(x + 0, y1), 0), textureLoad(texture, vec2<i32>(x + 0, y2), 0), alpha),
        mix(textureLoad(texture, vec2<i32>(x + 1, y1), 0), textureLoad(texture, vec2<i32>(x + 1, y2), 0), alpha),
        mix(textureLoad(texture, vec2<i32>(x + 2, y1), 0), textureLoad(texture, vec2<i32>(x + 2, y2), 0), alpha),
        mix(textureLoad(texture, vec2<i32>(x + 3, y1), 0), textureLoad(texture, vec2<i32>(x + 3, y2), 0), alpha)
    );
}

fn unpack_vec3(v: array<f32, 3>) -> vec3<f32> {
    return vec3<f32>(v[0], v[1], v[2]);
}

/// Drop the handedness component of a packed tangent.
fn unpack_tangent(v: array<f32, 4>) -> vec3<f32> {
    return vec3<f32>(v[0], v[1], v[2]);
}

/// Copy one vertex from the input streams to the output streams.
fn copy_vertex(index: u32) {
    position_out[index].position = position_in[index].position;
    color_out[index].color = color_in[index].color;
    normal_out[index].normal = normal_in[index].normal;
    tangent_out[index].tangent = tangent_in[index].tangent;
    uv0_out[index].uv0 = uv0_in[index].uv0;
}

@compute @workgroup_size(64, 1, 1)
fn cs_main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= arrayLength(&position_out)) {
        return;
    }

    // A negative frame is the neutral input for a clip that carries no joints
    // track. Return before reading joint data or any texture.
    if (imm.frame < 0.0) {
        copy_vertex(index);
        return;
    }

    let indices = bone_indices[index];
    let weights = bone_weights[index];
    let rest_position = unpack_vec3(position_in[index].position);
    let rest_normal = unpack_vec3(normal_in[index].normal);
    let rest_tangent = unpack_tangent(tangent_in[index].tangent);

    var skinned_position = vec3<f32>(0.0);
    var skinned_normal = vec3<f32>(0.0);
    var skinned_tangent = vec3<f32>(0.0);
    var total_weight = 0.0;

    for (var i = 0u; i < MAX_INFLUENCES; i = i + 1u) {
        let weight = weights[i];
        if (weight <= 0.0) {
            continue;
        }

        let matrix = load_joint_matrix(indices[i]);
        // Normals and tangents only take the linear (rotation/scale) part; the
        // translation must not be applied to directions.
        let linear = mat3x3<f32>(matrix[0].xyz, matrix[1].xyz, matrix[2].xyz);

        skinned_position += weight * (matrix * vec4<f32>(rest_position, 1.0)).xyz;
        skinned_normal += weight * (linear * rest_normal);
        skinned_tangent += weight * (linear * rest_tangent);
        total_weight += weight;
    }

    // Guard against degenerate vectors
    if (total_weight <= 0.0) {
        skinned_position = rest_position;
        skinned_normal = rest_normal;
        skinned_tangent = rest_tangent;
    }
    let normal_length = length(skinned_normal);
    if (normal_length > 0.0) {
        skinned_normal = skinned_normal / normal_length;
    }
    let tangent_length = length(skinned_tangent);
    if (tangent_length > 0.0) {
        skinned_tangent = skinned_tangent / tangent_length;
    }

    position_out[index].position = array<f32, 3>(skinned_position.x, skinned_position.y, skinned_position.z);

    // Attributes that are not transformed must be passed through verbatim.
    color_out[index].color = color_in[index].color;
    normal_out[index].normal = array<f32, 3>(skinned_normal.x, skinned_normal.y, skinned_normal.z);
    // The w component carries the tangent handedness and must survive unchanged.
    tangent_out[index].tangent = array<f32, 4>(skinned_tangent.x, skinned_tangent.y, skinned_tangent.z, tangent_in[index].tangent[3]);
    uv0_out[index].uv0 = uv0_in[index].uv0;
}
