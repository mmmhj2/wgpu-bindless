

// Bind group 1: Semantic-agnostic storage buffers for vertex attributes
@group(1) @binding(0)
var<storage, read> buffer_in: array<f32>;
@group(1) @binding(1)
var<storage, read_write> buffer_out: array<f32>;

// Bind group 2: Data-driven morph targets
struct AttributeOffset {
    offsets: array<u32, 5>
}
struct MorphLayout {
    channel_count: u32,
    attribute_masks: array<u32, 8>,
    attribute_offsets: array<AttributeOffset, 8>
}
// Uniform buffer can cause some alignment problems.
@group(2) @binding(0)
var<storage, read> morph_layout: MorphLayout;
@group(2) @binding(1)
var<storage, read> deltas: array<f32>;

fn load_delta_vec2(offset: u32) -> vec2<f32> { return vec2<f32>(deltas[offset], deltas[offset + 1u]); }
fn load_delta_vec3(offset: u32) -> vec3<f32> { return vec3<f32>(deltas[offset], deltas[offset + 1u], deltas[offset + 2u]); }
fn load_delta_vec4(offset: u32) -> vec4<f32> { return vec4<f32>(deltas[offset], deltas[offset + 1u], deltas[offset + 2u], deltas[offset + 3u]); }

struct Immediate {
    // Bindless index of the baked weight texture or the base-weight texture.
    tex: u32,
    // Fractional row the weights are sampled at.
    frame: f32,
    // Number of weights to consume. Zero means "copy the rest pose".
    channels: u32,
    // Slot of the vertex attribute to be modified. Follows the same canonical slot order.
    attribute_slot: u32,
    // Packed 32-bit integer for components.
    // Lo 16 bit: Components of vertex attributes (affects intepretaion of buffer_in and buffer_out).
    // Hi 16 bit: Components of the delta array.
    components_and_delta_components: u32,
    // Behavioral flags of the shader, from lo to hi:
    // - bit 0: whether output vectors are renormalized.
    // - bit 1: whether w component is preserved.
    //   If both bit 0 and bit 1 are true, the w component will be ignored when renormalized.
    flags: u32
};
var<immediate> imm: Immediate;
