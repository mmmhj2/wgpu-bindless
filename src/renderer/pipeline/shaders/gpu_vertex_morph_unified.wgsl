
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

/// Maximum number of morph target channels the layout table reserves.
const MAX_TARGETS: u32 = 8u;

/// Number of attribute slots the layout table reserves. The immediate slot
/// indexes both the mask bit and the offset slot.
const ATTRIBUTE_SLOTS: u32 = 5u;

/// Lane mask of the packed component field of the immediate.
const COMPONENT_MASK: u32 = 0xFFFFu;

/// Maximum number of `f32` components one vertex of any attribute class has.
const MAX_COMPONENTS: u32 = 4u;

const FLAG_NORMALIZE3: u32 = 1u;
const FLAG_PRESERVE_LANE3: u32 = 2u;

/// Weights of up to four targets share one texel, so a row of
/// `ceil(MAX_TARGETS / 4)` texels covers every target of one frame.
const WEIGHTS_PER_TEXEL: u32 = 4u;
const WEIGHT_ROW_TEXELS: u32 = (MAX_TARGETS + WEIGHTS_PER_TEXEL - 1u) / WEIGHTS_PER_TEXEL;

/// Read the whole weight row at `frame`, interpolating between the two adjacent
/// baked frames. Out-of-range texels read as zero.
fn load_weight_row(frame: f32) -> array<vec4<f32>, WEIGHT_ROW_TEXELS> {
    let weight_tex = bindless_textures_2d[imm.tex & 0xFFFFu];
    let y1 = i32(floor(frame));
    let alpha = fract(frame);

    var row: array<vec4<f32>, WEIGHT_ROW_TEXELS>;
    for (var x = 0u; x < WEIGHT_ROW_TEXELS; x = x + 1u) {
        let here = textureLoad(weight_tex, vec2<i32>(i32(x), y1), 0);
        if (alpha > 0.0) {
            let next = textureLoad(weight_tex, vec2<i32>(i32(x), y1 + 1), 0);
            row[x] = mix(here, next, alpha);
        } else {
            row[x] = here;
        }
    }
    return row;
}

/// Weight of one target, read out of a pre-loaded row.
fn weight_of(row: array<vec4<f32>, WEIGHT_ROW_TEXELS>, channel: u32) -> f32 {
    let texel = row[channel / WEIGHTS_PER_TEXEL];
    let lane = channel % WEIGHTS_PER_TEXEL;
    if (lane == 0u) { return texel.x; }
    if (lane == 1u) { return texel.y; }
    if (lane == 2u) { return texel.z; }
    return texel.w;
}

@compute @workgroup_size(64, 1, 1)
fn cs_main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let components = min(imm.components_and_delta_components & COMPONENT_MASK, MAX_COMPONENTS);
    if (components == 0u) {
        return;
    }
    let index = global_id.x;
    if (index >= arrayLength(&buffer_out) / components) {
        return;
    }

    let base = index * components;

    // No channel carries this attribute class, and the output is copied from input
    if (imm.channels == 0u) {
        for (var component = 0u; component < components; component = component + 1u) {
            buffer_out[base + component] = buffer_in[base + component];
        }
        return;
    }

    let slot = min(imm.attribute_slot, ATTRIBUTE_SLOTS - 1u);
    let delta_components = min(
        (imm.components_and_delta_components >> 16u) & COMPONENT_MASK,
        MAX_COMPONENTS,
    );

    var value: array<f32, MAX_COMPONENTS> = array<f32, MAX_COMPONENTS>(0.0, 0.0, 0.0, 0.0);
    for (var component = 0u; component < components; component = component + 1u) {
        value[component] = buffer_in[base + component];
    }

    let channel_count = min(imm.channels, MAX_TARGETS);
    let slot_bit = 1u << slot;
    let weights = load_weight_row(imm.frame);

    for (var channel = 0u; channel < channel_count; channel = channel + 1u) {
        // A channel that does not carry this class leaves the stream untouched.
        if ((morph_layout.attribute_masks[channel] & slot_bit) == 0u) {
            continue;
        }
        let weight = weight_of(weights, channel);
        if (weight == 0.0) {
            continue;
        }

        let offset = morph_layout.attribute_offsets[channel].offsets[slot] + index * delta_components;
        for (var component = 0u; component < delta_components; component = component + 1u) {
            value[component] = value[component] + weight * deltas[offset + component];
        }
    }

    if ((imm.flags & FLAG_NORMALIZE3) != 0u) {
        let length3 = length(vec3<f32>(value[0], value[1], value[2]));
        if (length3 > 0.0) {
            value[0] = value[0] / length3;
            value[1] = value[1] / length3;
            value[2] = value[2] / length3;
        }
    }

    if ((imm.flags & FLAG_PRESERVE_LANE3) != 0u && components > 3u) {
        value[3] = buffer_in[base + 3u];
    }

    for (var component = 0u; component < components; component = component + 1u) {
        buffer_out[base + component] = value[component];
    }
}
