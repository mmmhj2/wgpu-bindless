@group(0) @binding(0)
var bindless_textures_2d : binding_array<texture_2d<f32>, 512>;
@group(0) @binding(1)
var bindless_textures_2d_array : binding_array<texture_2d_array<f32>, 64>;
@group(0) @binding(2)
var bindless_textures_3d : binding_array<texture_3d<f32>, 64>;
@group(0) @binding(3)
var bindless_textures_cube : binding_array<texture_cube<f32>, 64>;
@group(0) @binding(4)
var bindless_texture_depth : binding_array<texture_depth_2d, 64>;

@group(0) @binding(5)
var bindless_samplers : binding_array<sampler, 128>;
