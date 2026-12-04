
# Bindless Renderer

A real-time renderer written in Rust using WebGPU (wgpu) with WGSL shaders, featuring bindless resource management, PBR materials with diffuse/normal/MRAO maps, and a modern rasterization pipeline. Skeletal skinning and vertex morph target (blend shape) animation are both GPU-driven.

## TODO LIST:

Short term:
- [x] Rework asset GPU upload path;
- [x] Add vertex morph target (blend shape) animation, including `mesh.weights` base shapes;
- [ ] Improve skeletal animation quality (frame rates, runtime switching, etc.);
- [ ] Better bindless resource management (generation based handle, etc.)
- [ ] Rework frame structure and related borrowings.

Long term:
- [ ] Introduce a proper render graph (may not be worth it, since current passes are very simple);
- [ ] Fancier ligthing and shadow rendering;
- [ ] Dynamic vertex format matching with Naga.
