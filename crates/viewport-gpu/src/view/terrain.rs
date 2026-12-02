//! Terrains: opaque surfaces drawn from a heightmap (a CAM stock being cut, a relief), lit and
//! depth-tested like the model's solids.
//!
//! The heights live in an `R32Float` texture; nothing else is uploaded. The vertex shader makes
//! the grid from the vertex index (two triangles per cell, one instance for the top and one for
//! the bottom), reads each corner's height, and works out the normal from its neighbours. A
//! height at or below the terrain's `bottom` is empty: the top of a cell is drawn where any of its
//! corners holds material (the empty corners drop to the bottom, which makes the walls), its
//! bottom where all of them do. A host that changes a few heights says which rectangles changed
//! since the version the renderer holds, and only those are uploaded.
//!
//! A terrain may be given an outline ([`TerrainOutline`]): a rectangle, and closed rings inside
//! which it is drawn (even-odd). The cells the outline crosses are cut along it on the CPU into an
//! edge mesh, with walls standing on the outline (see `outline`); the shader draws the cells wholly
//! inside from the grid as before, and places the edge mesh's vertices on the surface from the
//! same heights. The mesh depends on the outline alone: changing heights never rebuilds it.
//!
//! A terrain whose colour is not opaque is drawn as one see-through layer: its depth first (no
//! colour), then its colour blended where it is that nearest surface, so it never shows through
//! itself, and what lies behind it (a tool inside a stock) shows dimmed.
use std::collections::HashMap;
use std::sync::Arc;

use super::Tally;

mod outline;

/// The terrain's part of the viewport shader: appended to it, it uses its uniform (`u`), its
/// vertex output (`TOut`) and its placement (`placed`, `turned`). Group 3 is the terrain's own.
pub const SOURCE: &str = r#"
struct Terrain {
    // From the grid's frame (x, y along the cells from the first one, z the height) to the world:
    // a rigid move (rotation or reflection and translation), so it also turns normals.
    m: mat4x4<f32>,
    // x, y: the cell's size; z: the bottom (a height at or below it is empty)
    cell: vec4<f32>,
    // x, y: the heights across and along; z: 1 when an outline's mask says which cells are drawn
    size: vec4<u32>,
    // straight sRGB
    color: vec4<f32>,
};
@group(3) @binding(0) var<uniform> terrain: Terrain;
@group(3) @binding(1) var terrain_heights: texture_2d<f32>;
// One per cell: 0 outside the outline, 1 wholly inside (drawn from the grid), 2 on its edge
// (drawn from the edge mesh). Read only when `size.z` is 1.
@group(3) @binding(2) var terrain_mask: texture_2d<u32>;

/// The height at grid point (i, j), the nearest edge's outside the grid, never below the bottom.
fn terrain_height(i: i32, j: i32) -> f32 {
    let last = vec2<i32>(i32(terrain.size.x) - 1, i32(terrain.size.y) - 1);
    let h = textureLoad(terrain_heights, clamp(vec2<i32>(i, j), vec2<i32>(0), last), 0).r;
    return max(h, terrain.cell.z);
}

/// The surface's normal at grid point (i, j), not normalized: from its neighbours' heights.
fn terrain_normal(i: i32, j: i32) -> vec3<f32> {
    let dx = terrain_height(i + 1, j) - terrain_height(i - 1, j);
    let dy = terrain_height(i, j + 1) - terrain_height(i, j - 1);
    return vec3<f32>(-dx / (2.0 * terrain.cell.x), -dy / (2.0 * terrain.cell.y), 1.0);
}

/// Two triangles per cell, the cells row by row; instance 0 is the top, 1 the bottom.
@vertex
fn vs_terrain(@builtin(vertex_index) index: u32, @builtin(instance_index) side: u32) -> TOut {
    let across = max(terrain.size.x, 2u) - 1u;
    let cell = index / 6u;
    let k = index % 6u;
    let qx = i32(cell % across);
    let qy = i32(cell / across);
    // Corners (0,0) (1,0) (1,1), then (0,0) (1,1) (0,1).
    let i = qx + select(0, 1, k == 1u || k == 2u || k == 4u);
    let j = qy + select(0, 1, k == 2u || k == 4u || k == 5u);
    let bottom = terrain.cell.z;
    let corners = vec4<f32>(terrain_height(qx, qy), terrain_height(qx + 1, qy), terrain_height(qx + 1, qy + 1), terrain_height(qx, qy + 1));
    // With an outline, only the cells wholly inside it: the edge mesh draws those it crosses.
    let whole = terrain.size.z == 0u || textureLoad(terrain_mask, vec2<i32>(qx, qy), 0).r == 1u;
    let top_drawn = whole && max(max(corners.x, corners.y), max(corners.z, corners.w)) > bottom;
    let bottom_drawn = whole && min(min(corners.x, corners.y), min(corners.z, corners.w)) > bottom;
    var o: TOut;
    o.c = terrain.color;
    o.h = 0u;
    if ((side == 0u && !top_drawn) || (side == 1u && !bottom_drawn)) {
        // Outside the clip volume: the triangle is dropped.
        o.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        o.n = vec3<f32>(0.0, 0.0, 1.0);
        o.wp = vec3<f32>(0.0);
        return o;
    }
    var z = bottom;
    var normal = vec3<f32>(0.0, 0.0, -1.0);
    if (side == 0u) {
        z = terrain_height(i, j);
        normal = terrain_normal(i, j);
    }
    let local = vec4<f32>(f32(i) * terrain.cell.x, f32(j) * terrain.cell.y, z, 1.0);
    let wp = placed((terrain.m * local).xyz);
    o.pos = u.vp * vec4<f32>(wp, 1.0);
    o.n = turned(normalize((terrain.m * vec4<f32>(normal, 0.0)).xyz));
    o.wp = wp;
    return o;
}

struct TerrainVertex {
    // In grid points: point (i, j) at (i, j).
    @location(0) p: vec2<f32>,
    // A wall's outward normal.
    @location(1) n: vec2<f32>,
    // 0 on the surface, 1 at the bottom, 2 a wall's top, 3 its foot.
    @location(2) kind: u32,
};

/// The edge mesh: each vertex on the grid triangle under it (corners (0,0) (1,0) (1,1) where
/// x ≥ y in its cell, else (0,0) (1,1) (0,1)), its height and normal blended from that triangle's
/// corners as the grid's own triangles are, so the two meet without a seam.
@vertex
fn vs_terrain_mesh(v: TerrainVertex) -> TOut {
    let q = floor(v.p);
    let f = v.p - q;
    let qx = i32(q.x);
    let qy = i32(q.y);
    // Barycentric weights of the corners, exact at a corner itself: (0,0) (1,1) (0,1) by default.
    var w = vec3<f32>(1.0 - f.y, f.x, f.y - f.x);
    var b = vec2<i32>(1, 1);
    var c = vec2<i32>(0, 1);
    if (f.x >= f.y) {
        w = vec3<f32>(1.0 - f.x, f.x - f.y, f.y);
        b = vec2<i32>(1, 0);
        c = vec2<i32>(1, 1);
    }
    let surface = w.x * terrain_height(qx, qy) + w.y * terrain_height(qx + b.x, qy + b.y) + w.z * terrain_height(qx + c.x, qy + c.y);
    let bottom = terrain.cell.z;
    var z = bottom;
    var normal = vec3<f32>(0.0, 0.0, -1.0);
    if (v.kind == 0u) {
        z = surface;
        normal = w.x * normalize(terrain_normal(qx, qy)) + w.y * normalize(terrain_normal(qx + b.x, qy + b.y)) + w.z * normalize(terrain_normal(qx + c.x, qy + c.y));
    } else if (v.kind >= 2u) {
        normal = vec3<f32>(v.n, 0.0);
        if (v.kind == 2u) {
            z = surface;
        }
    }
    let local = vec4<f32>(v.p.x * terrain.cell.x, v.p.y * terrain.cell.y, z, 1.0);
    let wp = placed((terrain.m * local).xyz);
    var o: TOut;
    o.c = terrain.color;
    o.h = 0u;
    o.pos = u.vp * vec4<f32>(wp, 1.0);
    o.n = turned(normalize((terrain.m * vec4<f32>(normal, 0.0)).xyz));
    o.wp = wp;
    return o;
}
"#;

/// Bytes of the terrain's uniform (`Terrain` in [`SOURCE`]).
const UNIFORM_SIZE: u64 = 64 + 16 + 16 + 16;

/// Where a terrain is drawn, in its grid's points (point (i, j) at (i, j)): inside `extent`
/// (`[low, high]` corners) and, when `rings` are given, inside them by the even-odd rule (a ring
/// inside another is a hole). Each ring is a closed polyline, its last point joined to its first;
/// rings must not cross. Walls stand on this outline, from the bottom to the surface; points
/// outside the grid take the nearest edge point's height.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainOutline {
    pub extent: [[f64; 2]; 2],
    pub rings: Vec<Vec<[f64; 2]>>,
}

/// A terrain to draw: a heightmap on a regular grid, placed in the world.
#[derive(Clone)]
pub struct GpuTerrain {
    pub id: u64,
    /// Changes whenever a height changes.
    pub version: u64,
    /// The version [`GpuTerrain::changed`] counts from: when the renderer holds that version, it
    /// uploads only the changed rectangles; otherwise every height.
    pub base: u64,
    /// The rectangles (`[x, y, width, height]`, in grid points) changed since `base`.
    pub changed: Vec<[u32; 4]>,
    /// Grid points across (x) and along (y): at least 2 × 2.
    pub size: [u32; 2],
    /// The heights, row by row (x fastest), `size[0] * size[1]` of them.
    pub heights: Arc<Vec<f32>>,
    /// The distance between grid points along x and y.
    pub cell: [f32; 2],
    /// A height at or below it is empty (no material).
    pub bottom: f32,
    /// Column-major, from the grid's frame (point (i, j) at (i·cell, j·cell, height)) to the
    /// world: a rigid move, reflections allowed.
    pub transform: [[f32; 4]; 4],
    /// Straight sRGB, 0..1; an alpha under 1 draws it see-through.
    pub color: [f32; 4],
    /// Where it is drawn, when not wherever it holds material. A new one (another `Arc`)
    /// rebuilds the edge mesh; the same one is kept, whatever the heights do.
    pub outline: Option<Arc<TerrainOutline>>,
}

impl GpuTerrain {
    fn valid(&self) -> bool {
        let [w, h] = self.size;
        w >= 2 && h >= 2 && self.heights.len() == (w as usize) * (h as usize)
    }

    /// What the drawn picture depends on (see `frame_key`).
    pub fn hash_into(&self, h: &mut impl std::hash::Hasher) {
        use std::hash::Hash as _;
        self.id.hash(h);
        self.version.hash(h);
        self.size.hash(h);
        self.cell.map(f32::to_bits).hash(h);
        self.bottom.to_bits().hash(h);
        self.transform.iter().flatten().for_each(|v| v.to_bits().hash(h));
        self.color.map(f32::to_bits).hash(h);
        self.outline.as_ref().map(Arc::as_ptr).hash(h);
    }
}

struct Held {
    version: u64,
    size: [u32; 2],
    texture: wgpu::Texture,
    uniform: wgpu::Buffer,
    bind: wgpu::BindGroup,
    /// The cells' mask: one per cell with an outline, else a single unread texel.
    mask: wgpu::Texture,
    /// The outline the edge mesh was built from, and the mesh with its vertex count.
    outline: Option<(Arc<TerrainOutline>, Option<wgpu::Buffer>, u32)>,
}

/// The terrains' pipeline and the textures of those drawn.
pub(super) struct Terrains {
    pipeline: wgpu::RenderPipeline,
    /// See-through terrains: their depth alone, then their colour where that depth is theirs.
    depth_only: wgpu::RenderPipeline,
    blended: wgpu::RenderPipeline,
    /// The same three for the edge meshes.
    mesh: [wgpu::RenderPipeline; 3],
    layout: wgpu::BindGroupLayout,
    held: HashMap<u64, Held>,
}

impl Terrains {
    /// `scene_layout` is group 0 (the viewport's uniform and palette); `depth` is the opaque
    /// solids' depth state, `equal` the same with an equal test and no write.
    pub(super) fn new(
        device: &wgpu::Device,
        module: &wgpu::ShaderModule,
        scene_layout: &wgpu::BindGroupLayout,
        format: wgpu::TextureFormat,
        samples: u32,
        depth: Option<wgpu::DepthStencilState>,
        equal: Option<wgpu::DepthStencilState>,
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sc_terrain"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(UNIFORM_SIZE),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let empty = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("sc_terrain_none"), entries: &[] });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sc_terrain"),
            bind_group_layouts: &[Some(scene_layout), Some(&empty), Some(&empty), Some(&layout)],
            immediate_size: 0,
        });
        let vertex = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 8, shader_location: 1 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 16, shader_location: 2 },
        ];
        let mesh_buffers = [Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<outline::Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &vertex,
        })];
        let pipeline =
            |label: &str, depth: Option<wgpu::DepthStencilState>, blend: Option<wgpu::BlendState>, write: wgpu::ColorWrites, mesh: bool| {
                let (entry, buffers): (&str, &[Option<wgpu::VertexBufferLayout>]) =
                    if mesh { ("vs_terrain_mesh", &mesh_buffers) } else { ("vs_terrain", &[]) };
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState { module, entry_point: Some(entry), buffers, compilation_options: Default::default() },
                    primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                    depth_stencil: depth,
                    multisample: wgpu::MultisampleState { count: samples.max(1), mask: !0, alpha_to_coverage_enabled: false },
                    fragment: Some(wgpu::FragmentState {
                        module,
                        // Lit and cut by a section like the model's solids.
                        entry_point: Some("fs_tri"),
                        targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: write })],
                        compilation_options: Default::default(),
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            };
        Self {
            pipeline: pipeline("sc_terrain", depth.clone(), None, wgpu::ColorWrites::ALL, false),
            depth_only: pipeline("sc_terrain_depth", depth.clone(), None, wgpu::ColorWrites::empty(), false),
            blended: pipeline("sc_terrain_blended", equal.clone(), Some(wgpu::BlendState::ALPHA_BLENDING), wgpu::ColorWrites::ALL, false),
            mesh: [
                pipeline("sc_terrain_mesh", depth.clone(), None, wgpu::ColorWrites::ALL, true),
                pipeline("sc_terrain_mesh_depth", depth, None, wgpu::ColorWrites::empty(), true),
                pipeline("sc_terrain_mesh_blended", equal, Some(wgpu::BlendState::ALPHA_BLENDING), wgpu::ColorWrites::ALL, true),
            ],
            layout,
            held: HashMap::new(),
        }
    }

    /// Uploads what changed: new terrains whole, known ones by their changed rectangles (whole
    /// when the renderer does not hold their base version); drops the terrains no longer drawn.
    pub(super) fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, terrains: &[GpuTerrain], max_texture: u32) {
        self.held.retain(|id, _| terrains.iter().any(|t| t.id == *id && t.valid()));
        for t in terrains.iter().filter(|t| t.valid()) {
            let [w, h] = t.size;
            if w > max_texture || h > max_texture {
                log::warn!("terrain {} of {w} × {h} exceeds the device's {max_texture} texture side", t.id);
                self.held.remove(&t.id);
                continue;
            }
            let whole = match self.held.get(&t.id) {
                Some(held) if held.size == t.size && held.outline.is_some() == t.outline.is_some() => {
                    if held.version == t.version {
                        None
                    } else {
                        Some(held.version != t.base)
                    }
                }
                _ => {
                    self.held.insert(t.id, Self::hold(device, &self.layout, t));
                    Some(true)
                }
            };
            let Some(held) = self.held.get_mut(&t.id) else { continue };
            let mut uniform = Vec::with_capacity(UNIFORM_SIZE as usize);
            for v in t.transform.iter().flatten().chain(&[t.cell[0], t.cell[1], t.bottom, 0.0]) {
                uniform.extend_from_slice(&v.to_le_bytes());
            }
            for v in [w, h, u32::from(t.outline.is_some()), 0] {
                uniform.extend_from_slice(&v.to_le_bytes());
            }
            for v in t.color {
                uniform.extend_from_slice(&v.to_le_bytes());
            }
            queue.write_buffer(&held.uniform, 0, &uniform);
            match whole {
                None => {}
                Some(true) => upload(queue, &held.texture, t, [0, 0, w, h]),
                Some(false) => {
                    for &rect in &t.changed {
                        upload(queue, &held.texture, t, rect);
                    }
                }
            }
            held.version = t.version;
            // The edge mesh and the mask follow the outline alone.
            if let Some(new) = &t.outline
                && !held.outline.as_ref().is_some_and(|(old, _, _)| Arc::ptr_eq(old, new))
            {
                let built = outline::build(new, t.size);
                let [cx, cy] = [(w - 1).max(1), (h - 1).max(1)];
                if built.mask.len() == (cx * cy) as usize {
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &held.mask,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        &built.mask,
                        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(cx), rows_per_image: Some(cy) },
                        wgpu::Extent3d { width: cx, height: cy, depth_or_array_layers: 1 },
                    );
                }
                let count = built.vertices.len() as u32;
                let buffer = (count > 0).then(|| {
                    let mut bytes = Vec::with_capacity(built.vertices.len() * std::mem::size_of::<outline::Vertex>());
                    for v in &built.vertices {
                        for x in v.p.iter().chain(&v.n) {
                            bytes.extend_from_slice(&x.to_le_bytes());
                        }
                        bytes.extend_from_slice(&v.kind.to_le_bytes());
                    }
                    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("sc_terrain_mesh"),
                        size: bytes.len() as u64,
                        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    queue.write_buffer(&buffer, 0, &bytes);
                    buffer
                });
                held.outline = Some((Arc::clone(new), buffer, count));
            }
        }
    }

    fn hold(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, t: &GpuTerrain) -> Held {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sc_terrain_heights"),
            size: wgpu::Extent3d { width: t.size[0], height: t.size[1], depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sc_terrain"),
            size: UNIFORM_SIZE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let view = texture.create_view(&Default::default());
        // One texel per cell with an outline; a single one, never read, without.
        let mask_size = if t.outline.is_some() { [(t.size[0] - 1).max(1), (t.size[1] - 1).max(1)] } else { [1, 1] };
        let mask = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sc_terrain_mask"),
            size: wgpu::Extent3d { width: mask_size[0], height: mask_size[1], depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mask_view = mask.create_view(&Default::default());
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sc_terrain"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&mask_view) },
            ],
        });
        Held { version: u64::MAX, size: t.size, texture, uniform, bind, mask, outline: None }
    }

    /// Draws the terrains (group 0 must be set to the scene's bind).
    pub(super) fn draw(&self, pass: &mut wgpu::RenderPass<'static>, terrains: &[GpuTerrain], tally: &Tally) {
        for t in terrains {
            let Some(held) = self.held.get(&t.id) else { continue };
            let cells = (t.size[0] - 1) * (t.size[1] - 1);
            pass.set_bind_group(3, &held.bind, &[]);
            let passes: &[(&wgpu::RenderPipeline, &wgpu::RenderPipeline)] = if t.color[3] < 1.0 {
                &[(&self.depth_only, &self.mesh[1]), (&self.blended, &self.mesh[2])]
            } else {
                &[(&self.pipeline, &self.mesh[0])]
            };
            for (grid, mesh) in passes {
                pass.set_pipeline(grid);
                pass.draw(0..cells * 6, 0..2);
                tally.triangles(cells * 6, 2);
                if let Some((_, Some(buffer), count)) = &held.outline {
                    pass.set_pipeline(mesh);
                    pass.set_vertex_buffer(0, buffer.slice(..));
                    pass.draw(0..*count, 0..1);
                    tally.triangles(*count, 1);
                }
            }
        }
    }
}

/// Uploads the heights of `rect` (`[x, y, width, height]`, clamped to the grid).
fn upload(queue: &wgpu::Queue, texture: &wgpu::Texture, t: &GpuTerrain, rect: [u32; 4]) {
    let [w, h] = t.size;
    let [x, y, rw, rh] = rect;
    let (x, y) = (x.min(w), y.min(h));
    let (rw, rh) = (rw.min(w - x), rh.min(h - y));
    if rw == 0 || rh == 0 {
        return;
    }
    let mut bytes = Vec::with_capacity((rw * rh * 4) as usize);
    for row in y..y + rh {
        let start = (row * w + x) as usize;
        for v in &t.heights[start..start + rw as usize] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d { x, y, z: 0 }, aspect: wgpu::TextureAspect::All },
        &bytes,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * rw), rows_per_image: Some(rh) },
        wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_terrain_shader_validates_with_the_viewport_shader() {
        let source = format!("{}\n{}\n{}", super::super::SHADER, crate::pbr::SOURCE, SOURCE);
        let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty()).validate(&module).unwrap();
        let uniform = module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some("Terrain")).unwrap().1;
        let naga::TypeInner::Struct { span, .. } = &uniform.inner else { panic!("Terrain is a uniform struct") };
        assert_eq!(u64::from(*span), UNIFORM_SIZE);
    }

    #[test]
    fn a_terrain_needs_a_whole_grid_and_its_key_follows_its_heights() {
        let mut t = GpuTerrain {
            id: 1,
            version: 1,
            base: 0,
            changed: Vec::new(),
            size: [2, 2],
            heights: Arc::new(vec![0.0; 4]),
            cell: [1.0, 1.0],
            bottom: -1.0,
            transform: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            color: [0.5, 0.5, 0.5, 1.0],
            outline: None,
        };
        assert!(t.valid());
        let key = |t: &GpuTerrain| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            t.hash_into(&mut h);
            std::hash::Hasher::finish(&h)
        };
        let before = key(&t);
        t.version = 2;
        assert_ne!(key(&t), before);
        t.size = [3, 2];
        assert!(!t.valid());
    }
}
