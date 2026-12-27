//! A layer the host draws in the scene itself, with pipelines of its own: a surface SolidCraft has no
//! vertex format for (a displaced grid, a field, a simulation), lit, cut by the section and
//! depth-tested like the model's solids.
//!
//! The renderer knows nothing of what the layer draws. It gives the layer the scene's shader source,
//! bind groups and depth state once ([`SceneInterface`]), asks it before each frame for the key of
//! what it will draw ([`SceneLayer::prepare`], part of the picture's own key), and calls
//! [`SceneLayer::draw`] after the opaque solids and before anything see-through.
use std::borrow::Cow;

use super::{FACE_BIAS, Frame, GpuTarget, Renderer, Tally, depth_bias, depth_compare, face_push, gl_shader, slope_gain, split_push, with_slope_gain};

/// What a [`SceneLayer`] builds its pipelines from ([`Renderer::scene_interface`]).
pub struct SceneInterface {
    /// The viewport's WGSL, for the layer to append its own to. A layer's vertex stage writes the
    /// viewport's `TOut` (`placed` and `turned` put a scene's point and direction in the world,
    /// `u.vp` projects them) and its pipelines use `fs_tri`, which lights a surface and cuts it by
    /// the section; or it brings its own fragment stage.
    pub shader: Cow<'static, str>,
    /// Bind groups 0 to 2, set when the layer draws. A layer's own is group [`LAYER_GROUP`].
    pub groups: [wgpu::BindGroupLayout; 3],
    /// The colour format, depth format and sample count its pipelines draw into.
    pub target: GpuTarget,
    /// The opaque solids' depth state: tested, written, and pushed back a little so lines lying
    /// on a surface show. `None` when the target has no depth.
    pub depth: Option<wgpu::DepthStencilState>,
    /// The vertex stage's override constants that go with [`SceneInterface::depth`].
    pub constants: Vec<(&'static str, f64)>,
}

/// The bind group left to a layer.
pub const LAYER_GROUP: u32 = 3;

/// What a [`SceneLayer`] is given before each frame.
pub struct LayerFrame<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub frame: &'a Frame,
    /// The view being drawn (see [`Renderer::prepare_view`]); 0 where there is only one.
    pub view: u64,
}

/// Content the host draws among the scene's opaque solids.
pub trait SceneLayer: Send + Sync {
    /// Uploads what `frame` needs and returns the key of what [`SceneLayer::draw`] will draw: the
    /// same key draws the same picture, so a still view is not drawn again. Not called for the
    /// product preview, which leaves the layer out.
    fn prepare(&mut self, frame: &LayerFrame<'_>) -> u64;

    /// Draws into the scene's pass, returning what it drew. The layer may change the pipeline, the
    /// vertex and index buffers and group [`LAYER_GROUP`], and nothing else.
    fn draw(&self, view: u64, pass: &mut wgpu::RenderPass<'static>) -> LayerDraws;
}

/// What a layer drew, for the frame's statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerDraws {
    pub calls: u32,
    pub triangles: u64,
}

impl Renderer {
    /// What a [`SceneLayer`] for this renderer builds its pipelines from.
    pub fn scene_interface(&self, device: &wgpu::Device) -> SceneInterface {
        let backend = device.adapter_info().backend;
        let reversed = self.target.reversed_depth();
        let depth = self.target.depth.map(|format| wgpu::DepthStencilState {
            format,
            depth_write_enabled: Some(true),
            depth_compare: Some(depth_compare(reversed, wgpu::CompareFunction::Less)),
            stencil: Default::default(),
            bias: depth_bias(reversed, with_slope_gain(FACE_BIAS, slope_gain(backend))),
        });
        let (depth, push) = split_push(depth);
        let constants = if push == 0.0 { Vec::new() } else { face_push(push).to_vec() };
        SceneInterface {
            shader: gl_shader::viewport_shader(backend),
            groups: [self.uniform_bgl.layout.clone(), self.access_bgl.clone(), self.ao_bgl.clone()],
            target: self.target,
            depth,
            constants,
        }
    }

    /// Draws `layer` in every later frame's scene, in place of the one before; `None` for none.
    pub fn set_scene_layer(&mut self, layer: Option<Box<dyn SceneLayer>>) {
        self.scene_layer = layer;
    }

    /// Prepares the layer for the view being drawn and mixes its key into the picture's.
    pub(super) fn prepare_scene_layer(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frame: &Frame, key: u64) -> u64 {
        use std::hash::{Hash as _, Hasher as _};
        let view = self.pic_slot;
        let Some(layer) = self.scene_layer.as_mut().filter(|_| !frame.product) else { return key };
        let mut h = std::collections::hash_map::DefaultHasher::new();
        key.hash(&mut h);
        layer.prepare(&LayerFrame { device, queue, frame, view }).hash(&mut h);
        h.finish()
    }

    /// Draws the layer; groups 0 to 2 are the scene's.
    pub(super) fn draw_scene_layer(&self, frame: &Frame, pass: &mut wgpu::RenderPass<'static>, tally: &Tally) {
        if let Some(layer) = self.scene_layer.as_ref().filter(|_| !frame.product) {
            tally.layer(layer.draw(self.pic_slot, pass));
        }
    }
}
