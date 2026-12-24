//! Render pipeline states: what a pipeline draws with and into, and the one
//! place Metal builds it.
#![deny(unsafe_op_in_unsafe_fn)]

use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::post::device::PostBlend;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlendFactor, MTLBlendOperation, MTLDevice, MTLFunction, MTLPixelFormat,
    MTLRenderPipelineColorAttachmentDescriptor, MTLRenderPipelineDescriptor,
    MTLRenderPipelineState, MTLVertexDescriptor,
};

// How a fragment's color meets what its target holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::metal) enum Blend {
    // Overwrite.
    Opaque,
    // `dst + src`.
    Additive,
    // `src + (1 - src.a) * dst`.
    PremultipliedOver,
    // `src.a * src + (1 - src.a) * dst`, alpha included.
    AlphaOver,
    // `AlphaOver` for the color, and `PremultipliedOver` for the alpha, which
    // then holds the coverage the layers add up to.
    CoverageOver,
    // `max(src, dst)`.
    Max,
}

impl From<PostBlend> for Blend {
    fn from(blend: PostBlend) -> Self {
        match blend {
            PostBlend::Replace => Self::Opaque,
            PostBlend::Additive => Self::Additive,
            PostBlend::PremultipliedOver => Self::PremultipliedOver,
        }
    }
}

impl Blend {
    // The operation and the factors `[source color, source alpha, destination]`,
    // or `None` for no blending.
    fn terms(self) -> Option<(MTLBlendOperation, [MTLBlendFactor; 3])> {
        const ONE: MTLBlendFactor = MTLBlendFactor::One;
        const ALPHA: MTLBlendFactor = MTLBlendFactor::SourceAlpha;
        const REST: MTLBlendFactor = MTLBlendFactor::OneMinusSourceAlpha;
        match self {
            Self::Opaque => None,
            Self::Additive => Some((MTLBlendOperation::Add, [ONE, ONE, ONE])),
            Self::PremultipliedOver => Some((MTLBlendOperation::Add, [ONE, ONE, REST])),
            Self::AlphaOver => Some((MTLBlendOperation::Add, [ALPHA, ALPHA, REST])),
            Self::CoverageOver => Some((MTLBlendOperation::Add, [ALPHA, ONE, REST])),
            Self::Max => Some((MTLBlendOperation::Max, [ONE, ONE, ONE])),
        }
    }

    fn apply(self, target: &MTLRenderPipelineColorAttachmentDescriptor) {
        let Some((operation, [color, alpha, destination])) = self.terms() else {
            target.setBlendingEnabled(false);
            return;
        };
        target.setBlendingEnabled(true);
        target.setRgbBlendOperation(operation);
        target.setAlphaBlendOperation(operation);
        target.setSourceRGBBlendFactor(color);
        target.setSourceAlphaBlendFactor(alpha);
        target.setDestinationRGBBlendFactor(destination);
        target.setDestinationAlphaBlendFactor(destination);
    }
}

// A render pipeline over its stages. `new` gives a single-sample pipeline with
// no target, depth or vertex stream, so a site states only what it adds.
#[derive(Clone, Copy)]
pub(in crate::metal) struct RenderPso<'a> {
    pub vertex: &'a ProtocolObject<dyn MTLFunction>,
    // `None` for a depth-only pipeline.
    pub fragment: Option<&'a ProtocolObject<dyn MTLFunction>>,
    // `None` for a vertex stage that reads no stream.
    pub vertex_layout: Option<&'a MTLVertexDescriptor>,
    pub samples: u32,
    // The color targets, by slot.
    pub targets: &'a [(MTLPixelFormat, Blend)],
    pub depth: Option<MTLPixelFormat>,
    // Whether an indirect command buffer may set the pipeline.
    pub indirect: bool,
    // Names the pipeline in errors.
    pub label: &'a str,
}

impl<'a> RenderPso<'a> {
    pub(in crate::metal) fn new(
        vertex: &'a ProtocolObject<dyn MTLFunction>,
        fragment: Option<&'a ProtocolObject<dyn MTLFunction>>,
        label: &'a str,
    ) -> Self {
        Self {
            vertex,
            fragment,
            vertex_layout: None,
            samples: 1,
            targets: &[],
            depth: None,
            indirect: false,
            label,
        }
    }

    pub(in crate::metal) fn build(
        &self,
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> RenderResult<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
        let desc = MTLRenderPipelineDescriptor::new();
        desc.setVertexDescriptor(self.vertex_layout);
        desc.setVertexFunction(Some(self.vertex));
        desc.setFragmentFunction(self.fragment);
        desc.setRasterSampleCount(self.samples as usize);
        for (slot, (format, blend)) in self.targets.iter().enumerate() {
            // SAFETY: a pipeline's few targets are all within the descriptor's color slots.
            let target = unsafe { desc.colorAttachments().objectAtIndexedSubscript(slot) };
            target.setPixelFormat(*format);
            blend.apply(&target);
        }
        if let Some(depth) = self.depth {
            desc.setDepthAttachmentPixelFormat(depth);
        }
        desc.setSupportIndirectCommandBuffers(self.indirect);
        device
            .newRenderPipelineStateWithDescriptor_error(&desc)
            .map_err(|e| {
                RenderError::ShaderCompile(format!("{} pipeline state: {e:?}", self.label))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_alpha_tells_coverage_over_from_alpha_over() {
        let (_, [color, alpha, rest]) = Blend::CoverageOver.terms().expect("it blends");
        let (_, [over_color, over_alpha, over_rest]) = Blend::AlphaOver.terms().expect("it blends");
        assert_eq!((color, rest), (over_color, over_rest));
        assert_eq!(alpha, MTLBlendFactor::One);
        assert_eq!(over_alpha, MTLBlendFactor::SourceAlpha);
    }
}
