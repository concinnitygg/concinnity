//! A uniform buffer a pass binds in a group of its own, written only when its
//! value changed.

use std::num::NonZeroU64;

/// The group an engine program's push constants bind in on WebGPU, as a
/// uniform buffer at binding 0.
pub(super) const PUSH_GROUP: u32 = concinnity_shader::PUSH_CONSTANT_GROUP;

const PUSH_SLOT: usize = PUSH_GROUP as usize;

/// A pipeline's bind group layouts: the `N` `groups` from group 0, then `push`
/// in [`PUSH_GROUP`], any group between them empty.
pub(super) fn with_push<'a, const N: usize>(
    groups: [&'a wgpu::BindGroupLayout; N],
    push: &'a wgpu::BindGroupLayout,
) -> [Option<&'a wgpu::BindGroupLayout>; PUSH_SLOT + 1] {
    const { assert!(N <= PUSH_SLOT, "the groups run into the push group") };
    let mut layouts = [None; PUSH_SLOT + 1];
    for (slot, group) in layouts.iter_mut().zip(groups) {
        *slot = Some(group);
    }
    layouts[PUSH_SLOT] = Some(push);
    layouts
}

/// One `T` as a uniform buffer at binding 0 of its own bind group.
pub(super) struct Uniform<T> {
    layout: wgpu::BindGroupLayout,
    buffer: wgpu::Buffer,
    group: wgpu::BindGroup,
    // What `buffer` holds, so an unchanged value writes nothing.
    written: Option<T>,
}

impl<T: bytemuck::NoUninit> Uniform<T> {
    /// A buffer `label` names, read by the shader stages in `visibility`.
    pub(super) fn new(device: &wgpu::Device, label: &str, visibility: wgpu::ShaderStages) -> Self {
        let size = size_of::<T>() as u64;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(size),
                },
                count: None,
            }],
        });
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        Self {
            layout,
            buffer,
            group,
            written: None,
        }
    }

    /// The layout a pipeline declares the group with.
    pub(super) fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    /// The group a pass binds.
    pub(super) fn group(&self) -> &wgpu::BindGroup {
        &self.group
    }

    /// Take `value` for the next draw, writing it only when it changed.
    pub(super) fn write(&mut self, queue: &wgpu::Queue, value: &T) {
        if changed(self.written.as_ref(), value) {
            queue.write_buffer(&self.buffer, 0, bytemuck::bytes_of(value));
            self.written = Some(*value);
        }
    }
}

// Whether `value` differs, byte for byte, from what was `written`, if anything.
fn changed<T: bytemuck::NoUninit>(written: Option<&T>, value: &T) -> bool {
    written.is_none_or(|written| bytemuck::bytes_of(written) != bytemuck::bytes_of(value))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_new_value_is_written() {
        assert!(changed(None, &1.0_f32));
        assert!(!changed(Some(&1.0_f32), &1.0));
        assert!(changed(Some(&1.0_f32), &2.0));
    }
}
