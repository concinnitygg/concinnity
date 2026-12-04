//! Bind groups as the scene's passes declare them: each binding's number, the
//! stages that read it and what it holds, from which the layout follows.

/// What one binding holds.
pub(super) enum Entry<'a> {
    /// A buffer, or a range of one.
    Buffer(wgpu::BufferBindingType, wgpu::BufferBinding<'a>),
    /// A texture view of a sample type and dimension.
    Texture(
        wgpu::TextureSampleType,
        wgpu::TextureViewDimension,
        &'a wgpu::TextureView,
    ),
    /// A storage texture view of a format, with its access.
    StorageTexture(
        wgpu::StorageTextureAccess,
        wgpu::TextureFormat,
        &'a wgpu::TextureView,
    ),
    /// A sampler.
    Sampler(wgpu::SamplerBindingType, &'a wgpu::Sampler),
}

impl<'a> Entry<'a> {
    /// The whole of `buffer`, read as `ty`.
    pub(super) fn buffer(ty: wgpu::BufferBindingType, buffer: &'a wgpu::Buffer) -> Self {
        Self::Buffer(ty, buffer.as_entire_buffer_binding())
    }

    /// How a layout declares the binding.
    pub(super) fn ty(&self) -> wgpu::BindingType {
        match self {
            Self::Buffer(ty, _) => wgpu::BindingType::Buffer {
                ty: *ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            Self::Texture(sample_type, view_dimension, _) => wgpu::BindingType::Texture {
                sample_type: *sample_type,
                view_dimension: *view_dimension,
                multisampled: false,
            },
            Self::StorageTexture(access, format, _) => wgpu::BindingType::StorageTexture {
                access: *access,
                format: *format,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            Self::Sampler(ty, _) => wgpu::BindingType::Sampler(*ty),
        }
    }

    fn resource(&self) -> wgpu::BindingResource<'a> {
        match self {
            Self::Buffer(_, binding) => wgpu::BindingResource::Buffer(binding.clone()),
            Self::Texture(.., view) | Self::StorageTexture(.., view) => {
                wgpu::BindingResource::TextureView(view)
            }
            Self::Sampler(_, sampler) => wgpu::BindingResource::Sampler(sampler),
        }
    }
}

/// A bind group of `entries`, each its binding number, the stages that read it
/// and what it holds, with the layout it makes.
pub(super) fn group(
    device: &wgpu::Device,
    label: &str,
    entries: &[(u32, wgpu::ShaderStages, Entry<'_>)],
) -> (wgpu::BindGroupLayout, wgpu::BindGroup) {
    let layout = layout(device, label, entries);
    let group = bind(device, label, &layout, entries);
    (layout, group)
}

// The layout `group` makes for `entries`.
fn layout(
    device: &wgpu::Device,
    label: &str,
    entries: &[(u32, wgpu::ShaderStages, Entry<'_>)],
) -> wgpu::BindGroupLayout {
    let types: Vec<_> = entries
        .iter()
        .map(|(binding, visibility, entry)| (*binding, *visibility, entry.ty()))
        .collect();
    layout_of(device, label, &types)
}

/// A layout of `entries`, each its binding number, the stages that read it
/// and how it is declared.
pub(super) fn layout_of(
    device: &wgpu::Device,
    label: &str,
    entries: &[(u32, wgpu::ShaderStages, wgpu::BindingType)],
) -> wgpu::BindGroupLayout {
    let layout_entries: Vec<wgpu::BindGroupLayoutEntry> = entries
        .iter()
        .map(|&(binding, visibility, ty)| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty,
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &layout_entries,
    })
}

/// A bind group of `entries` in `layout`, which declares each as [`group`]
/// would.
pub(super) fn bind(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    entries: &[(u32, wgpu::ShaderStages, Entry<'_>)],
) -> wgpu::BindGroup {
    let group_entries: Vec<wgpu::BindGroupEntry<'_>> = entries
        .iter()
        .map(|(binding, _, entry)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: entry.resource(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &group_entries,
    })
}
