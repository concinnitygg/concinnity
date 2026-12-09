// The device's ID3D12PipelineLibrary, persisted across launches: loaded from
// the runtime cache's per-adapter entry and consulted by every PSO creation.
// Each PSO is stored under a hash of its bytecode, fixed-function state and
// root signature, so any edit simply misses; a stale blob the driver rejects
// is dropped and the launch runs cold. A thread-local, since every PSO build
// funnels through here and a reload reuses the device.

use concinnity_core::math::SaturatingFrom;
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use windows::Win32::Foundation::{
    D3D12_ERROR_ADAPTER_NOT_FOUND, D3D12_ERROR_DRIVER_VERSION_MISMATCH, E_INVALIDARG,
};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_DEPTH_STENCILOP_DESC,
    D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_RENDER_TARGET_BLEND_DESC, D3D12_SHADER_BYTECODE,
    ID3D12Device, ID3D12Device1, ID3D12PipelineLibrary, ID3D12PipelineState, ID3D12RootSignature,
};
use windows::Win32::Graphics::Dxgi::{DXGI_ERROR_UNSUPPORTED, IDXGIAdapter3};
use windows::core::{GUID, Interface, PCWSTR};

// How the library names its pipelines. The entry key carries it, so a library
// written under another naming is never read: its entries would only be dead
// weight, or match a pipeline built for a different desc.
const NAMING: u32 = 2;

// The private-data slot a root signature carries the digest of its serialized
// form in, set where it is built, so a pipeline's name can include it.
static ROOT_DIGEST: GUID = GUID::from_u128(0x6f1d_3c2a_8b47_4e95_a0d2_5c71_9e84_b3f6);

// Bytes of a root signature's digest.
const ROOT_DIGEST_LEN: usize = 32;

thread_local! {
    static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
}

struct State {
    // Declared before `_seed`: D3D12 parses the initial blob in place, so the
    // library must drop before its backing bytes.
    library: ID3D12PipelineLibrary,
    key: String,
    // The blob `CreatePipelineLibrary` parsed in place. Never read from Rust and
    // never replaced: the library keeps reading it for its whole life, so this
    // owns it until the library is gone.
    _seed: Option<Vec<u8>>,
    warm: bool,
}

// Create the adapter's pipeline library, seeded from disk when a blob exists
// and the driver accepts it. No-op when already installed (the `reload_world`
// path, whose successor context reuses the device).
pub(super) fn install(device: &ID3D12Device, adapter: Option<&IDXGIAdapter3>) {
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        if state.is_some() {
            return;
        }
        let Some(adapter) = adapter else {
            return;
        };
        // SAFETY: a property query on a live COM object; it only reads.
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
            return;
        };
        let Ok(device1) = device.cast::<ID3D12Device1>() else {
            tracing::info!("pipeline library: ID3D12Device1 unavailable, PSOs build uncached");
            return;
        };
        let key = entry_key(
            super::agility::version(),
            [desc.VendorId, desc.DeviceId, desc.Revision],
        );
        let mut disk = crate::shader::pipeline_cache::load(&key);
        let mut created = create_library(&device1, disk.as_deref());
        // E_INVALIDARG covers a corrupt blob; the two mismatch codes are a
        // driver update or a GPU swap that kept the entry key. All three drop
        // the blob and retry empty.
        let rejected = matches!(
            &created,
            Err(e) if disk.is_some() && [
                E_INVALIDARG,
                D3D12_ERROR_ADAPTER_NOT_FOUND,
                D3D12_ERROR_DRIVER_VERSION_MISMATCH,
            ].contains(&e.code())
        );
        if rejected {
            tracing::warn!("pipeline library: driver rejected {key}, rebuilding cold");
            crate::shader::pipeline_cache::delete(&key);
            disk = None;
            created = create_library(&device1, None);
        }
        match created {
            Ok(library) => {
                let warm = disk.is_some();
                *state = Some(State {
                    library,
                    key,
                    _seed: disk,
                    warm,
                });
            }
            Err(e) if e.code() == DXGI_ERROR_UNSUPPORTED => {
                tracing::info!(
                    "pipeline library: unsupported by this runtime, PSOs build uncached"
                );
            }
            Err(e) => {
                tracing::warn!("pipeline library: create failed ({e}), PSOs build uncached");
            }
        }
    });
}

// The cache entry for a library built by the Agility runtime of version
// `agility`, or the OS's, for an adapter's vendor, device and revision. A
// runtime refuses a library another wrote, so each keeps its own.
fn entry_key(agility: Option<u32>, [vendor, device, revision]: [u32; 3]) -> String {
    let runtime = agility.map_or_else(|| "os".to_string(), |version| version.to_string());
    format!("dx{NAMING}-{runtime}-{vendor:04x}-{device:04x}-{revision:02x}")
}

fn create_library(
    device1: &ID3D12Device1,
    blob: Option<&[u8]>,
) -> windows::core::Result<ID3D12PipelineLibrary> {
    // SAFETY: the create descriptor and every pointer it borrows are live for the call, and the new
    // COM object lands in a binding that owns it.
    unsafe { device1.CreatePipelineLibrary(blob.unwrap_or(&[])) }
}

// `CreateGraphicsPipelineState` through the library: a stored PSO under this
// desc's derived name loads without a driver compile; a miss creates and
// stores. Timed for the init tally either way.
//
// # Safety
// Same contract as `ID3D12Device::CreateGraphicsPipelineState`.
pub(super) unsafe fn create_graphics(
    device: &ID3D12Device,
    desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
) -> windows::core::Result<ID3D12PipelineState> {
    let started = std::time::Instant::now();
    let result = STATE.with(|state| match &*state.borrow() {
        // SAFETY: the create descriptor and every pointer it borrows are live for the call, and the
        // new COM object lands in a binding that owns it.
        None => unsafe { device.CreateGraphicsPipelineState(desc) },
        Some(state) => {
            let root = root_digest(desc.pRootSignature.as_ref());
            // SAFETY: this fn's own contract is that `desc`'s pointers stay valid
            // for the call, which is exactly what the name hash needs.
            let name = wide(&unsafe { graphics_name(desc, root.as_ref()) });
            // SAFETY: `name` is a NUL-terminated wide buffer live for the call, and this fn's own
            // contract is that `desc`'s pointers stay valid for it.
            let loaded: windows::core::Result<ID3D12PipelineState> = unsafe {
                state
                    .library
                    .LoadGraphicsPipeline(PCWSTR(name.as_ptr()), desc)
            };
            loaded.or_else(|_| {
                // SAFETY: the create descriptor and every pointer it borrows are live for the call,
                // and the new COM object lands in a binding that owns it.
                let pso: ID3D12PipelineState = unsafe { device.CreateGraphicsPipelineState(desc) }?;
                // SAFETY: `name` is a NUL-terminated wide buffer live for the call, and `pso` was
                // just created from this device.
                if let Err(e) = unsafe { state.library.StorePipeline(PCWSTR(name.as_ptr()), &pso) }
                {
                    tracing::warn!("pipeline library: could not store a pipeline: {e}");
                }
                Ok(pso)
            })
        }
    });
    crate::shader::pipeline_cache::note_creation(u64::saturating_from(
        started.elapsed().as_micros(),
    ));
    result
}

// `CreateComputePipelineState` counterpart of [`create_graphics`].
//
// # Safety
// Same contract as `ID3D12Device::CreateComputePipelineState`.
pub(super) unsafe fn create_compute(
    device: &ID3D12Device,
    desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
) -> windows::core::Result<ID3D12PipelineState> {
    let started = std::time::Instant::now();
    let result = STATE.with(|state| match &*state.borrow() {
        // SAFETY: the create descriptor and every pointer it borrows are live for the call, and the
        // new COM object lands in a binding that owns it.
        None => unsafe { device.CreateComputePipelineState(desc) },
        Some(state) => {
            let root = root_digest(desc.pRootSignature.as_ref());
            // SAFETY: this fn's own contract is that `desc`'s pointers stay valid
            // for the call, which is exactly what the name hash needs.
            let name = wide(&unsafe { compute_name(desc, root.as_ref()) });
            // SAFETY: `name` is a NUL-terminated wide buffer live for the call, and this fn's own
            // contract is that `desc`'s pointers stay valid for it.
            let loaded: windows::core::Result<ID3D12PipelineState> = unsafe {
                state
                    .library
                    .LoadComputePipeline(PCWSTR(name.as_ptr()), desc)
            };
            loaded.or_else(|_| {
                // SAFETY: the create descriptor and every pointer it borrows are live for the call,
                // and the new COM object lands in a binding that owns it.
                let pso: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(desc) }?;
                // SAFETY: `name` is a NUL-terminated wide buffer live for the call, and `pso` was
                // just created from this device.
                if let Err(e) = unsafe { state.library.StorePipeline(PCWSTR(name.as_ptr()), &pso) }
                {
                    tracing::warn!("pipeline library: could not store a pipeline: {e}");
                }
                Ok(pso)
            })
        }
    });
    crate::shader::pipeline_cache::note_creation(u64::saturating_from(
        started.elapsed().as_micros(),
    ));
    result
}

// Whether `install` seeded the library from a driver-accepted disk blob;
// names the init tally's disk state.
pub(super) fn disk_state() -> &'static str {
    STATE.with(|state| match &*state.borrow() {
        Some(s) if s.warm => "warm",
        Some(_) => "cold",
        None => "absent",
    })
}

// Hand the library's current contents to the segment, which keeps them only if
// they grew. Called at the end of init (so a crash later in the session cannot
// lose the warm-up) and again from `shutdown`; the segment reaches disk at the
// checkpoint after each.
pub(super) fn serialize() {
    STATE.with(|state| {
        let state = state.borrow();
        let Some(state) = state.as_ref() else {
            return;
        };
        // SAFETY: a property query on the live pipeline library; it only reads.
        let size = unsafe { state.library.GetSerializedSize() };
        if size == 0 {
            return;
        }
        let mut bytes = vec![0u8; size];
        // SAFETY: `bytes` is a live local the `GetSerializedSize` query above sized for the whole
        // blob.
        if unsafe { state.library.Serialize(&mut bytes) }.is_ok() {
            crate::shader::pipeline_cache::store(&state.key, &bytes);
        }
    });
}

// Serialize, then release the library. Called from the Drop of a context that
// still holds its window, never the outgoing context of a successful
// `reload_world`, whose successor keeps the device.
pub(super) fn shutdown() {
    serialize();
    STATE.with(|state| {
        state.borrow_mut().take();
    });
}

fn wide(name: &str) -> Vec<u16> {
    name.encode_utf16().chain(std::iter::once(0)).collect()
}

// Tag `root` with the digest of `serialized`, the blob it was created from, so
// every pipeline built over it is named for it.
pub(super) fn tag_root_signature(root: &ID3D12RootSignature, serialized: &[u8]) {
    let digest: [u8; ROOT_DIGEST_LEN] = Sha256::digest(serialized).into();
    // SAFETY: the GUID and the digest are live locals for the call, and the size names the digest's
    // own length; the object copies the bytes.
    let set = unsafe {
        root.SetPrivateData(
            &raw const ROOT_DIGEST,
            u32::saturating_from(ROOT_DIGEST_LEN),
            Some(digest.as_ptr().cast()),
        )
    };
    if let Err(e) = set {
        tracing::warn!("pipeline library: could not tag a root signature: {e}");
    }
}

// The digest `tag_root_signature` left on `root`, if any.
fn root_digest(root: Option<&ID3D12RootSignature>) -> Option<[u8; ROOT_DIGEST_LEN]> {
    let root = root?;
    let mut digest = [0u8; ROOT_DIGEST_LEN];
    let mut size = u32::saturating_from(ROOT_DIGEST_LEN);
    // SAFETY: the GUID, the size and the digest buffer are live locals for the call, and the size
    // tells the object how many bytes the buffer holds.
    unsafe {
        root.GetPrivateData(
            &raw const ROOT_DIGEST,
            &raw mut size,
            Some(digest.as_mut_ptr().cast()),
        )
    }
    .ok()?;
    (size as usize == ROOT_DIGEST_LEN).then_some(digest)
}

// Fold a root signature's digest into a name's hash: a marker byte first, so a
// desc without one never hashes like the digest's bytes.
fn hash_root(h: &mut Sha256, digest: Option<&[u8; ROOT_DIGEST_LEN]>) {
    match digest {
        Some(d) => {
            h.update([1u8]);
            h.update(d);
        }
        None => h.update([0u8]),
    }
}

// The library name for a graphics desc built over a root signature of digest
// `root`: a hash over the stage bytecode, every fixed-function discriminator
// the backend varies and the root signature, so any change to shaders, state
// or bindings is a different name and misses rather than loading a PSO built
// for others.
//
// # Safety
//
// `desc`'s raw pointers must be valid: each stage's `pShaderBytecode` must
// address `BytecodeLength` bytes, and `pInputElementDescs`, when non-null, must
// address `NumElements` descriptors whose `SemanticName`s are NUL-terminated.
unsafe fn graphics_name(
    desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    root: Option<&[u8; ROOT_DIGEST_LEN]>,
) -> String {
    let mut h = Sha256::new();
    hash_root(&mut h, root);
    for stage in [&desc.VS, &desc.PS, &desc.DS, &desc.HS, &desc.GS] {
        // SAFETY: the caller guarantees each stage's pointer and length agree.
        unsafe { hash_bytecode(&mut h, stage) };
    }
    hash_u32s(
        &mut h,
        &[
            desc.BlendState.AlphaToCoverageEnable.0.cast_unsigned(),
            desc.BlendState.IndependentBlendEnable.0.cast_unsigned(),
            desc.SampleMask,
        ],
    );
    for rt in &desc.BlendState.RenderTarget {
        hash_blend(&mut h, rt);
    }
    hash_u32s(
        &mut h,
        &[
            desc.RasterizerState.FillMode.0.cast_unsigned(),
            desc.RasterizerState.CullMode.0.cast_unsigned(),
            desc.RasterizerState.FrontCounterClockwise.0.cast_unsigned(),
            desc.RasterizerState.DepthBias.cast_unsigned(),
            desc.RasterizerState.DepthBiasClamp.to_bits(),
            desc.RasterizerState.SlopeScaledDepthBias.to_bits(),
            desc.RasterizerState.DepthClipEnable.0.cast_unsigned(),
            desc.RasterizerState.MultisampleEnable.0.cast_unsigned(),
            desc.RasterizerState.AntialiasedLineEnable.0.cast_unsigned(),
            desc.RasterizerState.ForcedSampleCount,
            desc.RasterizerState.ConservativeRaster.0.cast_unsigned(),
            desc.DepthStencilState.DepthEnable.0.cast_unsigned(),
            desc.DepthStencilState.DepthWriteMask.0.cast_unsigned(),
            desc.DepthStencilState.DepthFunc.0.cast_unsigned(),
            desc.DepthStencilState.StencilEnable.0.cast_unsigned(),
            u32::from(desc.DepthStencilState.StencilReadMask),
            u32::from(desc.DepthStencilState.StencilWriteMask),
        ],
    );
    hash_stencil_op(&mut h, &desc.DepthStencilState.FrontFace);
    hash_stencil_op(&mut h, &desc.DepthStencilState.BackFace);
    hash_u32s(&mut h, &[desc.InputLayout.NumElements]);
    if !desc.InputLayout.pInputElementDescs.is_null() {
        // SAFETY: the caller's contract is that a non-null `pInputElementDescs` addresses
        // `NumElements` descriptors, and the null case is filtered out above.
        let elements = unsafe {
            std::slice::from_raw_parts(
                desc.InputLayout.pInputElementDescs,
                desc.InputLayout.NumElements as usize,
            )
        };
        for e in elements {
            if !e.SemanticName.is_null() {
                let semantic =
                    // SAFETY: the caller's contract is that a non-null `SemanticName` is NUL-
                    // terminated, and it stays live for the copy this makes.
                    unsafe { std::ffi::CStr::from_ptr(e.SemanticName.0.cast()) }.to_bytes();
                h.update((semantic.len() as u64).to_le_bytes());
                h.update(semantic);
            }
            hash_u32s(
                &mut h,
                &[
                    e.SemanticIndex,
                    e.Format.0.cast_unsigned(),
                    e.InputSlot,
                    e.AlignedByteOffset,
                    e.InputSlotClass.0.cast_unsigned(),
                    e.InstanceDataStepRate,
                ],
            );
        }
    }
    hash_u32s(
        &mut h,
        &[
            desc.IBStripCutValue.0.cast_unsigned(),
            desc.PrimitiveTopologyType.0.cast_unsigned(),
            desc.NumRenderTargets,
        ],
    );
    for format in &desc.RTVFormats {
        hash_u32s(&mut h, &[format.0.cast_unsigned()]);
    }
    hash_u32s(
        &mut h,
        &[
            desc.DSVFormat.0.cast_unsigned(),
            desc.SampleDesc.Count,
            desc.SampleDesc.Quality,
            desc.NodeMask,
            desc.Flags.0.cast_unsigned(),
        ],
    );
    format!("g{}", truncated(h.finalize()))
}

// The library name for a compute desc built over a root signature of digest
// `root`: the kernel bytecode and the root signature are the identity.
//
// # Safety
//
// `desc.CS.pShaderBytecode` must address `BytecodeLength` bytes.
unsafe fn compute_name(
    desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
    root: Option<&[u8; ROOT_DIGEST_LEN]>,
) -> String {
    let mut h = Sha256::new();
    hash_root(&mut h, root);
    // SAFETY: the caller guarantees the kernel bytecode pointer and length agree.
    unsafe { hash_bytecode(&mut h, &desc.CS) };
    hash_u32s(&mut h, &[desc.NodeMask, desc.Flags.0.cast_unsigned()]);
    format!("c{}", truncated(h.finalize()))
}

// First 16 digest bytes as lowercase hex: ample collision margin for a few
// hundred names, half the string churn in the library's name table.
fn truncated(digest: sha2::digest::Output<Sha256>) -> String {
    hex::encode(&digest[..16])
}

// # Safety
//
// `bytecode.pShaderBytecode`, when non-null, must address `BytecodeLength` bytes.
unsafe fn hash_bytecode(h: &mut Sha256, bytecode: &D3D12_SHADER_BYTECODE) {
    h.update((bytecode.BytecodeLength as u64).to_le_bytes());
    if !bytecode.pShaderBytecode.is_null() && bytecode.BytecodeLength > 0 {
        // SAFETY: the caller's contract is that a non-null `pShaderBytecode` addresses
        // `BytecodeLength` bytes.
        h.update(unsafe {
            std::slice::from_raw_parts(
                bytecode.pShaderBytecode.cast::<u8>(),
                bytecode.BytecodeLength,
            )
        });
    }
}

fn hash_u32s(h: &mut Sha256, values: &[u32]) {
    for value in values {
        h.update(value.to_le_bytes());
    }
}

fn hash_blend(h: &mut Sha256, rt: &D3D12_RENDER_TARGET_BLEND_DESC) {
    hash_u32s(
        h,
        &[
            rt.BlendEnable.0.cast_unsigned(),
            rt.LogicOpEnable.0.cast_unsigned(),
            rt.SrcBlend.0.cast_unsigned(),
            rt.DestBlend.0.cast_unsigned(),
            rt.BlendOp.0.cast_unsigned(),
            rt.SrcBlendAlpha.0.cast_unsigned(),
            rt.DestBlendAlpha.0.cast_unsigned(),
            rt.BlendOpAlpha.0.cast_unsigned(),
            rt.LogicOp.0.cast_unsigned(),
            u32::from(rt.RenderTargetWriteMask),
        ],
    );
}

fn hash_stencil_op(h: &mut Sha256, op: &D3D12_DEPTH_STENCILOP_DESC) {
    hash_u32s(
        h,
        &[
            op.StencilFailOp.0.cast_unsigned(),
            op.StencilDepthFailOp.0.cast_unsigned(),
            op.StencilPassOp.0.cast_unsigned(),
            op.StencilFunc.0.cast_unsigned(),
        ],
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT,
    };

    fn graphics_desc(vs: &[u8], ps: &[u8]) -> D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            VS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: vs.as_ptr().cast(),
                BytecodeLength: vs.len(),
            },
            PS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: ps.as_ptr().cast(),
                BytecodeLength: ps.len(),
            },
            ..Default::default()
        }
    }

    #[test]
    fn each_runtime_and_adapter_has_its_own_entry() {
        let adapter = [0x10de, 0x2684, 0xa1];
        let os = entry_key(None, adapter);
        assert_ne!(os, entry_key(Some(619), adapter));
        assert_ne!(entry_key(Some(619), adapter), entry_key(Some(620), adapter));
        assert_ne!(os, entry_key(None, [0x10de, 0x2684, 0xa2]));
    }

    // Every desc these tests hash is built from slices that outlive the call, so
    // the pointers `graphics_name` / `compute_name` walk are valid.
    fn name_of(desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC) -> String {
        // SAFETY: the desc borrows caller-owned slices live for the call, and its
        // input layout is left null.
        unsafe { graphics_name(desc, None) }
    }

    fn compute_name_of(desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC) -> String {
        // SAFETY: the desc borrows a caller-owned kernel slice live for the call.
        unsafe { compute_name(desc, None) }
    }

    #[test]
    fn the_name_is_stable_for_identical_descs() {
        let (vs, ps) = ([1u8, 2, 3], [4u8, 5]);
        assert_eq!(
            name_of(&graphics_desc(&vs, &ps)),
            name_of(&graphics_desc(&vs, &ps))
        );
    }

    #[test]
    fn every_discriminator_changes_the_name() {
        let (vs, ps) = ([1u8, 2, 3], [4u8, 5]);
        let base = name_of(&graphics_desc(&vs, &ps));
        assert_ne!(base, name_of(&graphics_desc(&[9u8], &ps)), "vs");
        assert_ne!(base, name_of(&graphics_desc(&vs, &[9u8])), "ps");

        let mut rtv = graphics_desc(&vs, &ps);
        rtv.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
        assert_ne!(base, name_of(&rtv), "rtv format");

        let mut dsv = graphics_desc(&vs, &ps);
        dsv.DSVFormat = DXGI_FORMAT_D32_FLOAT;
        assert_ne!(base, name_of(&dsv), "dsv format");

        let mut msaa = graphics_desc(&vs, &ps);
        msaa.SampleDesc.Count = 4;
        assert_ne!(base, name_of(&msaa), "sample count");

        let mut blend = graphics_desc(&vs, &ps);
        blend.BlendState.RenderTarget[0].BlendEnable = true.into();
        assert_ne!(base, name_of(&blend), "blend");
    }

    #[test]
    fn bytecode_boundaries_cannot_be_confused() {
        // Without length prefixes ("ab", "c") and ("a", "bc") would collide.
        assert_ne!(
            name_of(&graphics_desc(b"ab", b"c")),
            name_of(&graphics_desc(b"a", b"bc"))
        );
    }

    #[test]
    fn the_root_signature_changes_the_name() {
        let (vs, ps) = ([1u8, 2, 3], [4u8, 5]);
        let desc = graphics_desc(&vs, &ps);
        let (a, b) = ([1u8; ROOT_DIGEST_LEN], [2u8; ROOT_DIGEST_LEN]);
        // SAFETY: the desc borrows caller-owned slices live for the call, and its
        // input layout is left null.
        let named = |root| unsafe { graphics_name(&desc, root) };
        assert_ne!(named(Some(&a)), named(Some(&b)));
        assert_ne!(named(Some(&a)), named(None));
        assert_eq!(named(Some(&a)), named(Some(&a)));

        let kernel = [7u8, 7, 7];
        let compute = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: kernel.as_ptr().cast(),
                BytecodeLength: kernel.len(),
            },
            ..Default::default()
        };
        // SAFETY: the desc borrows a caller-owned kernel slice live for the call.
        let kernel_named = |root| unsafe { compute_name(&compute, root) };
        assert_ne!(kernel_named(Some(&a)), kernel_named(Some(&b)));
    }

    #[test]
    fn compute_and_graphics_names_never_collide() {
        let kernel = [7u8, 7, 7];
        let compute = compute_name_of(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: kernel.as_ptr().cast(),
                BytecodeLength: kernel.len(),
            },
            ..Default::default()
        });
        assert!(compute.starts_with('c'));
        assert!(name_of(&graphics_desc(&kernel, &[])).starts_with('g'));
    }
}
