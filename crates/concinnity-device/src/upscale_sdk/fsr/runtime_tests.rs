//! `FfxContext` against a fake `ffx_api` runtime whose answers each test sets.

use std::cell::RefCell;
use std::ffi::CStr;

use super::*;

const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

// What the fake runtime answers, and what it saw.
struct Runtime {
    create: ffxReturnCode_t,
    configure: ffxReturnCode_t,
    phase_count: (ffxReturnCode_t, i32),
    offset: ffxReturnCode_t,
    dispatch: ffxReturnCode_t,
    offset_indices: Vec<i32>,
    // Whether each dispatch bound a reactive mask, and whether it reset.
    dispatches: Vec<(bool, bool)>,
    destroyed: usize,
    // Calls that broke the `ffx_api` contract. A fake cannot panic across its
    // C boundary, so it records them here and fails the call instead.
    violations: Vec<String>,
}

impl Default for Runtime {
    fn default() -> Self {
        Self {
            create: FFX_API_RETURN_OK,
            configure: FFX_API_RETURN_OK,
            phase_count: (FFX_API_RETURN_OK, 16),
            offset: FFX_API_RETURN_OK,
            dispatch: FFX_API_RETURN_OK,
            offset_indices: Vec::new(),
            dispatches: Vec::new(),
            destroyed: 0,
            violations: Vec::new(),
        }
    }
}

thread_local! {
    static RUNTIME: RefCell<Runtime> = RefCell::new(Runtime::default());
}

fn runtime<T>(f: impl FnOnce(&mut Runtime) -> T) -> T {
    RUNTIME.with(|r| f(&mut r.borrow_mut()))
}

const FAILED: ffxReturnCode_t = 3;

// Whether `ok` holds, recording `what` as a violation when it does not.
fn holds(ok: bool, what: impl FnOnce() -> String) -> bool {
    if !ok {
        runtime(|r| r.violations.push(what()));
    }
    ok
}

// Fails the test, once its body is done, on any violation the runtime saw.
struct Checked;

impl Drop for Checked {
    fn drop(&mut self) {
        let violations = runtime(|r| std::mem::take(&mut r.violations));
        if !std::thread::panicking() {
            assert!(violations.is_empty(), "{violations:?}");
        }
    }
}

unsafe extern "C" fn create(
    context: *mut ffxContext,
    desc: *mut ffxApiHeader,
    _: *const ffxAllocationCallbacks,
) -> ffxReturnCode_t {
    // SAFETY: `FfxContext::create` passes a live description.
    let desc = unsafe { &*desc };
    if !holds(!desc.p_next.is_null(), || "create chain ends early".into()) {
        return FAILED;
    }
    // SAFETY: the chain's next link is non-null, so a live description.
    let next = unsafe { &*desc.p_next };
    let chained = desc.ty == FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE
        && next.ty == FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE_VERSION;
    if !holds(chained, || {
        format!("create chain {:#x} -> {:#x}", desc.ty, next.ty)
    }) {
        return FAILED;
    }
    let rc = runtime(|r| r.create);
    if rc == FFX_API_RETURN_OK {
        // SAFETY: `context` is the caller's live out-parameter.
        unsafe { *context = ptr::dangling_mut::<c_void>() };
    }
    rc
}

unsafe extern "C" fn destroy(
    context: *mut ffxContext,
    _: *const ffxAllocationCallbacks,
) -> ffxReturnCode_t {
    // SAFETY: `context` points at the caller's live handle.
    let handle = unsafe { *context };
    if !holds(!handle.is_null(), || "destroy of a null context".into()) {
        return FAILED;
    }
    runtime(|r| r.destroyed += 1);
    FFX_API_RETURN_OK
}

unsafe extern "C" fn configure(_: *mut ffxContext, desc: *const ffxApiHeader) -> ffxReturnCode_t {
    // SAFETY: the caller passes a live description.
    let desc = unsafe { &*desc };
    let debug = desc.ty == FFX_API_CONFIGURE_DESC_TYPE_GLOBALDEBUG;
    if !holds(debug, || format!("configure of {:#x}", desc.ty)) {
        return FAILED;
    }
    runtime(|r| r.configure)
}

unsafe extern "C" fn query(_: *mut ffxContext, desc: *mut ffxApiHeader) -> ffxReturnCode_t {
    // SAFETY: the caller passes a live description.
    let ty = unsafe { (*desc).ty };
    match ty {
        FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTERPHASECOUNT => {
            // SAFETY: the header names this description type.
            let desc = unsafe { &*desc.cast::<ffxQueryDescUpscaleGetJitterPhaseCount>() };
            let (rc, count) = runtime(|r| r.phase_count);
            // SAFETY: the out-pointer borrows the caller's live local.
            unsafe { *desc.out_phase_count = count };
            rc
        }
        FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTEROFFSET => {
            // SAFETY: the header names this description type.
            let desc = unsafe { &*desc.cast::<ffxQueryDescUpscaleGetJitterOffset>() };
            // SAFETY: the out-pointers borrow the caller's live locals.
            unsafe { *desc.out_x = 0.25 };
            // SAFETY: as above.
            unsafe { *desc.out_y = -0.25 };
            runtime(|r| {
                r.offset_indices.push(desc.index);
                r.offset
            })
        }
        other => {
            holds(false, || format!("query of {other:#x}"));
            FAILED
        }
    }
}

unsafe extern "C" fn dispatch(_: *mut ffxContext, desc: *const ffxApiHeader) -> ffxReturnCode_t {
    // SAFETY: the caller passes a live description.
    let ty = unsafe { (*desc).ty };
    if !holds(ty == FFX_API_DISPATCH_DESC_TYPE_UPSCALE, || {
        format!("dispatch of {ty:#x}")
    }) {
        return FAILED;
    }
    // SAFETY: the header names the upscale dispatch description.
    let desc = unsafe { &*desc.cast::<ffxDispatchDescUpscale>() };
    runtime(|r| {
        r.dispatches
            .push((!desc.reactive.resource.is_null(), desc.reset));
        r.dispatch
    })
}

// The fake runtime's exports, but for `missing`.
struct Library {
    missing: Option<&'static CStr>,
}

impl SdkLibrary for Library {
    fn symbol(&self, name: &CStr) -> Option<*const c_void> {
        if self.missing == Some(name) {
            return None;
        }
        let create: PfnFfxCreateContext = create;
        let destroy: PfnFfxDestroyContext = destroy;
        let configure: PfnFfxConfigure = configure;
        let query: PfnFfxQuery = query;
        let dispatch: PfnFfxDispatch = dispatch;
        Some(match name.to_bytes() {
            b"ffxCreateContext" => create as *const c_void,
            b"ffxDestroyContext" => destroy as *const c_void,
            b"ffxConfigure" => configure as *const c_void,
            b"ffxQuery" => query as *const c_void,
            b"ffxDispatch" => dispatch as *const c_void,
            _ => return None,
        })
    }
}

const EXPORTS: [&CStr; 5] = [
    c"ffxCreateContext",
    c"ffxDestroyContext",
    c"ffxConfigure",
    c"ffxQuery",
    c"ffxDispatch",
];

fn extent() -> UpscaleExtent {
    UpscaleExtent::resolve((1280, 720), 0.5)
}

fn create_with(missing: Option<&'static CStr>) -> Option<FfxContext<Library>> {
    let mut backend = ffxApiHeader::new(0x0100_0003);
    // SAFETY: the fake runtime reads no further than the descriptions' headers.
    unsafe { FfxContext::create(Library { missing }, &mut backend, extent(), "test") }
}

fn created() -> FfxContext<Library> {
    create_with(None).expect("the fake runtime creates a context")
}

fn handles(reactive: *mut c_void) -> FfxDispatchHandles {
    let texture = ptr::dangling_mut::<c_void>();
    FfxDispatchHandles {
        command_list: texture,
        color: texture,
        depth: texture,
        motion_vectors: texture,
        reactive,
        output: texture,
    }
}

fn dispatch_frame(context: &FfxContext<Library>, reactive: *mut c_void) -> RenderResult<()> {
    let camera = UpscaleCamera::new([0.1, -0.1], 0.0, 0.1, 1.0, 1.0, IDENTITY);
    // SAFETY: the fake runtime only reads the description's scalars and
    // compares the reactive handle against null.
    unsafe { context.dispatch(handles(reactive), camera) }
}

#[test]
fn a_runtime_missing_any_entry_point_makes_no_context() {
    let _checked = Checked;
    for missing in EXPORTS {
        assert!(create_with(Some(missing)).is_none(), "without {missing:?}");
    }
}

#[test]
fn a_refused_create_makes_no_context() {
    let _checked = Checked;
    runtime(|r| r.create = FAILED);
    assert!(create_with(None).is_none());
    assert_eq!(runtime(|r| r.destroyed), 0);
}

#[test]
fn a_context_takes_the_runtimes_jitter_phase_count() {
    let _checked = Checked;
    runtime(|r| r.configure = FAILED);
    let context = created();
    assert_eq!(context.jitter_phase_count, 16);
    assert_eq!(context.extent(), extent());
}

#[test]
fn a_failed_or_empty_phase_count_falls_back() {
    let _checked = Checked;
    for answer in [(FAILED, 16), (FFX_API_RETURN_OK, 0)] {
        runtime(|r| r.phase_count = answer);
        assert_eq!(
            created().jitter_phase_count,
            FALLBACK_JITTER_PHASE_COUNT,
            "{answer:?}"
        );
    }
}

#[test]
fn jitter_wraps_the_frame_index_into_the_phase_count() {
    let _checked = Checked;
    let context = created();
    assert_eq!(context.jitter_offset(17), [0.25, -0.25]);
    context.jitter_offset(u32::MAX);
    assert_eq!(runtime(|r| r.offset_indices.clone()), [1, 15]);

    runtime(|r| r.offset = FAILED);
    assert_eq!(context.jitter_offset(3), [0.0, 0.0]);
}

#[test]
fn dispatch_resets_first_and_on_request_and_binds_a_written_mask() {
    let _checked = Checked;
    let context = created();
    let mask = ptr::dangling_mut::<c_void>();
    dispatch_frame(&context, ptr::null_mut()).expect("dispatch");
    dispatch_frame(&context, mask).expect("dispatch");
    context.request_history_reset();
    dispatch_frame(&context, mask).expect("dispatch");
    assert_eq!(
        runtime(|r| r.dispatches.clone()),
        [(false, true), (true, false), (true, true)]
    );
}

#[test]
fn a_failed_dispatch_is_an_error() {
    let _checked = Checked;
    let context = created();
    runtime(|r| r.dispatch = FAILED);
    let error = dispatch_frame(&context, ptr::null_mut()).expect_err("refused");
    assert!(error.to_string().contains("returned 3"), "{error}");
}

#[test]
fn a_context_is_destroyed_once() {
    let _checked = Checked;
    let mut context = created();
    context.destroy();
    context.destroy();
    drop(context);
    assert_eq!(runtime(|r| r.destroyed), 1);

    drop(created());
    assert_eq!(runtime(|r| r.destroyed), 2);
}
