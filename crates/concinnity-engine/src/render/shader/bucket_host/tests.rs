use super::*;
use crate::components::ShaderSource;
use crate::render::backend::error::RenderError;
use crate::render::backend::init::WorldShader;
use crate::render::shader::world_pipelines::{BucketPlan, GrassVariants};
use alloc::string::{String, ToString};
use alloc::vec;
use core::cell::RefCell;

// A pair by the programs it was built from.
#[derive(Debug, Clone, PartialEq)]
struct Pair {
    programs: String,
    prepass: bool,
    variant: SurfaceVariant,
}

impl BucketPair for Pair {
    fn has_prepass(&self) -> bool {
        self.prepass
    }

    fn variant(&self) -> SurfaceVariant {
        self.variant
    }
}

struct Host {
    default: String,
    buckets: WorldPipelines<Pair>,
    // The bucket whose pair fails to build.
    broken: Option<usize>,
    // Whether a pair built now gets its pre-pass.
    prepass: bool,
    retired: RefCell<Vec<Pair>>,
}

impl BucketHost for Host {
    type Pair = Pair;

    fn buckets(&self) -> &WorldPipelines<Pair> {
        &self.buckets
    }

    fn buckets_mut(&mut self) -> &mut WorldPipelines<Pair> {
        &mut self.buckets
    }

    fn prepared_pair(&self, prepared: PreparedPipelines) -> Option<Pair> {
        prepared.downcast()
    }

    fn build_pair(
        &self,
        bucket: usize,
        programs: &ShaderPrograms,
        variant: SurfaceVariant,
    ) -> RenderResult<Pair> {
        if self.broken == Some(bucket) {
            return Err(RenderError::Other("does not build".to_string()));
        }
        Ok(Pair {
            prepass: self.prepass,
            ..pair(&programs.name, variant)
        })
    }

    fn replace_default(
        &mut self,
        programs: &ShaderPrograms,
        prepared: Option<Pair>,
    ) -> RenderResult<()> {
        let pair = match prepared {
            Some(pair) => pair,
            None => self.build_pair(0, programs, SurfaceVariant::Plain)?,
        };
        self.default = pair.programs;
        Ok(())
    }

    fn retire_pair(&self, displaced: Pair) {
        self.retired.borrow_mut().push(displaced);
    }

    fn worker_builder(&self) -> Arc<dyn PipelineBuilder> {
        unreachable!("no test builds on a worker")
    }
}

fn pair(programs: &str, variant: SurfaceVariant) -> Pair {
    Pair {
        programs: programs.to_string(),
        prepass: true,
        variant,
    }
}

fn programs(name: &str) -> ShaderPrograms {
    ShaderPrograms {
        name: name.to_string(),
        vertex: None,
        fragment: ShaderSource {
            path: String::new(),
            text: String::new(),
        },
        params: Vec::new(),
        programs: Vec::new(),
    }
}

// The default Shader and two more. Shaders 0 and 1 have grass variants, in
// buckets 3..5 and 5..7. Shader 1 waits on its scene.
fn host() -> Host {
    let shader = |grass, deferred| WorldShader {
        programs: None,
        deferred,
        grass,
    };
    let plan = BucketPlan::new(&[
        shader(GrassVariants::Grass, false),
        shader(GrassVariants::Grass, true),
        shader(GrassVariants::None, false),
    ])
    .unwrap();
    let buckets = WorldPipelines::build(&plan, |_, source| {
        RenderResult::Ok(pair("old", source.variant))
    });
    Host {
        default: "old".to_string(),
        buckets: buckets.unwrap(),
        broken: None,
        prepass: true,
        retired: RefCell::default(),
    }
}

// What each bucket past the default holds, by its programs.
fn held(host: &Host) -> Vec<Option<&str>> {
    (1..host.buckets.bucket_count())
        .map(|b| host.buckets.get(b).map(|p| p.programs.as_str()))
        .collect()
}

const OLD: Option<&str> = Some("old");
const NEW: Option<&str> = Some("new");

#[test]
fn a_shader_installs_and_evicts_with_its_variants() {
    let mut h = host();
    assert_eq!(held(&h), [None, OLD, OLD, OLD, None, None]);
    install_shader(&mut h, 1, &programs("new"), None).unwrap();
    assert_eq!(held(&h), [NEW, OLD, OLD, OLD, NEW, NEW]);
    for bucket in 1..h.buckets.bucket_count() {
        assert_eq!(
            h.buckets.get(bucket).unwrap().variant,
            h.buckets.variant(bucket)
        );
    }
    assert!(h.retired.borrow().is_empty());
    evict_shader(&mut h, 1);
    assert_eq!(held(&h), [None, OLD, OLD, OLD, None, None]);
    assert_eq!(h.retired.borrow().len(), 3);
}

#[test]
fn installing_over_a_live_shader_retires_what_it_held() {
    let mut h = host();
    install_shader(&mut h, 2, &programs("new"), None).unwrap();
    assert_eq!(held(&h)[1], NEW);
    assert_eq!(*h.retired.borrow(), [pair("old", SurfaceVariant::Plain)]);
}

#[test]
fn a_prepared_pair_installs_only_as_the_variant_the_bucket_draws() {
    let install = |variant| {
        let mut h = host();
        let prepared = PreparedPipelines::new(pair("prepared", variant));
        install_shader(&mut h, 1, &programs("new"), Some(prepared)).unwrap();
        h.buckets.get(1).unwrap().programs.clone()
    };
    assert_eq!(install(SurfaceVariant::Plain), "prepared");
    assert_eq!(install(SurfaceVariant::Canopy), "new");
}

// A variant that fails to build, or would lose its pre-pass, keeps the whole
// family as it was.
#[test]
fn a_failed_build_changes_nothing() {
    let mut h = host();
    h.broken = Some(6);
    assert!(install_shader(&mut h, 1, &programs("new"), None).is_err());
    h.broken = Some(4);
    assert!(update_shader(&mut h, 0, &programs("new"), None).is_err());
    h.broken = None;
    h.prepass = false;
    assert!(update_shader(&mut h, 0, &programs("new"), None).is_err());
    assert!(update_shader(&mut h, 2, &programs("new"), None).is_err());
    assert_eq!(h.default, "old");
    assert_eq!(held(&h), [None, OLD, OLD, OLD, None, None]);
    assert!(h.retired.borrow().is_empty());
}

#[test]
fn an_update_replaces_only_what_is_installed() {
    let mut h = host();
    let absent = update_shader(&mut h, 1, &programs("new"), None).unwrap();
    assert_eq!(absent, PipelineSwap::NotResident);
    assert_eq!(held(&h), [None, OLD, OLD, OLD, None, None]);
    let default = update_shader(&mut h, 0, &programs("new"), None).unwrap();
    assert_eq!(default, PipelineSwap::Swapped);
    assert_eq!(h.default, "new");
    assert_eq!(held(&h), [None, OLD, NEW, NEW, None, None]);
    assert_eq!(h.retired.borrow().len(), 2);
}

#[test]
fn a_bucket_outside_the_table_is_refused() {
    let mut h = host();
    assert!(install_shader(&mut h, 0, &programs("new"), None).is_err());
    assert!(install_shader(&mut h, 7, &programs("new"), None).is_err());
    assert!(update_shader(&mut h, 7, &programs("new"), None).is_err());
    evict_shader(&mut h, 7);
    assert!(h.retired.borrow().is_empty());
}

#[test]
fn a_template_rebuild_swaps_every_installed_pair_or_none() {
    let mut h = host();
    let without_prepass = rebuild_installed(&h.buckets, |_, live| {
        Ok(Pair {
            prepass: false,
            ..live.clone()
        })
    });
    assert!(without_prepass.is_err());
    let rebuilt = rebuild_installed(&h.buckets, |_, live| Ok(pair("new", live.variant))).unwrap();
    assert_eq!(
        rebuilt.iter().map(|(b, _)| *b).collect::<Vec<_>>(),
        vec![2, 3, 4]
    );
    evict_shader(&mut h, 2);
    h.retired.borrow_mut().clear();
    swap_rebuilt(&mut h, rebuilt);
    assert_eq!(held(&h), [None, None, NEW, NEW, None, None]);
    assert_eq!(h.retired.borrow().len(), 2);
}
