//! The tools a development run and an export compile with: the shader compiler
//! every engine shader goes through, and the translator a WebGPU build takes
//! its SPIR-V through to WGSL.

use super::component::{Component, License, Source};
use super::host::Host;

/// The DirectX Shader Compiler every engine shader compiles through.
///
/// One release for every host, since the SPIR-V, DXIL and MSL the engine
/// compiles and the runtime shader cache's key are all functions of it. Windows
/// and Linux take Microsoft's release archive, cut to the compiler, the library
/// it loads and the license files. Microsoft publishes no macOS build, so a Mac
/// takes one the concinnitygg/deps repository built from the same tagged
/// commit.
///
/// The compiler validates and signs DXIL with its internal validator. The
/// `dxc` executable loads the separate `dxil` library only when
/// `DXC_DXIL_DLL_PATH` names one (`lib/DxcSupport/dxcapi.extval.cpp` at the
/// pinned commit), so that is not vendored.
///
/// Every copy reports the same commit, which is what the shader cache keys on.
/// The build counter beside it does not agree even between Microsoft's own
/// archives: the Windows one counts the full history, the Linux one a shallow
/// clone, as the deps build does too.
pub(crate) const DXC: Component = Component {
    name: "dxc",
    release: "1.9.2607",
    summary: "Microsoft's DirectX Shader Compiler, which compiles every engine shader",
    hosts: &Host::ALL,
    source: dxc_source,
    payload: |host| {
        if host.is_windows() {
            "bin/x64/dxc.exe"
        } else {
            "bin/dxc"
        }
    },
    sha256: Some(&[
        (
            Host::WindowsX64,
            "a1dfb116ba3eeae6a1582291b53a8e7bf65ad760676bd3194685c8f7367cd241",
        ),
        (
            Host::LinuxX64,
            "55665c87824051ed4774ff3280a79ccbbb7d39243b9736ca5e98222134112d54",
        ),
        (
            Host::MacosArm64,
            "0e0f08ff46f2913bfc6630b19689bb5a0a4df95422ed3835bf0363cf3cc49e2d",
        ),
    ]),
    tool: true,
    strip: &[],
    runtime: &[],
    notices: &[],
    licenses: &[License {
        name: "University of Illinois/NCSA Open Source License (DirectX Shader Compiler)",
        url: "https://github.com/microsoft/DirectXShaderCompiler/blob/v1.9.2607/LICENSE.TXT",
        agreement: false,
    }],
};

const DXC_REPO: &str = "https://github.com/microsoft/DirectXShaderCompiler";

/// Where builds no upstream publishes are released, one release per component
/// version, tagged `<name>-<release>`.
const DEPS_REPO: &str = "https://github.com/concinnitygg/deps";

// Upstream spells one of them LICENCE.
const DXC_LICENSES: &str = "LICEN[CS]E*";

fn dxc_source(host: Host) -> Source {
    // Upstream's asset names follow no scheme from one release to the next.
    // The Linux archive also carries LLVM's tools and static libraries, 1 GB
    // unpacked, so both are cut to the compiler, the library it loads, and the
    // licenses. The deps archive holds only those already.
    let (asset, keep): (&str, &'static [&'static str]) = match host {
        Host::WindowsX64 => (
            "dxc_2026_07_29.zip",
            &["bin/x64/dxc.exe", "bin/x64/dxcompiler.dll", DXC_LICENSES],
        ),
        Host::LinuxX64 => (
            "linux_dxc_2026_07_29.x86_x64.tar.gz",
            &["bin/dxc", "lib/libdxcompiler.so", DXC_LICENSES],
        ),
        Host::MacosArm64 => {
            let tag = format!("{}-{}", DXC.name, DXC.release);
            return Source::Download {
                url: format!(
                    "{DEPS_REPO}/releases/download/{tag}/{tag}-{}.tar.xz",
                    host.slug()
                ),
                keep: None,
            };
        }
    };
    Source::Download {
        url: format!("{DXC_REPO}/releases/download/v{}/{asset}", DXC.release),
        keep: Some(keep),
    }
}

/// Tint, Dawn's shader compiler, which translates the SPIR-V dxc writes for
/// WebGPU into WGSL.
///
/// Dawn publishes no release of its command-line tool, so every host builds it
/// from one pinned Dawn commit (see `source_build::tint`), named by that
/// commit's date.
pub(crate) const TINT: Component = Component {
    name: "tint",
    release: "2026.11.30",
    summary: "Dawn's Tint, which translates WebGPU shaders to WGSL",
    hosts: &[Host::LinuxX64, Host::MacosArm64],
    source: |_| Source::Built,
    payload: |_| "bin/tint",
    sha256: None,
    // Tint reports no version.
    tool: false,
    strip: &[],
    runtime: &[],
    notices: &[],
    licenses: &[],
};

/// The Dawn commit `TINT.release` names.
pub(crate) const TINT_COMMIT: &str = "edffdfe2e0882c95187a0db7f5c3b26e3fa8ddda";
pub(crate) const DAWN_REPO: &str = "https://github.com/google/dawn";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_host_downloads_a_pinned_dxc() {
        for &host in DXC.hosts {
            assert!(!DXC.is_built(host), "{}", host.slug());
            assert!(DXC.pinned_digest(host).is_some(), "{}", host.slug());
        }
    }

    #[test]
    fn a_mac_downloads_dxc_from_the_deps_release() {
        let Source::Download { url, keep } = dxc_source(Host::MacosArm64) else {
            panic!("a Mac builds dxc");
        };
        assert_eq!(
            url,
            "https://github.com/concinnitygg/deps/releases/download/dxc-1.9.2607/\
             dxc-1.9.2607-macos-aarch64.tar.xz"
        );
        assert!(keep.is_none());
    }

    // A license link names the release it was read for, so a bumped pin that
    // forgets its link fails here.
    #[test]
    fn dxc_license_links_name_its_release() {
        for license in DXC.licenses {
            assert!(license.url.contains(DXC.release), "{}", license.url);
        }
    }

    // The compiler signs DXIL itself; the `dxil` library is never loaded.
    #[test]
    fn no_host_vendors_the_dxil_validator() {
        for &host in DXC.hosts {
            if let Source::Download {
                keep: Some(keep), ..
            } = dxc_source(host)
            {
                assert!(
                    keep.iter().all(|member| !member.contains("dxil")),
                    "{}",
                    host.slug()
                );
            }
        }
    }

    #[test]
    fn every_tint_host_builds_it() {
        for &host in TINT.hosts {
            assert!(TINT.is_built(host), "{}", host.slug());
        }
    }

    #[test]
    fn a_vendored_dxc_is_the_one_the_shader_compiler_finds() {
        let Some(host) = Host::current() else {
            return;
        };
        let vendor = tempfile::tempdir().unwrap();
        let exe = DXC
            .install_dir(vendor.path(), host)
            .join((DXC.payload)(host));
        std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
        std::fs::write(&exe, b"").unwrap();
        assert_eq!(concinnity_shader::vendored_dxc(vendor.path()), vec![exe]);
    }
}
