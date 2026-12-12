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
        Host::MacosArm64 => return deps_release(&DXC, host),
    };
    Source {
        url: format!("{DXC_REPO}/releases/download/v{}/{asset}", DXC.release),
        keep: Some(keep),
    }
}

// The archive the concinnitygg/deps release of `component` holds for `host`,
// which holds only what is vendored.
fn deps_release(component: &Component, host: Host) -> Source {
    let tag = format!("{}-{}", component.name, component.release);
    Source {
        url: format!(
            "{DEPS_REPO}/releases/download/{tag}/{tag}-{}.tar.xz",
            host.slug()
        ),
        keep: None,
    }
}

/// Tint, Dawn's shader compiler, which translates the SPIR-V dxc writes for
/// WebGPU into WGSL.
///
/// Dawn publishes no release of its command-line tool, so every host takes the
/// build the concinnitygg/deps repository made from one pinned Dawn commit,
/// named by that commit's date. The license link names the commit.
pub(crate) const TINT: Component = Component {
    name: "tint",
    release: "2026.11.30",
    summary: "Dawn's Tint, which translates WebGPU shaders to WGSL",
    hosts: &[Host::LinuxX64, Host::MacosArm64],
    source: |host| deps_release(&TINT, host),
    payload: |_| "bin/tint",
    sha256: Some(&[
        (
            Host::LinuxX64,
            "37d368777e4de010cc5587121ddd09b4643974513f2d6b596de017d7bf086de8",
        ),
        (
            Host::MacosArm64,
            "5e29e3a73dc857e48b447c7c2f5c75bbc4a361825d6d06abc899d08b8bad23f4",
        ),
    ]),
    // Tint reports no version.
    tool: false,
    strip: &[],
    runtime: &[],
    notices: &[],
    licenses: &[License {
        name: "BSD 3-Clause License (Dawn)",
        url: "https://github.com/google/dawn/blob/edffdfe2e0882c95187a0db7f5c3b26e3fa8ddda/LICENSE",
        agreement: false,
    }],
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_host_downloads_pinned_shader_tools() {
        for tool in [&DXC, &TINT] {
            for &host in tool.hosts {
                assert!(tool.pinned_digest(host).is_some(), "{}", host.slug());
            }
        }
    }

    #[test]
    fn a_mac_downloads_dxc_from_the_deps_release() {
        let Source { url, keep } = dxc_source(Host::MacosArm64);
        assert_eq!(
            url,
            "https://github.com/concinnitygg/deps/releases/download/dxc-1.9.2607/\
             dxc-1.9.2607-macos-aarch64.tar.xz"
        );
        assert!(keep.is_none());
    }

    #[test]
    fn tint_downloads_from_the_deps_release() {
        for &host in TINT.hosts {
            let Source { url, keep } = (TINT.source)(host);
            assert_eq!(
                url,
                format!(
                    "https://github.com/concinnitygg/deps/releases/download/tint-2026.11.30/\
                     tint-2026.11.30-{}.tar.xz",
                    host.slug()
                )
            );
            assert!(keep.is_none());
        }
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
            if let Source {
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
