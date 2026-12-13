//! What the machine is, as a person reads it: its operating system and its
//! CPU's model. Each is best-effort, like the other readings here.

/// The operating system and its version, such as "macOS 26.2", "Windows 11
/// 24H2" or "Ubuntu 24.04.1 LTS". The bare OS name when the version cannot be
/// read.
pub fn os_name() -> String {
    imp::os_name().unwrap_or_else(|| bare_os_name(std::env::consts::OS).to_string())
}

/// The CPU's model, such as "Apple M3 Max". `None` when the platform does not
/// report one.
pub fn cpu_name() -> Option<String> {
    imp::cpu_name()
        .map(|name| name.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|name| !name.is_empty())
}

// The name of a target OS, as `std::env::consts::OS` gives it.
fn bare_os_name(os: &str) -> &str {
    match os {
        "macos" => "macOS",
        "windows" => "Windows",
        "linux" => "Linux",
        "ios" => "iOS",
        "android" => "Android",
        other => other,
    }
}

// `PRETTY_NAME` from an os-release file.
#[cfg(any(target_os = "linux", test))]
fn os_release_name(text: &str) -> Option<String> {
    let value = text
        .lines()
        .find_map(|line| line.strip_prefix("PRETTY_NAME="))?
        .trim()
        .trim_matches(|c| c == '"' || c == '\'');
    (!value.is_empty()).then(|| value.to_string())
}

// The first CPU's model from `/proc/cpuinfo`: "model name" on x86, "Model" on
// boards that name the machine instead.
#[cfg(any(target_os = "linux", test))]
fn cpuinfo_model(text: &str) -> Option<String> {
    ["model name", "Model"].iter().find_map(|key| {
        text.lines().find_map(|line| {
            let (name, value) = line.split_once(':')?;
            (name.trim() == *key && !value.trim().is_empty()).then(|| value.trim().to_string())
        })
    })
}

// Windows names its releases from build 22000 on "Windows 11", though the
// registry's product name still says 10.
#[cfg(any(target_os = "windows", test))]
fn windows_name(build: Option<u32>, display_version: Option<&str>) -> String {
    let release = match build {
        Some(build) if build >= 22000 => "Windows 11",
        Some(_) => "Windows 10",
        None => "Windows",
    };
    match display_version {
        Some(version) if !version.is_empty() => format!("{release} {version}"),
        _ => release.to_string(),
    }
}

#[cfg(target_os = "macos")]
mod imp {
    pub(super) fn os_name() -> Option<String> {
        sysctl_string(c"kern.osproductversion").map(|version| format!("macOS {version}"))
    }

    pub(super) fn cpu_name() -> Option<String> {
        sysctl_string(c"machdep.cpu.brand_string")
    }

    // A string sysctl: asked once for its length, then read.
    fn sysctl_string(name: &std::ffi::CStr) -> Option<String> {
        let mut len = 0usize;
        // SAFETY: `name` is NUL-terminated; a null output buffer asks only for
        // the value's length, written to `len`.
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                std::ptr::null_mut(),
                &raw mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc != 0 || len == 0 {
            return None;
        }
        let mut bytes = vec![0u8; len];
        // SAFETY: `bytes` is `len` bytes long, as `len` tells the call.
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                bytes.as_mut_ptr().cast::<libc::c_void>(),
                &raw mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc != 0 {
            return None;
        }
        bytes.truncate(len);
        let text = std::ffi::CStr::from_bytes_until_nul(&bytes).ok()?;
        Some(text.to_string_lossy().into_owned())
    }
}

#[cfg(target_os = "linux")]
mod imp {
    pub(super) fn os_name() -> Option<String> {
        let text = std::fs::read_to_string("/etc/os-release")
            .or_else(|_| std::fs::read_to_string("/usr/lib/os-release"))
            .ok()?;
        super::os_release_name(&text)
    }

    pub(super) fn cpu_name() -> Option<String> {
        super::cpuinfo_model(&std::fs::read_to_string("/proc/cpuinfo").ok()?)
    }
}

#[cfg(target_os = "windows")]
mod imp {
    use windows::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW};
    use windows::core::{PCWSTR, w};

    #[expect(
        clippy::unnecessary_wraps,
        reason = "the reading can fail on the other platforms"
    )]
    pub(super) fn os_name() -> Option<String> {
        let key = w!(r"SOFTWARE\Microsoft\Windows NT\CurrentVersion");
        let build = local_machine_string(key, w!("CurrentBuildNumber"))
            .and_then(|build| build.trim().parse().ok());
        let display = local_machine_string(key, w!("DisplayVersion"));
        Some(super::windows_name(build, display.as_deref()))
    }

    pub(super) fn cpu_name() -> Option<String> {
        local_machine_string(
            w!(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"),
            w!("ProcessorNameString"),
        )
    }

    // A string value under HKEY_LOCAL_MACHINE: asked once for its size, then
    // read.
    fn local_machine_string(key: PCWSTR, value: PCWSTR) -> Option<String> {
        let mut bytes = 0u32;
        // SAFETY: `key` and `value` are NUL-terminated wide literals; with no
        // data buffer the call only writes the value's size to `bytes`.
        unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                key,
                value,
                RRF_RT_REG_SZ,
                None,
                None,
                Some(&raw mut bytes),
            )
        }
        .ok()
        .ok()?;
        let mut wide = vec![0u16; (bytes as usize).div_ceil(2)];
        // SAFETY: `wide` holds `bytes` bytes, as `bytes` tells the call, and
        // RRF_RT_REG_SZ refuses any value that is not a string.
        unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                key,
                value,
                RRF_RT_REG_SZ,
                None,
                Some(wide.as_mut_ptr().cast()),
                Some(&raw mut bytes),
            )
        }
        .ok()
        .ok()?;
        let end = wide.iter().position(|&c| c == 0).unwrap_or(wide.len());
        Some(String::from_utf16_lossy(&wide[..end]))
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
mod imp {
    pub(super) fn os_name() -> Option<String> {
        None
    }

    pub(super) fn cpu_name() -> Option<String> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_os_has_a_name() {
        assert!(!os_name().is_empty());
    }

    #[test]
    fn an_unknown_target_keeps_its_own_name() {
        assert_eq!(bare_os_name("macos"), "macOS");
        assert_eq!(bare_os_name("freebsd"), "freebsd");
    }

    #[test]
    fn os_release_gives_its_pretty_name() {
        let text = "NAME=\"Ubuntu\"\nPRETTY_NAME=\"Ubuntu 24.04.1 LTS\"\nID=ubuntu\n";
        assert_eq!(os_release_name(text).as_deref(), Some("Ubuntu 24.04.1 LTS"));
        assert_eq!(os_release_name("PRETTY_NAME=\"\"\n"), None);
        assert_eq!(os_release_name("NAME=Arch\n"), None);
    }

    #[test]
    fn cpuinfo_gives_the_first_model() {
        let x86 = "processor\t: 0\nmodel name\t: AMD Ryzen 9 7950X\nprocessor\t: 1\nmodel name\t: AMD Ryzen 9 7950X\n";
        assert_eq!(cpuinfo_model(x86).as_deref(), Some("AMD Ryzen 9 7950X"));
        let board = "processor\t: 0\nBogoMIPS\t: 108.00\nModel\t\t: Raspberry Pi 5 Model B\n";
        assert_eq!(
            cpuinfo_model(board).as_deref(),
            Some("Raspberry Pi 5 Model B")
        );
        assert_eq!(cpuinfo_model("processor\t: 0\n"), None);
    }

    #[test]
    fn windows_is_named_from_its_build() {
        assert_eq!(windows_name(Some(26100), Some("24H2")), "Windows 11 24H2");
        assert_eq!(windows_name(Some(19045), Some("22H2")), "Windows 10 22H2");
        assert_eq!(windows_name(None, None), "Windows");
        assert_eq!(windows_name(Some(22631), Some("")), "Windows 11");
    }
}
