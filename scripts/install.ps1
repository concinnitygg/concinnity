# Install the latest stable Concinnity release for Windows:
#
#   irm https://concinnity.gg/install.ps1 | iex
#
# or a specific release, such as a pre-release:
#
#   & ([scriptblock]::Create((irm https://concinnity.gg/install.ps1))) 0.20.0
#
# It installs cn.exe to %USERPROFILE%\.local\bin and the rest of the release to
# %USERPROFILE%\.concinnity\release, replacing any earlier install,
# and adds %USERPROFILE%\.local\bin to the user PATH unless given
# -NoModifyPath.
#
# Everything runs inside Install-Concinnity, called on the last lines, so a
# partial download never runs half a script. Errors are thrown rather than
# exited, so a failure never closes the PowerShell window it was piped into.

param([string]$Version, [switch]$NoModifyPath)

function Install-Concinnity([string]$Version, [bool]$ModifyPath) {
    $ErrorActionPreference = 'Stop'
    # Invoke-WebRequest's progress bar makes downloads many times slower on
    # Windows PowerShell 5.1.
    $ProgressPreference = 'SilentlyContinue'
    # Windows PowerShell 5.1 may not offer TLS 1.2, which GitHub requires.
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

    # Color only for a console, and never when NO_COLOR is set (no-color.org).
    $color = -not $env:NO_COLOR -and -not [Console]::IsOutputRedirected
    function Write-Parts([object[]]$parts) {
        # Pairs of text and color; a $null color is the console's own.
        for ($i = 0; $i -lt $parts.Count; $i += 2) {
            if ($color -and $parts[$i + 1]) {
                Write-Host $parts[$i] -NoNewline -ForegroundColor $parts[$i + 1]
            } else {
                Write-Host $parts[$i] -NoNewline
            }
        }
        Write-Host ''
    }
    # `path` with the home directory shown as ~.
    function Get-Shown([string]$path) {
        if ($path.StartsWith("$HOME\", [StringComparison]::OrdinalIgnoreCase)) { return '~' + $path.Substring($HOME.Length) }
        return $path
    }

    $repo = 'concinnitygg/concinnity'

    # The `<os>-<arch>` half of a release asset name, matching package.py's slugs.
    # PROCESSOR_ARCHITEW6432 holds the real architecture inside a 32-bit shell.
    $arch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
    if ($arch -ne 'AMD64') {
        throw "Concinnity releases support x86_64 Windows only (this machine is $arch). Build from source instead: https://concinnity.gg/docs/install"
    }
    $slug = 'windows-x86_64'

    if ($Version) {
        $tag = 'v' + $Version.TrimStart('v')
    } else {
        # GitHub's "latest" release is never a pre-release.
        try {
            $latest = Invoke-RestMethod -UseBasicParsing "https://api.github.com/repos/$repo/releases/latest"
        } catch {
            if ($_.Exception.Response -and [int]$_.Exception.Response.StatusCode -eq 404) {
                throw 'There is no stable Concinnity release yet; pass a version to install a pre-release: & ([scriptblock]::Create((irm https://concinnity.gg/install.ps1))) <version>'
            }
            throw "Could not find the latest release on GitHub: $($_.Exception.Message)"
        }
        $tag = $latest.tag_name
    }
    $version = $tag.Substring(1)
    $asset = "concinnity-$version-$slug"
    $base = "https://github.com/$repo/releases/download/$tag"
    $bin = Join-Path $HOME '.local\bin'
    $data = Join-Path $HOME '.concinnity'
    $release = Join-Path $data 'release'
    $old = "$release.old"
    # Temporary: earlier releases kept cn's folder in
    # %USERPROFILE%\.local\share. It moves to $data below, once the new release
    # is ready to go in, so a failed download leaves that install working.
    # Where $data is there already, what it lacks moves into it. Both folders
    # are in the home folder, so on one volume. Remove this once those releases
    # are no longer in use.
    $earlier = Join-Path $HOME '.local\share\concinnity'
    $found = Test-Path -LiteralPath $earlier -PathType Container
    $moves = $found -and -not (Test-Path -LiteralPath $data)
    $merges = $found -and -not $moves
    $moved = $false
    $left = @()
    # The folder that holds what cn keeps until then.
    $kept = if ($moves) { $earlier } else { $data }

    # Whether `path` holds nothing but what a release zip installs, so replacing
    # or deleting it can never take a user's own files with it.
    $releaseEntries = @('cn.exe', 'concinnity.exe', 'concinnity-player.exe', 'dxc', 'LICENSE', 'README.md', 'THIRD-PARTY-NOTICES.md')
    function Test-ReleaseDir($path) {
        if (-not (Test-Path -LiteralPath $path -PathType Container)) { return $false }
        foreach ($entry in Get-ChildItem -LiteralPath $path -Force) {
            if ($releaseEntries -notcontains $entry.Name) { return $false }
        }
        return $true
    }
    $checked = @((Join-Path $kept 'release'), (Join-Path $kept 'release.old'))
    # An earlier release that moves into $data is replaced there too.
    if ($merges -and -not (Test-Path -LiteralPath $release)) { $checked += Join-Path $earlier 'release' }
    foreach ($path in $checked) {
        if ((Test-Path -LiteralPath $path) -and -not (Test-ReleaseDir $path)) {
            throw "$path is in the way and holds files that are not part of a Concinnity release; move it aside and try again."
        }
    }

    Write-Host 'Setting up Concinnity...'
    Write-Host ''

    $tmp = Join-Path ([IO.Path]::GetTempPath()) ("concinnity-" + [Guid]::NewGuid())
    New-Item -ItemType Directory -Path $tmp | Out-Null
    $new = $null
    try {
        $zip = Join-Path $tmp "$asset.zip"
        try {
            Invoke-WebRequest -UseBasicParsing -OutFile $zip "$base/$asset.zip"
        } catch {
            throw "Could not download $base/$asset.zip; check that release $tag exists and has a $slug build."
        }
        $sums = Join-Path $tmp 'SHA256SUMS.txt'
        Invoke-WebRequest -UseBasicParsing -OutFile $sums "$base/SHA256SUMS.txt"

        $expected = $null
        foreach ($line in Get-Content -LiteralPath $sums) {
            $fields = $line -split '\s+', 2
            if ($fields.Count -eq 2 -and $fields[1].TrimStart('*') -eq "$asset.zip") { $expected = $fields[0] }
        }
        if (-not $expected) { throw "SHA256SUMS.txt has no checksum for $asset.zip." }
        $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash
        if ($actual -ne $expected) {
            throw "Checksum mismatch for $asset.zip (expected $expected, got $actual)."
        }

        if ($moves) {
            try {
                Move-Item -LiteralPath $earlier -Destination $data
            } catch {
                throw "Could not move $earlier to $data; close any running cn or concinnity processes and try again."
            }
            $moved = $true
        } elseif ($merges) {
            # Nothing in $data is replaced. A release an install set aside
            # there is removed, as the install removes its own.
            foreach ($entry in Get-ChildItem -LiteralPath $earlier -Force) {
                $to = Join-Path $data $entry.Name
                if ($entry.Name -eq 'release.old' -and (Test-ReleaseDir $entry.FullName)) {
                    Remove-Item -LiteralPath $entry.FullName -Recurse -Force -ErrorAction SilentlyContinue
                    if (-not (Test-Path -LiteralPath $entry.FullName)) { continue }
                }
                if ($entry.Name -eq 'release.old' -or (Test-Path -LiteralPath $to)) { $left += $entry.Name; continue }
                try {
                    Move-Item -LiteralPath $entry.FullName -Destination $to
                    $moved = $true
                } catch {
                    $left += $entry.Name
                }
            }
            if ($left.Count -eq 0) { Remove-Item -LiteralPath $earlier -Force -ErrorAction SilentlyContinue }
        }
        # Extract beside $release: Windows PowerShell 5.1 cannot move a
        # directory across volumes, and %TEMP% may be on another one.
        New-Item -ItemType Directory -Force -Path $data, $bin | Out-Null
        $new = "$release.new-" + [Guid]::NewGuid()
        Expand-Archive -LiteralPath $zip -DestinationPath $new -Force
        $staged = Join-Path $new $asset
        foreach ($program in 'cn.exe', 'concinnity.exe') {
            if (-not (Test-Path -LiteralPath (Join-Path $staged $program))) {
                throw "$asset.zip does not hold the expected $asset\$program."
            }
        }
        $stagedCn = Join-Path $new 'cn.exe'
        Move-Item -LiteralPath (Join-Path $staged 'cn.exe') -Destination $stagedCn

        # cn finds the rest of the release in $release, so that goes in first,
        # replacing any earlier one whole, and cn last.
        if (Test-Path -LiteralPath $old) { Remove-Item -LiteralPath $old -Recurse -Force }
        if (Test-Path -LiteralPath $release) {
            try {
                Move-Item -LiteralPath $release -Destination $old
            } catch {
                throw "Could not replace $release; close any running cn or concinnity processes and try again."
            }
        }
        try {
            Move-Item -LiteralPath $staged -Destination $release
        } catch {
            if ((Test-Path -LiteralPath $old) -and -not (Test-Path -LiteralPath $release)) {
                Move-Item -LiteralPath $old -Destination $release
            }
            throw "Could not move the new release into $release`: $($_.Exception.Message)"
        }
        if (Test-Path -LiteralPath $old) { Remove-Item -LiteralPath $old -Recurse -Force -ErrorAction SilentlyContinue }

        # A running cn.exe cannot be overwritten but can be renamed, so the
        # old one moves aside first and is removed once nothing runs it.
        $cn = Join-Path $bin 'cn.exe'
        $cnOld = Join-Path $bin '.cn.old.exe'
        if (Test-Path -LiteralPath $cnOld) { Remove-Item -LiteralPath $cnOld -Force -ErrorAction SilentlyContinue }
        if (Test-Path -LiteralPath $cn) { Move-Item -LiteralPath $cn -Destination $cnOld -Force }
        try {
            Copy-Item -LiteralPath $stagedCn -Destination $cn
        } catch {
            if ((Test-Path -LiteralPath $cnOld) -and -not (Test-Path -LiteralPath $cn)) {
                Move-Item -LiteralPath $cnOld -Destination $cn
            }
            throw "Could not copy cn.exe into $bin`: $($_.Exception.Message)"
        }
        if (Test-Path -LiteralPath $cnOld) { Remove-Item -LiteralPath $cnOld -Force -ErrorAction SilentlyContinue }
    } finally {
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
        if ($new) { Remove-Item -LiteralPath $new -Recurse -Force -ErrorAction SilentlyContinue }
    }

    Write-Parts @([char]0x2714, 'Green', ' Concinnity successfully installed!', $null)
    Write-Host ''
    Write-Parts @('  Version:  ', $null, $version, 'Cyan')
    Write-Host "  Location: $(Get-Shown $cn)"
    Write-Host ''

    $notes = @()
    $pathChanged = $false
    if ($moved) {
        $notes += "  Moved cn's files from $(Get-Shown $earlier) to $(Get-Shown $data)."
        $notes += '  Restart any cn that is still running: an older one keeps writing to the folder they were in.'
    }
    if ($left.Count -gt 0) {
        $notes += "  Left $($left -join ', ') in $(Get-Shown $earlier), which cn no longer reads."
    }

    # The user PATH, read and written as the registry holds it: [Environment]'s
    # accessors expand %VARIABLES% in the stored PATH and save it as a plain string.
    $key = Get-Item -Path 'HKCU:\Environment'
    $userPath = $key.GetValue('Path', '', 'DoNotExpandEnvironmentNames')
    $entries = @($userPath -split ';' | Where-Object { $_ })

    # Temporary: releases up to 0.20 installed to %LOCALAPPDATA%\concinnity\bin
    # and put it on the user PATH, where it would shadow the new cn. Remove this
    # once those releases are no longer in use.
    $legacy = Join-Path $env:LOCALAPPDATA 'concinnity\bin'
    $legacyEntry = $entries | Where-Object { $_.TrimEnd('\') -eq $legacy -or $_ -eq '%LOCALAPPDATA%\concinnity\bin' }
    if ((Test-ReleaseDir $legacy) -or $legacyEntry) {
        if (Test-ReleaseDir $legacy) { Remove-Item -LiteralPath $legacy -Recurse -Force -ErrorAction SilentlyContinue }
        if ($legacyEntry) {
            $entries = @($entries | Where-Object { $legacyEntry -notcontains $_ })
            $pathChanged = $true
        }
        $env:Path = (($env:Path -split ';') | Where-Object { $_ -and $_.TrimEnd('\') -ne $legacy }) -join ';'
        $notes += "  Removed the previous install from $(Get-Shown $legacy)."
    }

    $onPath = ($env:Path -split ';' | ForEach-Object { $_.TrimEnd('\') }) -contains $bin
    $inUserPath = ($entries | ForEach-Object { [Environment]::ExpandEnvironmentVariables($_).TrimEnd('\') }) -contains $bin
    if (-not $onPath -and -not $inUserPath -and $ModifyPath) {
        $entries = @($bin) + $entries
        $pathChanged = $true
        $notes += "  Added $(Get-Shown $bin) to your user PATH."
    }
    if ($pathChanged) {
        Set-ItemProperty -Path 'HKCU:\Environment' -Name 'Path' -Value ($entries -join ';') -Type ExpandString
        # Setting any user variable through [Environment] broadcasts the
        # change, so new terminals pick up the PATH without signing out.
        [Environment]::SetEnvironmentVariable('CONCINNITY_INSTALL_BROADCAST', '1', 'User')
        [Environment]::SetEnvironmentVariable('CONCINNITY_INSTALL_BROADCAST', [NullString]::Value, 'User')
    }
    if (-not $onPath) {
        if ($ModifyPath -or $inUserPath) {
            # This session runs cn too, not only new terminals.
            $env:Path = "$bin;$env:Path"
        } else {
            $notes += "  Add $(Get-Shown $bin) to your PATH to run cn from any directory."
        }
    }

    if ($notes.Count -gt 0) {
        $notes | ForEach-Object { Write-Host $_ }
        Write-Host ''
    }
    Write-Parts @('  Next: Run ', $null, 'cn', 'Cyan', ' to get started', $null)
}

try {
    Install-Concinnity $Version (-not $NoModifyPath)
} catch {
    if ($env:NO_COLOR) {
        Write-Host "error: $($_.Exception.Message)"
    } else {
        Write-Host "error: $($_.Exception.Message)" -ForegroundColor Red
    }
    # Run as a file (such as `powershell -File install.ps1` in CI), fail with
    # a non-zero exit. Piped into iex there is no script path, and exiting
    # would close the user's PowerShell window.
    if ($PSCommandPath) { exit 1 }
}
