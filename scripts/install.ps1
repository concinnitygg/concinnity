# Install the latest stable Concinnity release for Windows:
#
#   irm https://concinnity.gg/install.ps1 | iex
#
# or a specific release, such as a pre-release:
#
#   & ([scriptblock]::Create((irm https://concinnity.gg/install.ps1))) 0.20.0
#
# It installs to %LOCALAPPDATA%\concinnity\bin and adds that to the user PATH.
#
# Everything runs inside Install-Concinnity, called on the last lines, so a
# partial download never runs half a script. Errors are thrown rather than
# exited, so a failure never closes the PowerShell window it was piped into.

param([string]$Version)

function Install-Concinnity([string]$Version) {
    $ErrorActionPreference = 'Stop'
    # Invoke-WebRequest's progress bar makes downloads many times slower on
    # Windows PowerShell 5.1.
    $ProgressPreference = 'SilentlyContinue'
    # Windows PowerShell 5.1 may not offer TLS 1.2, which GitHub requires.
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

    $repo = 'concinnitygg/concinnity'

    # The `<os>-<arch>` half of a release asset name, matching package.py's slugs.
    # PROCESSOR_ARCHITEW6432 holds the real architecture inside a 32-bit shell.
    $arch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
    if ($arch -ne 'AMD64') {
        throw "Concinnity releases support x86_64 Windows only (this machine is $arch). Build from source instead: https://github.com/$repo/blob/main/docs/install.md"
    }
    $slug = 'windows-x86_64'

    if ($Version) {
        $tag = 'v' + $Version.TrimStart('v')
    } else {
        # GitHub's "latest" release is never a pre-release.
        try {
            $release = Invoke-RestMethod -UseBasicParsing "https://api.github.com/repos/$repo/releases/latest"
        } catch {
            if ($_.Exception.Response -and [int]$_.Exception.Response.StatusCode -eq 404) {
                throw 'There is no stable Concinnity release yet; pass a version to install a pre-release: & ([scriptblock]::Create((irm https://concinnity.gg/install.ps1))) <version>'
            }
            throw "Could not find the latest release on GitHub: $($_.Exception.Message)"
        }
        $tag = $release.tag_name
    }
    $version = $tag.Substring(1)
    $asset = "concinnity-$version-$slug"
    $base = "https://github.com/$repo/releases/download/$tag"
    $dir = Join-Path $env:LOCALAPPDATA 'concinnity\bin'
    $old = "$dir.old"

    # Whether `path` holds nothing but what a release zip installs, so replacing
    # or deleting it can never take a user's own files (such as ~\.cargo\bin) with it.
    $releaseEntries = @('cn.exe', 'concinnity.exe', 'concinnity-player.exe', 'dxc', 'LICENSE', 'README.md', 'THIRD-PARTY-NOTICES.md')
    function Test-ReleaseDir($path) {
        if (-not (Test-Path -LiteralPath $path -PathType Container)) { return $false }
        foreach ($entry in Get-ChildItem -LiteralPath $path -Force) {
            if ($releaseEntries -notcontains $entry.Name) { return $false }
        }
        return $true
    }
    if ((Test-Path -LiteralPath $dir) -and -not (Test-ReleaseDir $dir)) {
        throw "$dir holds files that are not part of a Concinnity release; move it aside and try again."
    }
    if ((Test-Path -LiteralPath $old) -and -not (Test-ReleaseDir $old)) {
        throw "$old is in the way and holds files that are not part of a Concinnity release; move it aside and try again."
    }

    $tmp = Join-Path ([IO.Path]::GetTempPath()) ("concinnity-" + [Guid]::NewGuid())
    New-Item -ItemType Directory -Path $tmp | Out-Null
    $new = $null
    try {
        Write-Host "Downloading Concinnity $version for $slug..."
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

        # Extract beside $dir: Windows PowerShell 5.1 cannot move a directory
        # across volumes, and %TEMP% may be on another one.
        $parent = Split-Path -Parent $dir
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
        $new = "$dir.new-" + [Guid]::NewGuid()
        Expand-Archive -LiteralPath $zip -DestinationPath $new -Force
        $staged = Join-Path $new $asset
        foreach ($program in 'cn.exe', 'concinnity.exe') {
            if (-not (Test-Path -LiteralPath (Join-Path $staged $program))) {
                throw "$asset.zip does not hold the expected $asset\$program."
            }
        }

        # The CLI finds the player beside itself, so the whole release
        # directory is installed as one, replacing any earlier one.
        if (Test-Path -LiteralPath $old) { Remove-Item -LiteralPath $old -Recurse -Force }
        if (Test-Path -LiteralPath $dir) {
            try {
                Move-Item -LiteralPath $dir -Destination $old
            } catch {
                throw "Could not replace $dir; close any running cn or concinnity processes and try again."
            }
        }
        try {
            Move-Item -LiteralPath $staged -Destination $dir
        } catch {
            if ((Test-Path -LiteralPath $old) -and -not (Test-Path -LiteralPath $dir)) {
                Move-Item -LiteralPath $old -Destination $dir
            }
            throw "Could not move the new release into $dir`: $($_.Exception.Message)"
        }
        if (Test-Path -LiteralPath $old) { Remove-Item -LiteralPath $old -Recurse -Force -ErrorAction SilentlyContinue }
    } finally {
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
        if ($new) { Remove-Item -LiteralPath $new -Recurse -Force -ErrorAction SilentlyContinue }
    }

    Write-Host "Installed Concinnity $version to $dir"

    # Add $dir to the user PATH (not the machine one, so no admin rights).
    # Read and write the registry value directly: [Environment]'s accessors
    # expand %VARIABLES% in the stored PATH and save it as a plain string.
    $key = Get-Item -Path 'HKCU:\Environment'
    $userPath = $key.GetValue('Path', '', 'DoNotExpandEnvironmentNames')
    $entries = $userPath -split ';' | Where-Object { $_ }
    if ($entries -notcontains $dir) {
        $newPath = (@($dir) + $entries) -join ';'
        Set-ItemProperty -Path 'HKCU:\Environment' -Name 'Path' -Value $newPath -Type ExpandString
        # Setting any user variable through [Environment] broadcasts the
        # change, so new terminals pick up the PATH without signing out.
        [Environment]::SetEnvironmentVariable('CONCINNITY_INSTALL_BROADCAST', '1', 'User')
        [Environment]::SetEnvironmentVariable('CONCINNITY_INSTALL_BROADCAST', [NullString]::Value, 'User')
        Write-Host ''
        Write-Host "Added $dir to your user PATH. New terminals will find cn."
    }
    if (($env:Path -split ';') -notcontains $dir) { $env:Path = "$dir;$env:Path" }

    Write-Host ''
    Write-Host 'Get started:'
    Write-Host '  cn new my-app; cd my-app; cn run'
    Write-Host 'Update to the latest release with: cn update'
    Write-Host "Platform requirements: $dir\README.md"
}

try {
    Install-Concinnity $Version
} catch {
    Write-Host "error: $($_.Exception.Message)" -ForegroundColor Red
    # Run as a file (such as `powershell -File install.ps1` in CI), fail with
    # a non-zero exit. Piped into iex there is no script path, and exiting
    # would close the user's PowerShell window.
    if ($PSCommandPath) { exit 1 }
}
