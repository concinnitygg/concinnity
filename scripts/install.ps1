# Install the latest stable Concinnity release for Windows:
#
#   irm https://concinnity.gg/install.ps1 | iex
#
# or a specific release, such as a pre-release:
#
#   & ([scriptblock]::Create((irm https://concinnity.gg/install.ps1))) <version>
#
# It installs the release to %USERPROFILE%\.concinnity\versions\<version>, copies
# its cn.exe to %USERPROFILE%\.local\bin, and adds that folder to the user PATH
# unless given -NoModifyPath.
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
    $versions = Join-Path $HOME '.concinnity\versions'
    $release = Join-Path $versions $version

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
    # Whether the folders `a` and `b` hold the same files.
    function Test-SameTree($a, $b) {
        if (-not (Test-Path -LiteralPath $b -PathType Container)) { return $false }
        $lists = foreach ($root in $a, $b) {
            $full = (Get-Item -LiteralPath $root -Force).FullName
            $files = Get-ChildItem -LiteralPath $full -Recurse -Force -File | ForEach-Object {
                $_.FullName.Substring($full.Length) + ' ' + (Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName).Hash
            }
            ($files | Sort-Object) -join "`n"
        }
        return $lists[0] -eq $lists[1]
    }
    # Stop unless `path` is a cn an install may replace, or not there at all: a
    # copy of any cn, which holds this repository's name, or a link into the
    # folder of releases. The file is read and never run.
    function Assert-OurCommand($path) {
        $item = Get-Item -LiteralPath $path -Force -ErrorAction SilentlyContinue
        if (-not $item) { return }
        $ours = $false
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            $target = [string]@($item.Target)[0]
            $ours = $target.StartsWith("$versions\", [StringComparison]::OrdinalIgnoreCase) -and
                $target.Substring($versions.Length + 1) -match '^[^\\.][^\\]*\\cn\.exe$'
        } elseif (-not $item.PSIsContainer) {
            try {
                # Latin-1 maps each byte to one character.
                $text = [Text.Encoding]::GetEncoding(28591).GetString([IO.File]::ReadAllBytes($path))
                $ours = $text.Contains($repo)
            } catch {
                throw "Could not read $path to see whose it is; move it aside and try again: $($_.Exception.Message)"
            }
        }
        if (-not $ours) {
            throw "$path was not put there by the install script; move it aside and try again."
        }
    }
    # A one-line status that the next one, or an empty one, replaces. Only for a
    # console: a log would keep every line.
    $live = -not [Console]::IsOutputRedirected
    function Write-Status([string]$text) {
        if ($live) { [Console]::Write("`r" + $text.PadRight(40) + "`r" + $text) }
    }
    # Download `url` to `path`, showing how far along it is.
    function Save-Url([string]$url, [string]$path) {
        if (-not $live) {
            Invoke-WebRequest -UseBasicParsing -OutFile $path $url
            return
        }
        $response = [Net.WebRequest]::Create($url).GetResponse()
        try {
            $from = $response.GetResponseStream()
            $to = [IO.File]::Create($path)
            try {
                $buffer = New-Object byte[] 1048576
                $total = $response.ContentLength
                $done = 0
                $shown = -1
                while (($read = $from.Read($buffer, 0, $buffer.Length)) -gt 0) {
                    $to.Write($buffer, 0, $read)
                    $done += $read
                    if ($total -gt 0) {
                        $percent = [int][Math]::Floor(100 * $done / $total)
                        if ($percent -ne $shown) {
                            Write-Status "  Downloading... $percent%"
                            $shown = $percent
                        }
                    }
                }
                if ($total -gt 0 -and $done -ne $total) { throw 'the download was cut short' }
            } finally {
                $to.Dispose()
            }
        } finally {
            $response.Dispose()
        }
    }

    $cn = Join-Path $bin 'cn.exe'
    Assert-OurCommand $cn

    Write-Host 'Setting up Concinnity...'
    Write-Host ''

    # Beside the install, so the release moves into place by a rename: Windows
    # PowerShell 5.1 cannot move a folder across volumes. cn update removes one
    # left by an install that was killed.
    New-Item -ItemType Directory -Force -Path $versions, $bin | Out-Null
    $tmp = Join-Path $versions ('.staging-' + [Guid]::NewGuid().ToString('N').Substring(0, 8))
    New-Item -ItemType Directory -Path $tmp | Out-Null
    $old = Join-Path $tmp 'old'
    $lock = $null
    try {
        $zip = Join-Path $tmp "$asset.zip"
        try {
            Write-Status '  Downloading...'
            Save-Url "$base/$asset.zip" $zip
        } catch {
            throw "Could not download $base/$asset.zip; check that release $tag exists and has a $slug build."
        }
        Write-Status '  Installing...'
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

        Expand-Archive -LiteralPath $zip -DestinationPath $tmp -Force
        $staged = Join-Path $tmp $asset
        foreach ($program in 'cn.exe', 'concinnity.exe') {
            if (-not (Test-Path -LiteralPath (Join-Path $staged $program))) {
                throw "$asset.zip does not hold the expected $asset\$program."
            }
        }

        # The lock cn update takes, so only one install or update at a time
        # changes what is installed. Windows lets go of it however this ends.
        $lock = [IO.File]::Open((Join-Path $versions '.update.lock'), 'OpenOrCreate', 'ReadWrite', 'ReadWrite')
        for ($tries = 0; ; $tries++) {
            try {
                $lock.Lock(0, 1)
                break
            } catch {
                if ($tries -ge 60) { throw 'Another install or cn update is running; try again once it is done.' }
                Start-Sleep -Seconds 1
            }
        }

        # The same release installed again stays as it is, since a running cn
        # may use it, and one that differs is replaced.
        if (-not (Test-SameTree $staged $release)) {
            if (Test-Path -LiteralPath $release) {
                if (-not (Test-ReleaseDir $release)) {
                    throw "$release is in the way and holds files that are not part of a Concinnity release; move it aside and try again."
                }
                try {
                    Move-Item -LiteralPath $release -Destination $old
                } catch {
                    throw "Could not replace $release; close any running cn or concinnity processes and try again."
                }
            }
            try {
                Move-Item -LiteralPath $staged -Destination $release
            } catch {
                throw "Could not move the new release into $release`: $($_.Exception.Message)"
            }
        }

        # A running cn.exe cannot be overwritten but can be renamed, so the
        # new one is copied beside it first, then the old one moves aside and
        # the new one takes its place. Ones moved aside earlier go once nothing
        # runs them.
        $cnNew = Join-Path $bin '.cn.new.exe'
        Copy-Item -LiteralPath (Join-Path $release 'cn.exe') -Destination $cnNew -Force
        Get-ChildItem -LiteralPath $bin -Filter '.cn.old-*.exe' -Force | Remove-Item -Force -ErrorAction SilentlyContinue
        # Again, right before the switch, since another program can have put its
        # cn there since.
        try {
            Assert-OurCommand $cn
        } catch {
            Remove-Item -LiteralPath $cnNew -Force -ErrorAction SilentlyContinue
            throw
        }
        $cnOld = $null
        if (Test-Path -LiteralPath $cn) {
            $n = 0
            do { $cnOld = Join-Path $bin ".cn.old-$n.exe"; $n++ } while (Test-Path -LiteralPath $cnOld)
            Move-Item -LiteralPath $cn -Destination $cnOld
        }
        try {
            Move-Item -LiteralPath $cnNew -Destination $cn
        } catch {
            if ($cnOld -and -not (Test-Path -LiteralPath $cn)) {
                Move-Item -LiteralPath $cnOld -Destination $cn
            }
            throw "Could not move the new cn.exe into $bin`: $($_.Exception.Message)"
        }
        if ($cnOld) { Remove-Item -LiteralPath $cnOld -Force -ErrorAction SilentlyContinue }
    } finally {
        Write-Status ''
        # A release set aside goes back when nothing took its place.
        if ((Test-Path -LiteralPath $old) -and -not (Test-Path -LiteralPath $release)) {
            Move-Item -LiteralPath $old -Destination $release -ErrorAction SilentlyContinue
        }
        if ((Test-Path -LiteralPath $release) -or -not (Test-Path -LiteralPath $old)) {
            Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
        }
        if ($lock) { $lock.Dispose() }
    }

    # The square root sign as a check mark: Windows Terminal draws U+2714, which
    # install.sh prints, as a wide emoji, and the older console's fonts lack it.
    $check = [char]0x221A
    Write-Parts @($check, 'Green', ' Concinnity successfully installed!', $null)
    Write-Host ''
    Write-Parts @('  Version:  ', $null, $version, 'Cyan')
    Write-Host "  Location: $(Get-Shown $cn)"
    Write-Host ''

    $notes = @()
    $pathChanged = $false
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
