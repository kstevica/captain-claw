<#
Is a build of Captain for Windows what it says it is, and fit to hand out?

  powershell -ExecutionPolicy Bypass -File checks\release_check.ps1
      the build in out\ (after build.ps1)
  ... release_check.ps1 -Release
      ...and it must be one self-contained file, signed with a certificate Windows trusts, and timestamped
  ... release_check.ps1 [-Release] -Exe "C:\path\to\Captain for Windows.exe"
      any copy of the app (the zip and its description aren't checked then)

Reads only; changes nothing but a temporary folder it removes. Exit 0 when every check passed.
SmartScreen can't be asked from here: it goes by the reputation Microsoft keeps for the certificate and the
file. Before handing a build out, open the zip on a PC that has never seen it (Windows Sandbox will do).
#>
param([string]$Exe = '', [switch]$Release)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Own = -not $Exe
if ($Own) { $Exe = Join-Path $Root 'out\Captain for Windows.exe' }
else { $Exe = [System.IO.Path]::GetFullPath($Exe) }   # read from where the person stands

$script:Failed = 0
function Ok([string]$m) { Write-Host "ok    $m" }
function Bad([string]$m) { Write-Host "FAIL  $m"; $script:Failed++ }
function Note([string]$m) { Write-Host "note  $m" }

# The app is a windowed program: run it as a process, wait for it, and keep what it prints.
function Run([string]$path, [string[]]$argv) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $path
    $psi.Arguments = ($argv | ForEach-Object { '"' + $_ + '"' }) -join ' '
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $p = [System.Diagnostics.Process]::Start($psi)
    $out = $p.StandardOutput.ReadToEndAsync()
    $err = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit(60000)) { $p.Kill(); return @{ Code = -1; Out = ''; Err = 'it did not finish in 60 s' } }
    return @{ Code = $p.ExitCode; Out = $out.Result; Err = $err.Result }
}

function Sha([string]$path) { (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() }

if (-not (Test-Path -LiteralPath $Exe)) { Write-Host "FAIL  no app at `"$Exe`" (run build.ps1 first, or give -Exe)"; exit 1 }

# -- What it says it is --
$info = (Get-Item -LiteralPath $Exe).VersionInfo
$Version = ($info.ProductVersion -split '\+')[0]
$Build = if ($info.ProductVersion -match '\+(.+)$') { $Matches[1] } else { '' }
if ($Version -match '^\d+(\.\d+){0,3}$') { Ok "version $Version (build $Build)" } else { Bad "the version isn't dotted numbers: `"$($info.ProductVersion)`"" }
if ($info.ProductName -eq 'Captain for Windows') { Ok 'product "Captain for Windows"' } else { Bad "product is `"$($info.ProductName)`"" }
$bytes = New-Object byte[] 4096
$fs = [System.IO.File]::OpenRead($Exe)
try { [void]$fs.Read($bytes, 0, $bytes.Length) } finally { $fs.Dispose() }
$pe = [BitConverter]::ToInt32($bytes, 0x3C)
$machine = if ($pe -gt 0 -and $pe -lt 4090) { [BitConverter]::ToUInt16($bytes, $pe + 4) } else { 0 }
if ($machine -eq 0x8664) { Ok 'an x64 program' } else { Bad ('not an x64 program (machine 0x{0:x})' -f $machine) }
# One file: a single-file build lists the files it carries by name (compressed or not). A plain launcher names only
# the app's own dll, never the libraries it uses; a self-contained one carries the runtime's core library too.
function Names([string]$path, [string[]]$want) {
    $found = @{}
    $fs = [System.IO.File]::OpenRead($path)
    try {
        $chunk = New-Object byte[] 8MB
        $carry = ''
        while (($n = $fs.Read($chunk, 0, $chunk.Length)) -gt 0) {
            $text = $carry + [System.Text.Encoding]::ASCII.GetString($chunk, 0, $n)
            foreach ($w in $want) { if ($text.Contains($w)) { $found[$w] = $true } }
            $carry = $text.Substring([Math]::Max(0, $text.Length - 64))
        }
    } finally { $fs.Dispose() }
    return $found
}
$listed = Names $Exe @('Captain.Core.dll', 'Captain.Windows.dll', 'System.Private.CoreLib.dll')
$single = $listed['Captain.Core.dll'] -and $listed['Captain.Windows.dll']
$selfContained = [bool]($single -and $listed['System.Private.CoreLib.dll'])
if ($selfContained) { Ok 'one self-contained file: it carries the .NET runtime and needs nothing installed' }
elseif ($single) { Note 'one file, framework-dependent: it needs the .NET 10 Desktop Runtime installed. Not for handing out.' }
else { Bad 'not a single-file build: it needs files beside it' }

# -- Its signature --
$sig = Get-AuthenticodeSignature -LiteralPath $Exe
$signer = ''
if ($sig.SignerCertificate) {
    $signer = $sig.SignerCertificate.GetNameInfo([System.Security.Cryptography.X509Certificates.X509NameType]::SimpleName, $false)
}
$trusted = $false
$kind = 'none'
$timestamped = [bool]$sig.TimeStamperCertificate
switch ($sig.Status) {
    'NotSigned' { Note 'not signed: for the PC it was built on. SmartScreen warns on any other PC.' }
    'HashMismatch' { $kind = 'broken'; Bad 'the signature does not match the file: it changed after it was signed' }
    'Valid' {
        $kind = 'trusted'; $trusted = $true
        Ok "signed by $signer, and Windows trusts the certificate (issued by $($sig.SignerCertificate.GetNameInfo('SimpleName', $true)))"
        if ($timestamped) { Ok 'timestamped: the signature holds after the certificate runs out' }
        else { Note 'no timestamp: the signature stops holding when the certificate runs out' }
    }
    default { $kind = 'untrusted'; Note "signed by $signer, but Windows doesn't trust the certificate: $($sig.StatusMessage)" }
}
# A certificate limited to other uses (no limit means any use) isn't one for code.
$uses = if ($sig.SignerCertificate) { @($sig.SignerCertificate.EnhancedKeyUsageList | ForEach-Object { $_.ObjectId }) } else { @() }
if ($uses.Count -gt 0 -and $uses -notcontains '1.3.6.1.5.5.7.3.3') { Bad 'the certificate is not one for signing code' }

# -- What the app says of itself matches --
$about = Run $Exe @('--about')
$says = $null
try { $says = $about.Out | ConvertFrom-Json } catch { }
if ($says -and $says.version -eq $Version -and $says.signed -eq $kind -and $says.signer -eq $signer -and -not $says.debug) {
    Ok "Settings > About will say the same: $Version, $kind$(if ($signer) { ", $signer" })"
} else {
    Bad "the app reads itself as `"$($about.Out.Trim())`" (exit $($about.Code)); the tools as $Version, $kind, `"$signer`""
}
$dev = Run $Exe @('--selftest-ship')
if ($dev.Code -eq 2 -and $dev.Err -match 'only in a development build') { Ok 'development flags are refused (it has no command-line way to read the screen or act)' }
else { Bad "the release build answered a development flag (exit $($dev.Code))" }

# -- The zip a deck hands out, and its description --
if ($Own) {
    $zip = Join-Path $Root 'out\Captain-for-Windows.zip'
    $desc = Join-Path $Root 'out\Captain-for-Windows.json'
    if ((Test-Path -LiteralPath $zip) -and (Test-Path -LiteralPath $desc)) {
        $sha = Sha $zip
        $told = $null
        try { $told = [System.IO.File]::ReadAllText($desc) | ConvertFrom-Json } catch { }
        $wantSigned = if ($trusted) { $signer } else { '' }
        if ($told -and $told.version -eq $Version -and $told.build -eq $Build -and $told.sha256 -eq $sha -and $told.signer -eq $signer -and $told.signed -eq $wantSigned -and $told.trusted -eq $trusted -and $told.self_contained -eq $selfContained) {
            Ok "the description beside the zip is that zip's: $Version, $($sha.Substring(0, 12))..."
        } else { Bad "the description doesn't match the zip: $([System.IO.File]::ReadAllText($desc).Trim())" }
        $versioned = Join-Path $Root "out\Captain-for-Windows-$Version.zip"
        $sumFile = "$versioned.sha256"
        $sum = if (Test-Path -LiteralPath $sumFile) { ([System.IO.File]::ReadAllText($sumFile) -split '\s+')[0] } else { '' }
        if ((Test-Path -LiteralPath $versioned) -and $sum -eq (Sha $versioned) -and $sum -eq $sha) { Ok 'the release zip and its .sha256 agree' }
        else { Bad "no release zip for $Version, or its .sha256 doesn't match" }

        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $tmp = Join-Path ([System.IO.Path]::GetTempPath()) ('captain-release-' + [guid]::NewGuid().ToString('n'))
        New-Item -ItemType Directory -Path $tmp | Out-Null
        try {
            $names = @()
            $archive = [System.IO.Compression.ZipFile]::OpenRead($zip)
            try { $names = @($archive.Entries | ForEach-Object { $_.FullName }) } finally { $archive.Dispose() }
            [System.IO.Compression.ZipFile]::ExtractToDirectory($zip, $tmp)
            $inner = Join-Path $tmp 'Captain for Windows.exe'
            if ($names.Count -eq 1 -and $names[0] -eq 'Captain for Windows.exe' -and (Sha $inner) -eq (Sha $Exe) -and (Get-AuthenticodeSignature -LiteralPath $inner).Status -eq $sig.Status) {
                Ok 'the zip holds the one exe; unzipped, it is the same file and its signature reads the same'
            } else { Bad "the zip doesn't unpack to the same exe alone (it holds: $($names -join ', '))" }
            # ...and it opens from there, with nothing beside it.
            $alone = if (Test-Path -LiteralPath $inner) { Run $inner @('--about') } else { @{ Code = -1; Out = '' } }
            $saysAlone = $null
            try { $saysAlone = $alone.Out | ConvertFrom-Json } catch { }
            if ($alone.Code -eq 0 -and $saysAlone -and $saysAlone.version -eq $Version) { Ok 'unzipped into an empty folder, it runs' }
            else { Bad "unzipped into an empty folder, it doesn't run (exit $($alone.Code))" }
        } finally { Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue }
    } else { Bad 'out\ has no zip or no description of it' }
}

if ($Release) {
    if ($trusted) { Ok 'fit to hand out: signed with a certificate Windows trusts' } else { Bad 'not for a release: it is not signed with a certificate Windows trusts' }
    if ($timestamped) { Ok 'fit to hand out: timestamped' } else { Bad 'not for a release: no timestamp' }
    if ($Own) {
        if ($selfContained) { Ok 'fit to hand out: self-contained' } else { Bad 'not for a release: it needs the .NET runtime installed' }
    }
}
Note 'SmartScreen goes by the reputation of the certificate and the file: open the zip on a PC that has never seen it before handing it out.'
Write-Host ''
if ($script:Failed -eq 0) { Write-Host 'All checks passed.' } else { Write-Host "$($script:Failed) check(s) failed." }
exit $(if ($script:Failed -gt 0) { 1 } else { 0 })
