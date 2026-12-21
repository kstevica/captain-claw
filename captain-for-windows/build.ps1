<#
Build "Captain for Windows.exe" (one file) and the zip a deck hands out, into out\.

  powershell -ExecutionPolicy Bypass -File build.ps1
      release build, not signed: for the PC it was built on. On another PC SmartScreen warns before it
      opens, and antivirus may stop a program that watches the keyboard and sends input.

  ... build.ps1 -CertThumbprint <sha1 of the certificate>
      signed with a code-signing certificate from your store (CurrentUser\My, where a hardware token's
      certificate shows up too). signtool asks the token for its PIN itself; this script never sees it.

  $env:CAPTAIN_SIGN_PASSWORD = '...'; ... build.ps1 -Pfx C:\path\to\certificate.pfx
      signed with a certificate in a .pfx file. Its password comes from CAPTAIN_SIGN_PASSWORD (or none),
      never from the command line.

  -TimestampUrl <url>   the timestamp server, http://timestamp.digicert.com unless given; "" for none (a
                        signature without a timestamp stops holding when its certificate runs out)
  -Version 0.1.0        dotted numbers; -Build defaults to the time now (yyyyMMddHHmm)
  -FrameworkDependent   a small exe that needs the .NET 10 Desktop Runtime on the PC. For checking the
                        build on a PC without the self-contained runtime packs; not for handing out.

Out: out\Captain for Windows.exe, out\Captain-for-Windows.zip (what a deck hands out: the exe alone),
out\Captain-for-Windows.json (what that zip is: version, build, who signed it, its sha256), and
out\Captain-for-Windows-<version>.zip and .zip.sha256 (for a GitHub release tagged win-v<version>).
checks\release_check.ps1 says whether a build is fit to hand out.
#>
param(
    [string]$Version = $(if ($env:VERSION) { $env:VERSION } else { '0.1.0' }),
    [string]$Build = $(if ($env:BUILD) { $env:BUILD } else { (Get-Date).ToString('yyyyMMddHHmm') }),
    [string]$CertThumbprint = '',
    [string]$Pfx = '',
    [string]$TimestampUrl = 'http://timestamp.digicert.com',
    [switch]$FrameworkDependent
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

if ($Version -notmatch '^\d+(\.\d+){0,3}$') { throw "Version must be dotted numbers (got `"$Version`")" }
if ($Build -notmatch '^[0-9A-Za-z.-]{1,20}$') { throw "Build must be letters, digits, dots or dashes (got `"$Build`")" }
if ($CertThumbprint -and $Pfx) { throw 'Give -CertThumbprint or -Pfx, not both.' }
if ($Pfx -and -not (Test-Path -LiteralPath $Pfx)) { throw "No .pfx at `"$Pfx`"" }

$Exe = 'Captain for Windows.exe'
$Out = Join-Path $PSScriptRoot 'out'
$Zip = Join-Path $Out 'Captain-for-Windows.zip'
$Desc = Join-Path $Out 'Captain-for-Windows.json'
$Pub = Join-Path $Out 'publish'
$Utf8 = New-Object System.Text.UTF8Encoding $false

$dotnet = (Get-Command dotnet -ErrorAction SilentlyContinue).Source
if (-not $dotnet) { $dotnet = Join-Path $env:ProgramFiles 'dotnet\dotnet.exe' }
if (-not (Test-Path -LiteralPath $dotnet)) { throw 'No dotnet: install the .NET 10 SDK.' }

function Find-SignTool {
    if ($env:SIGNTOOL -and (Test-Path -LiteralPath $env:SIGNTOOL)) { return $env:SIGNTOOL }
    $kits = Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\10\bin'
    $found = Get-ChildItem -Path $kits -Filter signtool.exe -Recurse -ErrorAction SilentlyContinue |
        Where-Object { $_.Directory.Name -eq 'x64' } |
        Sort-Object { try { [version]$_.Directory.Parent.Name } catch { [version]'0.0' } } -Descending |
        Select-Object -First 1
    if (-not $found) { throw 'No signtool.exe: install the Windows SDK, or set SIGNTOOL to its path.' }
    return $found.FullName
}

# -- Build --
New-Item -ItemType Directory -Force -Path $Out | Out-Null
foreach ($old in @($Pub, (Join-Path $Out $Exe), $Zip, $Desc)) {
    if (Test-Path -LiteralPath $old) { Remove-Item -LiteralPath $old -Recurse -Force }
}
Get-ChildItem -LiteralPath $Out -Filter 'Captain-for-Windows-*.zip*' | Remove-Item -Force

$selfContained = -not $FrameworkDependent
$pubArgs = @(
    'publish', 'src\CaptainForWindows\CaptainForWindows.csproj', '-c', 'Release', '-r', 'win-x64',
    '--self-contained', $selfContained.ToString().ToLowerInvariant(), '-o', $Pub, '-nologo', '-v', 'q',
    '-p:PublishSingleFile=true', '-p:IncludeNativeLibrariesForSelfExtract=true', '-p:DebugType=none',
    "-p:Version=$Version", "-p:InformationalVersion=$Version+$Build", '-p:IncludeSourceRevisionInInformationalVersion=false'
)
if ($selfContained) { $pubArgs += '-p:EnableCompressionInSingleFile=true' }
& $dotnet @pubArgs
if ($LASTEXITCODE -ne 0) { throw "dotnet publish failed ($LASTEXITCODE)" }
$built = Join-Path $Pub 'CaptainForWindows.exe'
if (-not (Test-Path -LiteralPath $built)) { throw "The build made no $built" }
$left = @(Get-ChildItem -LiteralPath $Pub -File | Where-Object { $_.Name -ne 'CaptainForWindows.exe' })
if ($left.Count -gt 0) { throw "The build is more than one file: $($left.Name -join ', ')" }
Move-Item -LiteralPath $built -Destination (Join-Path $Out $Exe)
Remove-Item -LiteralPath $Pub -Recurse -Force
$target = Join-Path $Out $Exe

# -- Signing --
if ($CertThumbprint -or $Pfx) {
    $signtool = Find-SignTool
    $sign = @('sign', '/fd', 'SHA256', '/d', 'Captain for Windows')
    if ($CertThumbprint) { $sign += @('/sha1', $CertThumbprint) }
    else {
        $sign += @('/f', (Resolve-Path -LiteralPath $Pfx).Path)
        if ($env:CAPTAIN_SIGN_PASSWORD) { $sign += @('/p', $env:CAPTAIN_SIGN_PASSWORD) }
    }
    if ($TimestampUrl) { $sign += @('/tr', $TimestampUrl, '/td', 'SHA256') }
    & $signtool @sign $target | Out-Null
    if ($LASTEXITCODE -ne 0) { Remove-Item -LiteralPath $target -Force; throw "signtool failed ($LASTEXITCODE)" }
}

# Who signed it, as Windows reads it. "signed" names the publisher only when Windows trusts the certificate:
# that is what the deck shows people; "signer" is whoever signed it.
$sig = Get-AuthenticodeSignature -LiteralPath $target
$signer = ''
if ($sig.SignerCertificate) {
    $signer = $sig.SignerCertificate.GetNameInfo([System.Security.Cryptography.X509Certificates.X509NameType]::SimpleName, $false)
}
$trusted = $sig.Status -eq 'Valid'
if ($sig.Status -eq 'HashMismatch') { throw 'The signature does not match the file.' }

# -- The zip, and what it is --
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$fs = [System.IO.File]::Open($Zip, [System.IO.FileMode]::CreateNew)
try {
    $archive = New-Object System.IO.Compression.ZipArchive($fs, [System.IO.Compression.ZipArchiveMode]::Create)
    try {
        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $target, $Exe, [System.IO.Compression.CompressionLevel]::Optimal) | Out-Null
    } finally { $archive.Dispose() }
} finally { $fs.Dispose() }
$sha = (Get-FileHash -LiteralPath $Zip -Algorithm SHA256).Hash.ToLowerInvariant()

$told = [ordered]@{
    version = $Version
    build = $Build
    signed = $(if ($trusted) { $signer } else { '' })
    signer = $signer
    trusted = $trusted
    timestamped = [bool]$sig.TimeStamperCertificate
    self_contained = $selfContained
    sha256 = $sha
}
[System.IO.File]::WriteAllText($Desc, (($told | ConvertTo-Json -Compress) + "`n"), $Utf8)
$versioned = "Captain-for-Windows-$Version.zip"
Copy-Item -LiteralPath $Zip -Destination (Join-Path $Out $versioned)
[System.IO.File]::WriteAllText((Join-Path $Out "$versioned.sha256"), "$sha  $versioned`n", $Utf8)

Write-Host "Built out\$Exe ($Version, $Build) and out\Captain-for-Windows.zip"
if (-not $selfContained) { Write-Host 'Framework-dependent: it needs the .NET 10 Desktop Runtime. Not for handing out.' }
if (-not $signer) { Write-Host 'Not signed: fine for this PC. To hand it out, build with -CertThumbprint or -Pfx.' }
elseif (-not $trusted) { Write-Host "Signed by $signer, but Windows does not trust that certificate: $($sig.StatusMessage)" }
elseif (-not $told.timestamped) { Write-Host "Signed by $signer, without a timestamp: the signature stops holding when the certificate runs out." }
else { Write-Host "Signed by $signer, timestamped." }
