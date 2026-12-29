# One-time setup for a new checkout. Requires Python 3.11+, Git and Node.js.
[CmdletBinding()]
param([switch]$StartAtLogin)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if (!(Test-Path .venv/Scripts/python.exe)) {
        python -m venv .venv
        if ($LASTEXITCODE) { throw 'Failed to create the Python environment.' }
    }
    .venv/Scripts/python.exe -m pip install -e '.[local]'
    if ($LASTEXITCODE) { throw 'Failed to install the backend.' }
    npm.cmd --prefix frontend ci --no-audit --no-fund
    if ($LASTEXITCODE) { throw 'Failed to install the frontend.' }
    $previous = $env:VITE_API_BASE_URL
    try {
        # The local UI always calls the API on its own origin.
        $env:VITE_API_BASE_URL = '/'
        npm.cmd --prefix frontend run build
        if ($LASTEXITCODE) { throw 'Failed to build the frontend.' }
    } finally {
        $env:VITE_API_BASE_URL = $previous
    }

    $pythonw = (Resolve-Path .venv/Scripts/pythonw.exe).Path
    $launcher = (Resolve-Path launch.py).Path
    $shell = New-Object -ComObject WScript.Shell
    $folders = @('Programs')
    if ($StartAtLogin) { $folders += 'Startup' }
    foreach ($folder in $folders) {
        $path = Join-Path ([Environment]::GetFolderPath($folder)) 'Repolytix.lnk'
        $shortcut = $shell.CreateShortcut($path)
        if ((Test-Path -LiteralPath $path) -and $shortcut.TargetPath -ne $pythonw) {
            throw "A different shortcut exists at $path"
        }
        $shortcut.TargetPath = $pythonw
        $shortcut.WorkingDirectory = $PSScriptRoot
        $shortcut.Arguments = '"' + $launcher + '"'
        if ($folder -eq 'Startup') { $shortcut.Arguments += ' --no-browser' }
        $shortcut.Description = 'Repolytix local UI and API'
        $shortcut.Save()
    }
    Write-Output 'Open Repolytix from the Windows Start menu.'
} finally {
    Pop-Location
}
