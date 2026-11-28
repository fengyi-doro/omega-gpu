param([ValidateSet('build','test')][string]$Action='test')
$ErrorActionPreference = 'Stop'
$p = [Diagnostics.Process]::GetCurrentProcess()
$p.ProcessorAffinity = [IntPtr]0x3000
$p.PriorityClass = 'Idle'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMEGA_OV_DEVICE = 'CPU'
$entry = if ($Action -eq 'build') { 'build_v5.py' } else { 'tests/acceptance.py' }
& python (Join-Path $PSScriptRoot $entry)
exit $LASTEXITCODE
