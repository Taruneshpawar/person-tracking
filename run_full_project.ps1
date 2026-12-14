param(
    [Parameter(Mandatory = $true)]
    [string]$Source,

    [string]$OutputVideo,

    [ValidateRange(0.0001, 0.9999)]
    [double]$Threshold = 0.5,

    [ValidateSet("cpu", "cuda")]
    [string]$Device = "cpu"
)

$project = Join-Path $PSScriptRoot "pyrack_shreyas_v3"
Set-Location $project

$arguments = @(
    "run_full_project.py",
    "--source", $Source,
    "--threshold", $Threshold,
    "--device", $Device
)
if ($OutputVideo) {
    $arguments += @("--output-video", $OutputVideo)
}

& ".\.venv\Scripts\python.exe" @arguments
exit $LASTEXITCODE
