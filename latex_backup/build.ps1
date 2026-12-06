param()

$ErrorActionPreference = 'Stop'
$sourceDir = $PSScriptRoot
$repoDir = Split-Path -Parent $sourceDir
$buildDir = Join-Path $repoDir 'tmp/pdfs/stage2-build'
$outputDir = Join-Path $repoDir 'output/pdf'
$jobName = 'SemEval_2025_Task_9_Etapa_I_II'

foreach ($program in @('pdflatex', 'bibtex')) {
    if (-not (Get-Command $program -ErrorAction SilentlyContinue)) {
        throw "Missing $program. Install a LaTeX distribution and add it to PATH."
    }
}
foreach ($directory in @($buildDir, $outputDir)) {
    New-Item -ItemType Directory -Force -Path $directory | Out-Null
}

Push-Location -LiteralPath $sourceDir
try {
    $pdfArgs = @('-interaction=nonstopmode', '-halt-on-error', '-file-line-error',
        "-output-directory=$buildDir", "-jobname=$jobName", 'main.tex')
    for ($pass = 1; $pass -le 3; $pass++) {
        $consoleLog = Join-Path $buildDir "pdflatex-pass-$pass.txt"
        # Windows PowerShell wraps native stderr (also font progress) as errors.
        $ErrorActionPreference = 'Continue'
        & pdflatex @pdfArgs 2>&1 | Out-File -LiteralPath $consoleLog -Encoding utf8
        $nativeExitCode = $LASTEXITCODE
        $ErrorActionPreference = 'Stop'
        if ($nativeExitCode -ne 0) {
            Get-Content -LiteralPath $consoleLog -Tail 35
            throw "pdfLaTeX pass $pass failed. See $consoleLog"
        }
        if ($pass -eq 1) {
            $bibLog = Join-Path $buildDir 'bibtex-console.txt'
            $ErrorActionPreference = 'Continue'
            & bibtex (Join-Path $buildDir $jobName) 2>&1 |
                Out-File -LiteralPath $bibLog -Encoding utf8
            $nativeExitCode = $LASTEXITCODE
            $ErrorActionPreference = 'Stop'
            if ($nativeExitCode -ne 0) {
                Get-Content -LiteralPath $bibLog -Tail 25
                throw "BibTeX failed. See $bibLog"
            }
        }
    }
    $builtPdf = Join-Path $buildDir "$jobName.pdf"
    if (-not (Test-Path -LiteralPath $builtPdf)) {
        throw 'The PDF was not created.'
    }
    $destination = Join-Path $outputDir "$jobName.pdf"
    Copy-Item -LiteralPath $builtPdf -Destination $destination -Force
    Write-Output "Built $destination"
}
finally {
    Pop-Location
}
