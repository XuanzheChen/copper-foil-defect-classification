$ErrorActionPreference = "Stop"

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing

$settingsPath = "HKCU:\Software\CopperFoilClassifier"

function Show-Message {
    param(
        [string]$Text,
        [string]$Title = "Copper Foil Classifier Setup",
        [System.Windows.Forms.MessageBoxButtons]$Buttons = [System.Windows.Forms.MessageBoxButtons]::OK,
        [System.Windows.Forms.MessageBoxIcon]$Icon = [System.Windows.Forms.MessageBoxIcon]::Information
    )
    return [System.Windows.Forms.MessageBox]::Show($Text, $Title, $Buttons, $Icon)
}

try {
    $payload = Join-Path $PSScriptRoot "payload.zip"
    if (-not (Test-Path -LiteralPath $payload)) {
        throw "The installer payload is missing."
    }

    $dialog = New-Object System.Windows.Forms.FolderBrowserDialog
    $dialog.Description = "Select the parent folder. CopperFoilClassifier will be created inside it."
    $dialog.ShowNewFolderButton = $true
    $savedInstallRoot = (Get-ItemProperty -LiteralPath $settingsPath -Name InstallRoot -ErrorAction SilentlyContinue).InstallRoot
    if (-not $savedInstallRoot) {
        $existingShortcut = Join-Path ([Environment]::GetFolderPath("Desktop")) "Copper Foil Classifier.lnk"
        if (Test-Path -LiteralPath $existingShortcut -PathType Leaf) {
            $shortcutShell = New-Object -ComObject WScript.Shell
            $existingTarget = $shortcutShell.CreateShortcut($existingShortcut).TargetPath
            if ($existingTarget -and (Test-Path -LiteralPath $existingTarget -PathType Leaf)) {
                $savedInstallRoot = Split-Path -Parent (Split-Path -Parent $existingTarget)
            }
        }
    }
    if ($savedInstallRoot -and (Test-Path -LiteralPath $savedInstallRoot -PathType Container)) {
        $dialog.SelectedPath = $savedInstallRoot
    } else {
        $dialog.SelectedPath = [Environment]::GetFolderPath("LocalApplicationData")
    }
    if ($dialog.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) {
        exit 0
    }

    $installRoot = $dialog.SelectedPath
    $appDirectory = Join-Path $installRoot "CopperFoilClassifier"
    if (Test-Path -LiteralPath $appDirectory) {
        $choice = Show-Message -Text "CopperFoilClassifier already exists in this location. Replace matching files?" -Buttons YesNo -Icon Warning
        if ($choice -ne [System.Windows.Forms.DialogResult]::Yes) {
            exit 0
        }
    }

    $createShortcut = Show-Message -Text "Create a desktop shortcut?" -Buttons YesNo -Icon Question

    $progress = New-Object System.Windows.Forms.Form
    $progress.Text = "Copper Foil Classifier Setup"
    $progress.StartPosition = "CenterScreen"
    $progress.FormBorderStyle = "FixedDialog"
    $progress.ControlBox = $false
    $progress.ClientSize = New-Object System.Drawing.Size(420, 95)

    $label = New-Object System.Windows.Forms.Label
    $label.Text = "Installing files. This can take several minutes..."
    $label.AutoSize = $true
    $label.Location = New-Object System.Drawing.Point(20, 18)
    $progress.Controls.Add($label)

    $bar = New-Object System.Windows.Forms.ProgressBar
    $bar.Style = "Marquee"
    $bar.MarqueeAnimationSpeed = 25
    $bar.Location = New-Object System.Drawing.Point(20, 48)
    $bar.Size = New-Object System.Drawing.Size(380, 22)
    $progress.Controls.Add($bar)
    $progress.Show()
    $progress.Refresh()

    Expand-Archive -LiteralPath $payload -DestinationPath $installRoot -Force
    $executable = Join-Path $appDirectory "CopperFoilClassifier.exe"
    if (-not (Test-Path -LiteralPath $executable)) {
        throw "Installation completed without the main executable."
    }

    New-Item -Path $settingsPath -Force | Out-Null
    Set-ItemProperty -LiteralPath $settingsPath -Name InstallRoot -Value $installRoot

    if ($createShortcut -eq [System.Windows.Forms.DialogResult]::Yes) {
        $desktop = [Environment]::GetFolderPath("Desktop")
        $shortcutPath = Join-Path $desktop "Copper Foil Classifier.lnk"
        $shell = New-Object -ComObject WScript.Shell
        $shortcut = $shell.CreateShortcut($shortcutPath)
        $shortcut.TargetPath = $executable
        $shortcut.WorkingDirectory = $appDirectory
        $shortcut.IconLocation = "$executable,0"
        $shortcut.Save()
    }

    $progress.Close()
    $launch = Show-Message -Text "Installation completed:`n$appDirectory`n`nLaunch Copper Foil Classifier now?" -Buttons YesNo -Icon Information
    if ($launch -eq [System.Windows.Forms.DialogResult]::Yes) {
        Start-Process -FilePath $executable -WorkingDirectory $appDirectory
    }
} catch {
    if ($progress -and -not $progress.IsDisposed) {
        $progress.Close()
    }
    Show-Message -Text "Installation failed:`n$($_.Exception.Message)" -Icon Error | Out-Null
    exit 1
}
