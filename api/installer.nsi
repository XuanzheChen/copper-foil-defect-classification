Unicode true
ManifestLongPathAware true
Name "CopperFoilClassifier"
OutFile "setup\CopperFoilClassifier-setup.exe"
InstallDir "$LOCALAPPDATA\CopperFoilClassifier"
RequestExecutionLevel user
!ifdef GOLD_PAYLOAD
SetCompressor zlib
!else
SetCompressor /SOLID lzma
!endif

!include "MUI2.nsh"
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_LANGUAGE "SimpChinese"
!insertmacro MUI_LANGUAGE "English"

!ifdef GOLD_PAYLOAD
Var InteractiveInstall
Function .onInit
  IfSilent done
  StrCpy $InteractiveInstall 1
  ; The bundled script owns the interactive folder picker and confirmations.
  SetSilent silent
done:
FunctionEnd
!endif

Section
  SetOverwrite on
!ifdef GOLD_PAYLOAD
  InitPluginsDir
  SetOutPath "$PLUGINSDIR"
  SetCompress off
  File "payload.zip"
  File "install.ps1"
  IfErrors install_failed
  StrCmp $InteractiveInstall 1 0 silent_install
  ExecWait '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -STA -ExecutionPolicy Bypass -WindowStyle Hidden -File "$PLUGINSDIR\install.ps1"' $0
  IfErrors install_failed
  StrCmp $0 "0" done install_failed
silent_install:
  SetOutPath "$INSTDIR"
  IfErrors install_failed
  nsExec::ExecToLog '"$SYSDIR\tar.exe" -xf "$PLUGINSDIR\payload.zip" --strip-components 1 -C "$INSTDIR"'
  Pop $0
  StrCmp $0 "0" done install_failed
!else
  SetOutPath "$INSTDIR"
  File "dist\CopperFoilClassifier\CopperFoilClassifier.exe"
  IfErrors install_failed
  SetOutPath "$INSTDIR\_internal"
  File /r "dist\CopperFoilClassifier\_internal\*"
  IfErrors install_failed
  Goto done
!endif

install_failed:
  SetErrorLevel 1
  Abort
done:
SectionEnd
