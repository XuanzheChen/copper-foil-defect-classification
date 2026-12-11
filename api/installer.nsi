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

Section
  SetOverwrite on
  SetOutPath "$INSTDIR"
!ifdef GOLD_PAYLOAD
  IfErrors install_failed
  InitPluginsDir
  SetCompress off
  File "/oname=$PLUGINSDIR\payload.zip" "payload.zip"
  IfErrors install_failed
  nsExec::ExecToLog '"$SYSDIR\tar.exe" -xf "$PLUGINSDIR\payload.zip" --strip-components 1 -C "$INSTDIR"'
  Pop $0
  StrCmp $0 "0" done install_failed
!else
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
