Unicode true
ManifestLongPathAware true
Name "CopperFoilClassifier"
OutFile "setup\CopperFoilClassifier-setup.exe"
InstallDir "$LOCALAPPDATA\CopperFoilClassifier"
RequestExecutionLevel user
SetCompressor /SOLID lzma

!include "MUI2.nsh"
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_LANGUAGE "SimpChinese"
!insertmacro MUI_LANGUAGE "English"

Section
  SetOverwrite on
  SetOutPath "$INSTDIR"
  File "dist\CopperFoilClassifier\CopperFoilClassifier.exe"
  IfErrors install_failed
  SetOutPath "$INSTDIR\_internal"
  File /r "dist\CopperFoilClassifier\_internal\*"
  IfErrors install_failed
  Goto done

install_failed:
  SetErrorLevel 1
  Abort
done:
SectionEnd
