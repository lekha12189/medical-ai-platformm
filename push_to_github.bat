@echo off
echo ========================================================
echo Pushing Medical AI Platform to GitHub...
echo Repository: https://github.com/lekha12189/medical-ai-platform.git
echo ========================================================

git push -u origin main

if %ERRORLEVEL% EQU 0 (
    echo.
    echo SUCCESS: Repository successfully pushed to GitHub!
    echo View repository at: https://github.com/lekha12189/medical-ai-platform
) else (
    echo.
    echo ERROR: Push failed. If permission was denied, make sure akshaykumar0891 is added as a collaborator on https://github.com/lekha12189/medical-ai-platform/settings/access
)
pause
