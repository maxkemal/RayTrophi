' RayTrophi Perception Control Panel - 1-Click Silent Desktop Launcher
' Starts the local perception web manager silently (no console window, no admin needed)
' if port 9710 is not already listening, then opens http://127.0.0.1:9710 in the browser.
Option Explicit

Dim fso, shell, scriptDir, parentDir, rootDir
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
parentDir = fso.GetParentFolderName(scriptDir)
rootDir = fso.GetParentFolderName(parentDir)

Function FindFirstFile(candidates)
    Dim p
    For Each p In candidates
        If fso.FileExists(p) Then
            FindFirstFile = fso.GetAbsolutePathName(p)
            Exit Function
        End If
    Next
    FindFirstFile = ""
End Function

Function IsServerAlive(url)
    On Error Resume Next
    Dim http
    Set http = CreateObject("MSXML2.ServerXMLHTTP.6.0")
    http.setTimeouts 500, 500, 500, 500
    http.Open "GET", url, False
    http.setRequestHeader "Cache-Control", "no-cache"
    http.Send
    If Err.Number = 0 And http.Status >= 100 Then
        IsServerAlive = True
    Else
        IsServerAlive = False
    End If
    Err.Clear
    On Error GoTo 0
End Function

Function IsManagerAlive(url)
    On Error Resume Next
    Dim http, body
    Set http = CreateObject("MSXML2.ServerXMLHTTP.6.0")
    http.setTimeouts 500, 500, 500, 500
    http.Open "GET", url, False
    http.setRequestHeader "Cache-Control", "no-cache"
    http.Send
    body = LCase(http.responseText)
    IsManagerAlive = (Err.Number = 0 And http.Status = 200 And _
        InStr(body, """machine_name""") > 0 And InStr(body, """rig_saved""") > 0)
    Err.Clear
    On Error GoTo 0
End Function

Function CheckPythonDeps(executable)
    On Error Resume Next
    Dim probe, rc, command, attempt
    command = """" & executable & """ -c ""import mediapipe,cv2,numpy"""
    Set probe = shell.Exec(command)
    If Err.Number <> 0 Then
        CheckPythonDeps = False
        Exit Function
    End If
    For attempt = 1 To 200
        If probe.Status <> 0 Then Exit For
        WScript.Sleep 50
    Next
    If probe.Status = 0 Then
        probe.Terminate
        CheckPythonDeps = False
        Exit Function
    End If
    rc = probe.ExitCode
    CheckPythonDeps = (Err.Number = 0 And rc = 0)
    Err.Clear
    On Error GoTo 0
End Function

Dim pythonExe, cliPath, workDir, cmd, i
pythonExe = FindFirstFile(Array( _
    fso.BuildPath(scriptDir, "perception\python\pythonw.exe"), _
    fso.BuildPath(scriptDir, "perception\python\python.exe"), _
    fso.BuildPath(scriptDir, "..\perception\python\pythonw.exe"), _
    fso.BuildPath(scriptDir, "..\perception\python\python.exe"), _
    fso.BuildPath(parentDir, "python\pythonw.exe"), _
    fso.BuildPath(parentDir, "python\python.exe"), _
    fso.BuildPath(parentDir, ".venv\Scripts\pythonw.exe"), _
    fso.BuildPath(parentDir, ".venv\Scripts\python.exe"), _
    fso.BuildPath(rootDir, "tools\perception_bridge\.venv\Scripts\pythonw.exe"), _
    fso.BuildPath(rootDir, "tools\perception_bridge\.venv\Scripts\python.exe") _
))

cliPath = FindFirstFile(Array( _
    fso.BuildPath(scriptDir, "perception\bridge\multisensor\cli.py"), _
    fso.BuildPath(scriptDir, "..\perception\bridge\multisensor\cli.py"), _
    fso.BuildPath(parentDir, "bridge\multisensor\cli.py"), _
    fso.BuildPath(parentDir, "multisensor\cli.py"), _
    fso.BuildPath(rootDir, "tools\perception_bridge\multisensor\cli.py") _
))

If pythonExe = "" Then
    ' Development checkout fallback: use the first python.exe on PATH.
    pythonExe = "python.exe"
End If
If cliPath = "" Then
    MsgBox "RayTrophi Algilama bilesenleri bulunamadi." & vbCrLf & _
           "Python: " & pythonExe & vbCrLf & "CLI: " & cliPath, vbCritical, "RayTrophi Kontrol Paneli"
    WScript.Quit 1
End If

Dim panelUrl, probeUrl, pythonProbe
panelUrl = "http://127.0.0.1:9710"
probeUrl = panelUrl & "/api/node/status"
If IsManagerAlive(probeUrl) Then
    shell.Run panelUrl, 1, False
    WScript.Quit 0
End If
If IsServerAlive(panelUrl) Then
    MsgBox "9710 portu baska bir uygulama tarafindan kullaniliyor." & vbCrLf & _
           "Varsa eski RayTrophi panelini kapatip tekrar deneyin.", vbExclamation, "RayTrophi Kontrol Paneli"
    WScript.Quit 1
End If

pythonProbe = pythonExe
If LCase(fso.GetFileName(pythonExe)) = "pythonw.exe" Then
    If fso.FileExists(fso.BuildPath(fso.GetParentFolderName(pythonExe), "python.exe")) Then
        pythonProbe = fso.BuildPath(fso.GetParentFolderName(pythonExe), "python.exe")
    End If
End If
If Not CheckPythonDeps(pythonProbe) Then
    MsgBox "Algilama icin gerekli Python bilesenleri yuklenemedi." & vbCrLf & _
           "RayTrophiPlayer.zip dosyasinin tamamini yeni bir klasore cikarin." & vbCrLf & _
           "Python: " & pythonProbe, vbCritical, "RayTrophi Kontrol Paneli"
    WScript.Quit 2
End If

workDir = fso.GetParentFolderName(fso.GetParentFolderName(cliPath))

If Not IsManagerAlive(probeUrl) Then
    shell.CurrentDirectory = workDir
    cmd = """" & pythonExe & """ """ & cliPath & """ manager --host 127.0.0.1 --web-port 9710"
    shell.Run cmd, 0, False
    For i = 1 To 30
        WScript.Sleep 200
        If IsManagerAlive(probeUrl) Then Exit For
    Next
End If

If Not IsManagerAlive(probeUrl) Then
    If IsServerAlive(probeUrl) Then
        MsgBox "9710 portu baska bir uygulama tarafindan kullaniliyor." & vbCrLf & _
               "O uygulamayi kapatip tekrar deneyin.", vbExclamation, "RayTrophi Kontrol Paneli"
    Else
        MsgBox "Algilama Web Servisi baslatilamadi (port 9710 yanit vermiyor)." & vbCrLf & _
               "PERCEPTION_FIELD_GUIDE.md dosyasindaki komut satiri yolunu deneyin.", vbExclamation, "RayTrophi Kontrol Paneli"
    End If
    WScript.Quit 1
End If

shell.Run panelUrl, 1, False
