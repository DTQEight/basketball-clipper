; ============================================================
;  篮球进球集锦助手 - Inno Setup 安装脚本
;
;  编译器（必须用 Inno Setup 7.x，别用 6.x）:
;    本机路径: %LOCALAPPDATA%\Programs\Inno Setup 7\ISCC.exe
;    原因: 官方 6.x 安装包不带简体中文语言文件 Languages\ChineseSimplified.isl，
;          用 6.x 编译会在 [Languages] 直接报
;          "Couldn't open include file ...\Languages\ChineseSimplified.isl"；
;          7.x 起才内置 ChineseSimplified.isl / ChineseTraditional.isl。
;
;  用法（cwd 必须是仓库根）:
;    1) 先出 PyInstaller onedir 载荷:
;       env\Scripts\python.exe -m PyInstaller build_exe.spec --noconfirm
;    2) 再编译安装包:
;       "%LOCALAPPDATA%\Programs\Inno Setup 7\ISCC.exe" installer\basketball-clipper.iss
;    单次编译约 16 分钟（LZMA2 固实压缩 5 GB 载荷）
;
;  产物:
;    dist\installer\BasketballClipper-Setup-<版本>.exe（约 2.2 GB，
;    超过 GitHub Release 单文件 2 GiB 上限，只能手动分发）
;
;  说明:
;    载荷使用 dist\basketball-clipper\ (PyInstaller onedir 目录版)
;    不使用单文件 exe，否则每次启动都要解压到临时目录
; ============================================================

#define MyAppName        "篮球进球集锦助手"
#define MyAppVersion     "1.5.1"
#define MyAppPublisher   "DTQEight"
#define MyAppURL         "https://github.com/DTQEight/basketball-clipper"
#define MyAppExeName     "basketball-clipper.exe"

[Setup]
; AppId 唯一标识本软件，升级安装时不会重复装一份，请勿随意修改
AppId={{B7C4E9A2-5D31-4F8E-9C6B-2A1D7E3F0B45}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
VersionInfoVersion={#MyAppVersion}
VersionInfoCompany={#MyAppPublisher}
VersionInfoDescription={#MyAppName} 安装程序
VersionInfoProductName={#MyAppName}

; 默认安装到 Program Files，该页允许用户自行修改
DefaultDirName={autopf}\Basketball Clipper
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
AllowNoIcons=yes

; 许可协议页
LicenseFile=LICENSE_CN.txt

; 仅支持 64 位 Windows
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0

; 写入 Program Files 需要管理员权限
PrivilegesRequired=admin

; 卸载信息
UninstallDisplayName={#MyAppName}
UninstallDisplayIcon={app}\{#MyAppExeName}

; 输出
OutputDir=..\dist\installer
OutputBaseFilename=BasketballClipper-Setup-{#MyAppVersion}
WizardStyle=modern

; 图标（安装程序自身 + 安装向导左上角）
SetupIconFile=..\assets\logo\installer.ico
WizardSmallImageFile=..\assets\logo\icon_64.png
SetupLogging=yes
CloseApplications=yes
RestartApplications=no

; 压缩（LZMA2 固实压缩，体积最小，编译耗时较长）
Compression=lzma2/max
SolidCompression=yes

[Languages]
Name: "chinesesimplified"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"; GroupDescription: "附加任务："; Flags: checkedonce

[Files]
; 整个 onedir 目录（含 _internal）原样安装
; 排除 cache：里面是打包机上跑测试留下的日志，带过去会污染目标机的
; CUDA 预热状态判断（warmup_status.log）和历史记录
Source: "..\dist\basketball-clipper\*"; DestDir: "{app}"; \
    Excludes: "\cache\*,__pycache__\*"; \
    Flags: ignoreversion recursesubdirs createallsubdirs

; VM 臂（VideoMAE）的 HuggingFace 本地缓存，约 330MB。
; 代码里强制 HF_HUB_OFFLINE=1（服务进程不允许联网下载），不把这份缓存带过去
; 目标机上 VM 臂必然加载失败。只取 hub 子树，其余 cache（日志/历史/clips）仍排除。
; 目标路径必须与 state._get_cache_root() 一致：冻结模式取「exe 同级 cache」，
; 而 goal_verifier._load_vm 把 HF_HOME 指到 CACHE_ROOT/hf。
Source: "..\cache\hf\hub\*"; DestDir: "{app}\cache\hf\hub"; \
    Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\卸载 {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "立即运行 {#MyAppName}"; \
    Flags: nowait postinstall skipifsilent

[UninstallDelete]
; 清掉运行期产生的缓存目录
Type: filesandordirs; Name: "{app}\cache"
Type: filesandordirs; Name: "{app}\__pycache__"
