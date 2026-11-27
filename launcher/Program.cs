// KFX漫画增强工具 —— 单入口启动器（C# / .NET Framework 4.x / WinExe）
//
// 职责：用户眼里只有一个 exe。双击它 → 找到工程根 → 用工程自带的
// runtime\python\pythonw.exe 跑 app\main.pyw，然后原样透传退出码。
//
// 编译（tools\build_launcher.ps1 会调用）：
//   C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe
//     /target:winexe /optimize+ /platform:anycpu
//     /out:"<工程根>\KFX漫画增强工具.exe" launcher\Program.cs
//
// 行为要点：
//   * 工程根 = 本 exe 所在目录（若该目录没有 app\main.pyw，最多向上找 2 层，
//     方便把 exe 放进子目录做快捷方式）；也可用环境变量 KFX_MANGA_ROOT 指定。
//   * 工作目录固定为工程根，否则 app\paths.py 之外的相对路径会漂。
//   * 参数原样透传（拖拽 .kfx 到 exe 上就是把路径当第一个参数）。
//   * 退出码透传：worker/GUI 返回几，启动器就返回几。
//   * 加 -console（或 --console）走 python.exe 并附着控制台，方便看 traceback。
//   * 缺文件 → 中文 MessageBox，返回 9009（不弹窗直接退出会让用户一脸茫然）。
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Windows.Forms;

namespace KfxMangaLauncher
{
    internal static class Program
    {
        private const string AppTitle = "KFX漫画增强工具";
        private const string EntryRelative = @"app\main.pyw";
        private const string PythonwRelative = @"runtime\python\pythonw.exe";
        private const string PythonRelative = @"runtime\python\python.exe";
        private const string TorchDirRelative = @"runtime\python\Lib\site-packages\torch";
        private const string ReadyMarkerRelative = @"runtime\python\.runtime_ready";
        private const string SetupScriptRelative = @"tools\setup_runtime.ps1";
        private const string RootEnvVar = "KFX_MANGA_ROOT";

        private const int AttachParentProcess = -1;
        private const int ExitMissingFile = 9009;
        private const int ExitInternalError = 9010;

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool AllocConsole();

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool AttachConsole(int dwProcessId);

        [STAThread]
        private static int Main(string[] args)
        {
            try
            {
                return Run(args);
            }
            catch (Exception ex)
            {
                ShowError("启动器内部错误：\r\n" + ex.Message + "\r\n\r\n" + ex);
                return ExitInternalError;
            }
        }

        private static int Run(string[] args)
        {
            bool console = false;
            var passThrough = new List<string>();
            foreach (string raw in args)
            {
                string arg = raw ?? string.Empty;
                if (string.Equals(arg, "-console", StringComparison.OrdinalIgnoreCase) ||
                    string.Equals(arg, "--console", StringComparison.OrdinalIgnoreCase) ||
                    string.Equals(arg, "/console", StringComparison.OrdinalIgnoreCase))
                {
                    console = true;
                }
                else
                {
                    passThrough.Add(arg);
                }
            }

            if (console)
            {
                // 父进程通常没有控制台（winexe），先试着附着，再自己开一个。
                if (!AttachConsole(AttachParentProcess))
                {
                    AllocConsole();
                }
                Console.OutputEncoding = Encoding.UTF8;
            }

            string exePath = ResolveExePath();
            string exeDir = Path.GetDirectoryName(exePath);
            string root = ResolveProjectRoot(exeDir);

            Log(console, "启动器     : " + exePath);
            Log(console, "工程根     : " + root);

            string entry = Path.Combine(root, EntryRelative);
            string pythonw = Path.Combine(root, PythonwRelative);
            string python = Path.Combine(root, PythonRelative);

            if (!File.Exists(entry))
            {
                Log(console, "缺少入口   : " + entry);
                ShowError(
                    "找不到界面入口文件：\r\n" + entry + "\r\n\r\n" +
                    "请确认 " + AppTitle + ".exe 就放在工具目录里（和 app、runtime 同级），" +
                    "不要单独把 exe 拷到别处运行。\r\n\r\n" +
                    "当前识别到的工具目录：\r\n" + root);
                return ExitMissingFile;
            }

            bool runtimeReady = File.Exists(pythonw) && File.Exists(python) &&
                                (Directory.Exists(Path.Combine(root, TorchDirRelative)) ||
                                 File.Exists(Path.Combine(root, ReadyMarkerRelative)));

            if (!runtimeReady)
            {
                string setupScript = Path.Combine(root, SetupScriptRelative);
                if (File.Exists(setupScript))
                {
                    Log(console, "首次运行，准备引导安装运行环境：" + setupScript);
                    DialogResult answer = MessageBox.Show(
                        "欢迎使用 " + AppTitle + "！\r\n\r\n" +
                        "首次运行需要自动下载独立的 Python 3.12 与 AI 推理运行环境" +
                        "（检测到 NVIDIA 显卡会自动安装 CUDA 加速版，否则安装 CPU 版）。\r\n\r\n" +
                        "• 仅首次需要联网，不会修改你的系统环境变量\r\n" +
                        "• 安装完成后会自动打开主界面，以后永久离线双击即用\r\n\r\n" +
                        "现在开始自动安装吗？",
                        AppTitle + " · 首次运行配置",
                        MessageBoxButtons.YesNo,
                        MessageBoxIcon.Information);

                    if (answer != DialogResult.Yes)
                    {
                        return 0;
                    }

                    int setupCode = RunRuntimeSetup(root, setupScript);
                    if (setupCode != 0)
                    {
                        return setupCode;
                    }
                }

                if (!File.Exists(pythonw) || !File.Exists(python))
                {
                    string missing = !File.Exists(pythonw) ? pythonw : python;
                    Log(console, "缺少运行时 : " + missing);
                    ShowError(
                        "找不到工具运行环境：\r\n" + missing + "\r\n\r\n" +
                        "请检查网络后重新双击 " + AppTitle + ".exe 自动安装运行环境，" +
                        "或确认发布包已完整解压。\r\n\r\n" +
                        "当前识别到的工具目录：\r\n" + root);
                    return ExitMissingFile;
                }
            }

            string interpreter = console ? python : pythonw;
            string arguments = Quote(entry);
            foreach (string arg in passThrough)
            {
                arguments += " " + Quote(arg);
            }

            var startInfo = new ProcessStartInfo
            {
                FileName = interpreter,
                Arguments = arguments,
                WorkingDirectory = root,
                UseShellExecute = false,
                CreateNoWindow = !console,
            };
            if (!console)
            {
                startInfo.WindowStyle = ProcessWindowStyle.Hidden;
            }

            Log(console, "解释器     : " + interpreter);
            Log(console, "命令行     : \"" + interpreter + "\" " + arguments);
            Log(console, "工作目录   : " + root);
            Log(console, string.Empty);

            using (Process child = Process.Start(startInfo))
            {
                if (child == null)
                {
                    ShowError("无法启动运行环境：\r\n" + interpreter);
                    return ExitInternalError;
                }

                child.WaitForExit();
                Log(console, string.Empty);
                Log(console, "退出码     : " + child.ExitCode);
                return child.ExitCode;
            }
        }

        /// <summary>取本 exe 的物理路径（不用 Application.ExecutablePath 的快捷方式解析）。</summary>
        private static string ResolveExePath()
        {
            try
            {
                string location = Assembly.GetExecutingAssembly().Location;
                if (!string.IsNullOrEmpty(location))
                {
                    return Path.GetFullPath(location);
                }
            }
            catch (NotSupportedException)
            {
                // 单文件/影子复制场景下 Location 为空，退回命令行 argv[0]。
            }

            string argv0 = Environment.GetCommandLineArgs()[0];
            return Path.GetFullPath(argv0);
        }

        /// <summary>定位工程根：环境变量 → 自身目录 → 向上最多 2 层。</summary>
        private static string ResolveProjectRoot(string exeDir)
        {
            string overrideRoot = Environment.GetEnvironmentVariable(RootEnvVar);
            if (!string.IsNullOrEmpty(overrideRoot))
            {
                try
                {
                    string full = Path.GetFullPath(overrideRoot);
                    if (Directory.Exists(full))
                    {
                        return full.TrimEnd(Path.DirectorySeparatorChar);
                    }
                }
                catch (Exception)
                {
                    // 环境变量写错就当没写，继续按 exe 目录找。
                }
            }

            string candidate = exeDir;
            for (int depth = 0; depth < 3 && !string.IsNullOrEmpty(candidate); depth++)
            {
                if (File.Exists(Path.Combine(candidate, EntryRelative)))
                {
                    return candidate;
                }
                candidate = Path.GetDirectoryName(candidate);
            }

            return exeDir;
        }

        /// <summary>Windows 命令行引号规则：反斜杠只在引号前成对翻倍。</summary>
        private static string Quote(string value)
        {
            if (string.IsNullOrEmpty(value))
            {
                return "\"\"";
            }

            bool needsQuotes = value.IndexOf(' ') >= 0 || value.IndexOf('\t') >= 0 ||
                               value.IndexOf('"') >= 0 || value.IndexOf('\n') >= 0 ||
                               value.IndexOf('\v') >= 0;
            if (!needsQuotes)
            {
                return value;
            }

            var sb = new StringBuilder();
            sb.Append('"');
            int backslashes = 0;
            foreach (char ch in value)
            {
                if (ch == '\\')
                {
                    backslashes++;
                    continue;
                }
                if (ch == '"')
                {
                    sb.Append('\\', backslashes * 2 + 1);
                    sb.Append('"');
                    backslashes = 0;
                    continue;
                }
                if (backslashes > 0)
                {
                    sb.Append('\\', backslashes);
                    backslashes = 0;
                }
                sb.Append(ch);
            }
            if (backslashes > 0)
            {
                // 结尾的反斜杠会跟收尾引号粘一起，必须翻倍。
                sb.Append('\\', backslashes * 2);
            }
            sb.Append('"');
            return sb.ToString();
        }

        private static void Log(bool console, string text)
        {
            if (!console)
            {
                return;
            }
            try
            {
                Console.WriteLine(text);
            }
            catch (Exception)
            {
                // 控制台已关闭时不要因为日志把启动搞崩。
            }
        }

        private static int RunRuntimeSetup(string root, string setupScript)
        {
            var setupInfo = new ProcessStartInfo
            {
                FileName = "powershell.exe",
                Arguments = "-NoProfile -ExecutionPolicy Bypass -File " + Quote(setupScript),
                WorkingDirectory = root,
                UseShellExecute = true,
            };
            using (Process installer = Process.Start(setupInfo))
            {
                if (installer == null)
                {
                    ShowError("无法启动 PowerShell 运行环境安装脚本：\r\n" + setupScript);
                    return ExitInternalError;
                }
                installer.WaitForExit();
                return installer.ExitCode;
            }
        }

        private static void ShowError(string message)
        {
            try
            {
                Console.Error.WriteLine(message);
            }
            catch (Exception)
            {
                // 没有控制台，忽略。
            }

            MessageBox.Show(message, AppTitle, MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }
}
