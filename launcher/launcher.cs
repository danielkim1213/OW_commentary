// 콘솔 창 없이 프로그램을 켜는 작은 실행 파일. build.py가 두 프로그램용으로 한 번씩 컴파일한다.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
using System.Windows.Forms;

#if TRAINER
[assembly: AssemblyTitle("오버워치 해설 학습")]
[assembly: AssemblyProduct("오버워치 해설 학습")]
#else
[assembly: AssemblyTitle("오버워치 해설")]
[assembly: AssemblyProduct("오버워치 해설")]
#endif
[assembly: AssemblyVersion("0.1.0.0")]

static class Launcher
{
#if TRAINER
    const string Title = "오버워치 해설 학습", Env = "trainer", Module = "owc_trainer";
#else
    const string Title = "오버워치 해설", Env = "client", Module = "owc_client";
#endif
    const int Keep = 12;

    [STAThread]
    static int Main()
    {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        if (!Directory.Exists(Path.Combine(root, Env, Module)))
            return Fail("프로젝트 폴더를 찾을 수 없습니다. 이 실행 파일은 프로젝트 폴더 안에 두고, 다른 곳에서는 바로 가기를 만들어 써 주세요.");
        string data = Environment.GetEnvironmentVariable("OWC_DATA_DIR");
        if (string.IsNullOrEmpty(data))
            data = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "OW_commentary_data");
        string python = Path.Combine(data, "envs", Env, "Scripts", "python.exe");
        if (!File.Exists(python))
            return Fail("파이썬 환경을 찾을 수 없습니다.\n" + python);

        // pythonw.exe에는 출력 통로가 없어 진행률을 찍는 라이브러리가 멈출 수 있다. 그래서 python.exe를 콘솔만 숨겨 켠다
        var info = new ProcessStartInfo(python, "-X utf8 -m " + Module)
        {
            WorkingDirectory = root,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };
        var last = new Queue<string>();
        try
        {
            using (var p = new Process { StartInfo = info })
            {
                p.OutputDataReceived += delegate { };
                p.ErrorDataReceived += (s, e) =>
                {
                    if (e.Data == null) return;
                    lock (last)
                    {
                        last.Enqueue(e.Data);
                        if (last.Count > Keep) last.Dequeue();
                    }
                };
                p.Start();
                p.StandardInput.Close();
                p.BeginOutputReadLine();
                p.BeginErrorReadLine();
                p.WaitForExit();
                string text;
                lock (last) text = string.Join("\n", last.ToArray());
                // 프로그램이 스스로 알리고 끝낸 오류는 출력이 없다. 화면을 띄우기도 전에 멈춘 것만 여기서 알린다
                if (p.ExitCode != 0 && text.Length > 0)
                    return Fail("프로그램이 오류로 끝났습니다.\n\n" + text);
                return p.ExitCode;
            }
        }
        catch (Exception e)
        {
            return Fail("프로그램을 켜지 못했습니다.\n" + e.Message);
        }
    }

    static int Fail(string text)
    {
        MessageBox.Show(text, Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
        return 1;
    }
}
