using System;
using System.Runtime.InteropServices;

namespace AetherTts
{
    [StructLayout(LayoutKind.Sequential)]
    public struct AetherTtsConfig
    {
        [MarshalAs(UnmanagedType.LPUTF8Str)] public string ModelDir;
        [MarshalAs(UnmanagedType.LPUTF8Str)] public string LexiconDir;
        public int UseInt8;
        public int NumThreads;
        [MarshalAs(UnmanagedType.LPUTF8Str)] public string Provider;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct AetherTtsStreamStats
    {
        public long TotalPhonemes;
        public long CommittedPhonemes;
        public long UncommittedPhonemes;
        public long TotalFrames;
        public long TotalSamples;
        public long SpeculativeEmits;
        public long PatchesApplied;
        public long PatchesClippedByCommit;
        public double TtfaMs;
        public double TotalMs;
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public delegate int AudioCallback(IntPtr samples, int nSamples, int isFinal, IntPtr userData);

    public static class NativeMethods
    {
        private const string LibName = "aethertts_c_api";

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern void AetherTtsDefaultConfig(ref AetherTtsConfig config);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr AetherTtsCreateEngine(ref AetherTtsConfig config);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern void AetherTtsDestroyEngine(IntPtr engine);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern int AetherTtsGetSampleRate(IntPtr engine);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr AetherTtsCreateStream(IntPtr engine, float speed);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern void AetherTtsDestroyStream(IntPtr stream);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern int AetherTtsStreamPushText(
            IntPtr stream,
            [MarshalAs(UnmanagedType.LPUTF8Str)] string utf8Text,
            AudioCallback callback,
            IntPtr userData);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern int AetherTtsStreamFinish(
            IntPtr stream,
            AudioCallback callback,
            IntPtr userData);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern void AetherTtsStreamGetStats(
            IntPtr stream,
            out AetherTtsStreamStats outStats);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr AetherTtsLastError();
    }
}
