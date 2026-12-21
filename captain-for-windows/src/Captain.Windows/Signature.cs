// Who signed a copy of the app, as Windows reads its Authenticode signature (the Mac reads its code signature the same
// way, About.swift). Asked of WinVerifyTrust with no network (no revocation look-up, no certificate fetched): what this
// PC already knows. The signer's name is the certificate's own.

using System.Runtime.InteropServices;
using System.Security.Cryptography.X509Certificates;
using Captain.Core;

namespace Captain.Windows;

public static class Signatures
{
    /// This copy of the app (the .exe that is running).
    public static AppSignature Mine() => Read(Environment.ProcessPath ?? "");

    public static AppSignature Read(string path)
    {
        if (path.Length == 0 || !File.Exists(path)) return new AppSignature(AppSignature.Kinds.None);
        var hr = Verify(path);
        var kind = hr switch
        {
            0 => AppSignature.Kinds.Trusted,
            TRUST_E_NOSIGNATURE or TRUST_E_SUBJECT_FORM_UNKNOWN or TRUST_E_PROVIDER_UNKNOWN => AppSignature.Kinds.None,
            TRUST_E_BAD_DIGEST or CERT_E_REVOKED => AppSignature.Kinds.Broken,
            _ => AppSignature.Kinds.Untrusted,
        };
        if (kind == AppSignature.Kinds.None) return new AppSignature(kind);
        string signer = "", issuer = "";
        try
        {
#pragma warning disable SYSLIB0057 // the signer's certificate of a signed file: there is no loader for that
            using var cert = new X509Certificate2(X509Certificate.CreateFromSignedFile(path));
#pragma warning restore SYSLIB0057
            signer = cert.GetNameInfo(X509NameType.SimpleName, false);
            issuer = cert.GetNameInfo(X509NameType.SimpleName, true);
        }
        catch { }
        return new AppSignature(kind, signer, issuer == signer ? "" : issuer, Timestamped(path));
    }

    /// A countersignature (a timestamp) keeps the signature good after the certificate runs out.
    static bool Timestamped(string path)
    {
        try
        {
            if (!CryptQueryObject(1 /* file */, path, 0x400 /* PKCS7 signed embed */, 2 /* binary */, 0, out _, out _, out _, out var store, out var msg, out _))
                return false;
            if (store != IntPtr.Zero) CertCloseStore(store, 0);
            try
            {
                // CMSG_SIGNER_UNAUTH_ATTR_PARAM: the unsigned attributes, where an Authenticode timestamp goes.
                uint size = 0;
                if (!CryptMsgGetParam(msg, 10, 0, IntPtr.Zero, ref size) || size == 0) return false;
                var buf = Marshal.AllocHGlobal((int)size);
                try
                {
                    if (!CryptMsgGetParam(msg, 10, 0, buf, ref size)) return false;
                    var count = Marshal.ReadInt32(buf);
                    var attrs = Marshal.ReadIntPtr(buf, IntPtr.Size);
                    for (var i = 0; i < count; i++)
                    {
                        var oid = Marshal.PtrToStringAnsi(Marshal.ReadIntPtr(attrs, i * (IntPtr.Size * 3)));
                        // RFC 3161 timestamp, or the older Authenticode countersignature.
                        if (oid is "1.3.6.1.4.1.311.3.3.1" or "1.2.840.113549.1.9.6") return true;
                    }
                }
                finally { Marshal.FreeHGlobal(buf); }
            }
            finally { CryptMsgClose(msg); }
        }
        catch { }
        return false;
    }

    static int Verify(string path)
    {
        var file = new WINTRUST_FILE_INFO { cbStruct = (uint)Marshal.SizeOf<WINTRUST_FILE_INFO>(), pcwszFilePath = path };
        var filePtr = Marshal.AllocHGlobal(Marshal.SizeOf<WINTRUST_FILE_INFO>());
        try
        {
            Marshal.StructureToPtr(file, filePtr, false);
            var data = new WINTRUST_DATA
            {
                cbStruct = (uint)Marshal.SizeOf<WINTRUST_DATA>(),
                dwUIChoice = 2,                 // no window
                fdwRevocationChecks = 0,        // nothing asked of the network
                dwUnionChoice = 1,              // a file
                pFile = filePtr,
                dwStateAction = 1,              // verify
                dwProvFlags = 0x1000 | 0x40,    // cache only, no revocation check of the chain
            };
            var action = GenericVerifyV2;
            var hr = WinVerifyTrust(new IntPtr(-1), ref action, ref data);
            data.dwStateAction = 2;             // close
            WinVerifyTrust(new IntPtr(-1), ref action, ref data);
            Marshal.DestroyStructure<WINTRUST_FILE_INFO>(filePtr);
            return hr;
        }
        finally { Marshal.FreeHGlobal(filePtr); }
    }

    const int TRUST_E_NOSIGNATURE = unchecked((int)0x800B0100);
    const int TRUST_E_SUBJECT_FORM_UNKNOWN = unchecked((int)0x800B0003);
    const int TRUST_E_PROVIDER_UNKNOWN = unchecked((int)0x800B0001);
    const int TRUST_E_BAD_DIGEST = unchecked((int)0x80096010);
    const int CERT_E_REVOKED = unchecked((int)0x800B010C);
    static readonly Guid GenericVerifyV2 = new("00AAC56B-CD44-11d0-8CC2-00C04FC295EE");

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    struct WINTRUST_FILE_INFO
    {
        public uint cbStruct;
        [MarshalAs(UnmanagedType.LPWStr)] public string pcwszFilePath;
        public IntPtr hFile;
        public IntPtr pgKnownSubject;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct WINTRUST_DATA
    {
        public uint cbStruct;
        public IntPtr pPolicyCallbackData;
        public IntPtr pSIPClientData;
        public uint dwUIChoice;
        public uint fdwRevocationChecks;
        public uint dwUnionChoice;
        public IntPtr pFile;
        public uint dwStateAction;
        public IntPtr hWVTStateData;
        public IntPtr pwszURLReference;
        public uint dwProvFlags;
        public uint dwUIContext;
        public IntPtr pSignatureSettings;
    }

    [DllImport("wintrust.dll", ExactSpelling = true)]
    static extern int WinVerifyTrust(IntPtr hwnd, ref Guid action, ref WINTRUST_DATA data);

    [DllImport("crypt32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern bool CryptQueryObject(uint objectType, [MarshalAs(UnmanagedType.LPWStr)] string obj, uint expectedContent, uint expectedFormat,
        uint flags, out uint encoding, out uint contentType, out uint formatType, out IntPtr store, out IntPtr msg, out IntPtr context);

    [DllImport("crypt32.dll", SetLastError = true)]
    static extern bool CryptMsgGetParam(IntPtr msg, uint paramType, uint index, IntPtr data, ref uint size);

    [DllImport("crypt32.dll")]
    static extern bool CryptMsgClose(IntPtr msg);

    [DllImport("crypt32.dll")]
    static extern bool CertCloseStore(IntPtr store, uint flags);
}
