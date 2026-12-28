# Create a single IP-specific server certificate. No certificate store or trust changes.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ipaddress]$Address,
    [Parameter(Mandatory)][string]$CertFile,
    [Parameter(Mandatory)][string]$KeyFile
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $CertFile) { throw 'Certificate already exists' }
if (Test-Path -LiteralPath $KeyFile) { throw 'Key already exists' }
$rsa = [System.Security.Cryptography.RSA]::Create(3072)
try {
    $request = [System.Security.Cryptography.X509Certificates.CertificateRequest]::new(
        "CN=Arclume $Address", $rsa, [System.Security.Cryptography.HashAlgorithmName]::SHA256,
        [System.Security.Cryptography.RSASignaturePadding]::Pkcs1)
    $names = [System.Security.Cryptography.X509Certificates.SubjectAlternativeNameBuilder]::new()
    $names.AddIpAddress($Address)
    $request.CertificateExtensions.Add($names.Build())
    $request.CertificateExtensions.Add([System.Security.Cryptography.X509Certificates.X509BasicConstraintsExtension]::new($false,$false,0,$true))
    $request.CertificateExtensions.Add([System.Security.Cryptography.X509Certificates.X509KeyUsageExtension]::new(
        [System.Security.Cryptography.X509Certificates.X509KeyUsageFlags]::DigitalSignature,$true))
    $purposes = [System.Security.Cryptography.OidCollection]::new()
    [void]$purposes.Add([System.Security.Cryptography.Oid]::new('1.3.6.1.5.5.7.3.1'))
    $request.CertificateExtensions.Add([System.Security.Cryptography.X509Certificates.X509EnhancedKeyUsageExtension]::new($purposes,$false))
    $request.CertificateExtensions.Add([System.Security.Cryptography.X509Certificates.X509SubjectKeyIdentifierExtension]::new($request.PublicKey,$false))
    $now = [DateTimeOffset]::UtcNow
    $certificate = $request.CreateSelfSigned($now.AddMinutes(-10),$now.AddDays(365))
    try {
        [IO.File]::WriteAllText($KeyFile,$rsa.ExportPkcs8PrivateKeyPem(),[Text.Encoding]::ASCII)
        [IO.File]::WriteAllText($CertFile,$certificate.ExportCertificatePem(),[Text.Encoding]::ASCII)
    } finally { $certificate.Dispose() }
} finally { $rsa.Dispose() }
