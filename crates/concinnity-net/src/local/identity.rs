//! The key pair that makes a host the same one each time it is reached.

use std::sync::Arc;

use aws_lc_rs::signature::{Ed25519KeyPair, KeyPair};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{WebPkiSupportedAlgorithms, verify_tls13_signature_with_raw_key};
use rustls::pki_types::{
    CertificateDer, PrivatePkcs8KeyDer, ServerName, SubjectPublicKeyInfoDer, UnixTime, alg_id,
};
use rustls::sign::{CertifiedKey, public_key_to_spki};
use rustls::{CertificateError, DigitallySignedStruct, Error, PeerIncompatible, SignatureScheme};
use serde::{Deserialize, Serialize};

/// The public half of a host's key pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct HostKey(pub(super) [u8; 32]);

impl HostKey {
    // As it is sent when connecting.
    fn encode(&self) -> SubjectPublicKeyInfoDer<'static> {
        public_key_to_spki(&alg_id::ED25519, self.0)
    }
}

/// A host's key pair, made anew each time a world opens and never saved.
pub(super) struct Identity {
    pub(super) key: HostKey,
    pub(super) certified: Arc<CertifiedKey>,
}

impl Identity {
    /// `None` when the system could not make one.
    pub(super) fn generate() -> Option<Self> {
        let pair = Ed25519KeyPair::generate().ok()?;
        let key = HostKey(pair.public_key().as_ref().try_into().ok()?);
        let private = pair.to_pkcs8().ok()?;
        let private = PrivatePkcs8KeyDer::from(private.as_ref());
        let private = rustls::crypto::aws_lc_rs::sign::any_eddsa_type(&private).ok()?;
        let public = CertificateDer::from(key.encode().to_vec());
        let certified = Arc::new(CertifiedKey::new(vec![public], private));
        Some(Self { key, certified })
    }
}

/// Accepts one host, by its key.
#[derive(Debug)]
pub(super) struct OnlyHost {
    pub(super) key: HostKey,
    pub(super) algorithms: WebPkiSupportedAlgorithms,
}

impl ServerCertVerifier for OnlyHost {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, Error> {
        if end_entity.as_ref() == self.key.encode().as_ref() {
            Ok(ServerCertVerified::assertion())
        } else {
            Err(CertificateError::ApplicationVerificationFailure.into())
        }
    }

    // QUIC always uses TLS 1.3.
    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _signature: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        Err(PeerIncompatible::Tls12NotOffered.into())
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        signature: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        let key = SubjectPublicKeyInfoDer::from(cert.as_ref());
        verify_tls13_signature_with_raw_key(message, &key, signature, &self.algorithms)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        vec![SignatureScheme::ED25519]
    }

    fn requires_raw_public_keys(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_host_with_the_right_key_is_accepted() {
        let (host, other) = (Identity::generate().unwrap(), Identity::generate().unwrap());
        let provider = rustls::crypto::aws_lc_rs::default_provider();
        let verifier = OnlyHost {
            key: host.key,
            algorithms: provider.signature_verification_algorithms,
        };
        let is_accepted = |identity: &Identity| {
            let name = "host".try_into().unwrap();
            let cert = &identity.certified.cert[0];
            let result = verifier.verify_server_cert(
                cert,
                &[],
                &name,
                &[],
                UnixTime::since_unix_epoch(std::time::Duration::ZERO),
            );
            result.is_ok()
        };
        assert!(is_accepted(&host));
        assert!(!is_accepted(&other));
    }
}
