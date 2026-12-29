//! How connections are set up: the encryption, and what each may take up.

use std::sync::Arc;

use quinn::crypto::rustls::{QuicClientConfig, QuicServerConfig};
use quinn::{ClientConfig, IdleTimeout, ServerConfig, TransportConfig, VarInt};
use rustls::server::{AlwaysResolvesServerRawPublicKeys, NoServerSessionStorage};
use rustls::version::TLS13;

use super::identity::{HostKey, Identity, OnlyHost};
use crate::message::MAX_MESSAGE_BYTES;
use crate::timing::SILENCE_TIMEOUT;

// The same for every engine version, so that two that differ can still say so.
const PROTOCOL: &[u8] = b"concinnity-net";

// Reliable messages the other side may have on the way. They are few and short.
const RELIABLE_WINDOW: u32 = 8 * 1024;
const _: () = assert!(RELIABLE_WINDOW as usize >= 2 * MAX_MESSAGE_BYTES);

// Datagrams kept on each side before the oldest is dropped.
const DATAGRAM_BUFFER: usize = 64 * 1024;

// Packets kept from connections the host has not decided on, which it does at
// once.
const UNDECIDED: usize = 64;
const UNDECIDED_BYTES: u64 = 16 * 1024;

/// How a host takes connections.
pub(super) fn server(identity: &Identity) -> Option<ServerConfig> {
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let keys = AlwaysResolvesServerRawPublicKeys::new(identity.certified.clone());
    let mut tls = rustls::ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&TLS13])
        .ok()?
        .with_no_client_auth()
        .with_cert_resolver(Arc::new(keys));
    tls.alpn_protocols = vec![PROTOCOL.to_vec()];
    // Every connection starts from nothing.
    tls.session_storage = Arc::new(NoServerSessionStorage {});
    tls.send_tls13_tickets = 0;

    let mut config = ServerConfig::with_crypto(Arc::new(QuicServerConfig::try_from(tls).ok()?));
    config
        .transport_config(Arc::new(limits()))
        // A player cannot carry a connection to another network.
        .migration(false)
        .max_incoming(UNDECIDED)
        .incoming_buffer_size(UNDECIDED_BYTES)
        .incoming_buffer_size_total(UNDECIDED_BYTES * 16);
    Some(config)
}

/// How a player connects to the host with this key, and to no other.
pub(super) fn client(key: HostKey) -> Option<ClientConfig> {
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let only_host = OnlyHost {
        key,
        algorithms: provider.signature_verification_algorithms,
    };
    let mut tls = rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&TLS13])
        .ok()?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(only_host))
        .with_no_client_auth();
    tls.alpn_protocols = vec![PROTOCOL.to_vec()];
    tls.enable_sni = false;
    tls.resumption = rustls::client::Resumption::disabled();

    let mut config = ClientConfig::new(Arc::new(QuicClientConfig::try_from(tls).ok()?));
    config.transport_config(Arc::new(limits()));
    Some(config)
}

fn limits() -> TransportConfig {
    let mut config = TransportConfig::default();
    config
        // One stream each way carries the reliable messages.
        .max_concurrent_uni_streams(VarInt::from_u32(1))
        .max_concurrent_bidi_streams(VarInt::from_u32(0))
        .stream_receive_window(VarInt::from_u32(RELIABLE_WINDOW))
        .receive_window(VarInt::from_u32(RELIABLE_WINDOW))
        .send_window(u64::from(RELIABLE_WINDOW))
        .datagram_receive_buffer_size(Some(DATAGRAM_BUFFER))
        .datagram_send_buffer_size(DATAGRAM_BUFFER)
        .max_idle_timeout(IdleTimeout::try_from(SILENCE_TIMEOUT).ok());
    config
}
