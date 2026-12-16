//! Which user opened a loopback connection, where this machine says.

use std::net::{SocketAddr, TcpStream};

/// The far end of a connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::api) enum Peer {
    /// One whose user is not known.
    Unknown,
    /// The socket at `client` connected to this server's at `server`.
    Connected {
        client: SocketAddr,
        server: SocketAddr,
    },
    /// One opened by this user.
    #[cfg(test)]
    User(u32),
}

impl Peer {
    /// The peer on the far end of `stream`.
    pub(in crate::api) fn of(stream: &TcpStream) -> Self {
        match (stream.peer_addr(), stream.local_addr()) {
            (Ok(client), Ok(server)) => Self::Connected { client, server },
            _ => Self::Unknown,
        }
    }

    /// Whether `user` is known to have opened the connection.
    pub(in crate::api) fn is(self, user: u32) -> bool {
        match self {
            Self::Unknown => false,
            Self::Connected { client, server } => user_of(client, server) == Some(user),
            #[cfg(test)]
            Self::User(known) => known == user,
        }
    }
}

/// The user this process runs as, where a connection's user can be told.
#[cfg(target_os = "linux")]
#[expect(
    clippy::unnecessary_wraps,
    reason = "the other platforms cannot tell a connection's user"
)]
pub(in crate::api) fn this_user() -> Option<u32> {
    // SAFETY: geteuid takes no arguments, touches no memory and cannot fail.
    Some(unsafe { libc::geteuid() })
}

/// The user this process runs as, where a connection's user can be told.
#[cfg(not(target_os = "linux"))]
pub(in crate::api) fn this_user() -> Option<u32> {
    None
}

// The user whose socket at `client` is connected to `server`, from the
// kernel's tables of TCP sockets.
#[cfg(target_os = "linux")]
fn user_of(client: SocketAddr, server: SocketAddr) -> Option<u32> {
    let mut read = false;
    for table in ["/proc/net/tcp", "/proc/net/tcp6"] {
        match std::fs::read_to_string(table) {
            Ok(text) => {
                read = true;
                if let Some(user) = table::owner(&text, client, server) {
                    return Some(user);
                }
            }
            Err(e) => tracing::debug!("{table}: {e}"),
        }
    }
    if !read {
        tracing::warn!("no TCP table could be read, so no connection's user is known");
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn user_of(_client: SocketAddr, _server: SocketAddr) -> Option<u32> {
    None
}

// Reading the kernel's `/proc/net/tcp` and `/proc/net/tcp6` tables.
#[cfg(any(target_os = "linux", test))]
mod table {
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

    // A row's columns: its local and remote addresses, its state and its user.
    const LOCAL: usize = 1;
    const REMOTE: usize = 2;
    const STATE: usize = 3;
    const USER: usize = 7;

    // The state of a connected socket. A closed one's row names root.
    const ESTABLISHED: &str = "01";

    /// The user of the connected socket in `table` at `local` connected to
    /// `remote`.
    pub(super) fn owner(table: &str, local: SocketAddr, remote: SocketAddr) -> Option<u32> {
        // The first line names the columns.
        table.lines().skip(1).find_map(|row| {
            let columns: Vec<&str> = row.split_whitespace().collect();
            let at = |column: usize| columns.get(column).copied().and_then(address);
            if columns.get(STATE) != Some(&ESTABLISHED)
                || at(LOCAL)? != local
                || at(REMOTE)? != remote
            {
                return None;
            }
            columns.get(USER)?.parse().ok()
        })
    }

    // A table's `ADDRESS:PORT`, both in hex, the address as the kernel's
    // 32-bit words in this machine's byte order. An IPv4 address an IPv6
    // socket holds reads as itself.
    fn address(text: &str) -> Option<SocketAddr> {
        let (ip, port) = text.split_once(':')?;
        let port = u16::from_str_radix(port, 16).ok()?;
        let mut octets = Vec::with_capacity(16);
        for at in (0..ip.len()).step_by(8) {
            let word = u32::from_str_radix(ip.get(at..at + 8)?, 16).ok()?;
            octets.extend_from_slice(&word.to_ne_bytes());
        }
        let ip = match octets.len() {
            4 => IpAddr::V4(Ipv4Addr::from(<[u8; 4]>::try_from(octets).ok()?)),
            16 => IpAddr::V6(Ipv6Addr::from(<[u8; 16]>::try_from(octets).ok()?)),
            _ => return None,
        };
        Some(SocketAddr::new(ip.to_canonical(), port))
    }

    #[cfg(test)]
    mod tests {
        use std::fmt::Write as _;

        use super::*;

        const HEAD: &str = "  sl  local_address rem_address   st tx_queue rx_queue tr \
                            tm->when retrnsmt   uid  timeout inode\n";

        // `ip:port` as the kernel's table writes it.
        fn hex(address: SocketAddr) -> String {
            let octets = match address.ip() {
                IpAddr::V4(ip) => ip.octets().to_vec(),
                IpAddr::V6(ip) => ip.octets().to_vec(),
            };
            let mut text = String::new();
            for word in octets.chunks(4) {
                let word = u32::from_ne_bytes(word.try_into().unwrap());
                write!(text, "{word:08X}").unwrap();
            }
            write!(text, ":{:04X}", address.port()).unwrap();
            text
        }

        fn row(local: SocketAddr, remote: SocketAddr, user: u32) -> String {
            format!(
                "   0: {} {} 01 00000000:00000000 00:00000000 00000000 {user:>5}        0 4242 1\n",
                hex(local),
                hex(remote)
            )
        }

        fn at(text: &str) -> SocketAddr {
            text.parse().unwrap()
        }

        #[test]
        fn the_client_end_of_a_connection_names_its_user() {
            let (client, server) = (at("127.0.0.1:51234"), at("127.0.0.1:8777"));
            let listening = row(server, at("0.0.0.0:0"), 1000);
            let table = format!(
                "{HEAD}{listening}{}{}{}",
                row(server, client, 1000),
                row(at("127.0.0.1:40000"), server, 1001),
                row(client, server, 1002)
            );
            assert_eq!(owner(&table, client, server), Some(1002));
            assert_eq!(owner(&table, server, client), Some(1000));
            assert_eq!(owner(&table, at("127.0.0.1:1"), server), None);
            assert_eq!(owner(HEAD, client, server), None);
        }

        #[test]
        fn an_ipv6_socket_holding_an_ipv4_address_reads_as_it() {
            let (client, server) = (at("[::ffff:127.0.0.1]:51234"), at("127.0.0.1:8777"));
            let table = format!("{HEAD}{}", row(client, at("[::ffff:127.0.0.1]:8777"), 1000));
            assert_eq!(owner(&table, at("127.0.0.1:51234"), server), Some(1000));
            let v6 = at("[::1]:51234");
            let table = format!("{HEAD}{}", row(v6, at("[::1]:8777"), 7));
            assert_eq!(owner(&table, v6, at("[::1]:8777")), Some(7));
        }

        // A socket closed after its request is in TIME_WAIT, whose row
        // names root whoever opened it.
        #[test]
        fn only_a_connected_socket_names_its_user() {
            let (client, server) = (at("127.0.0.1:51234"), at("127.0.0.1:8777"));
            let connected = row(client, server, 0);
            let closed = connected.replacen(" 01 ", " 06 ", 1);
            assert_eq!(owner(&format!("{HEAD}{closed}"), client, server), None);
            assert_eq!(
                owner(&format!("{HEAD}{connected}"), client, server),
                Some(0)
            );
        }

        // A row as a little-endian kernel writes it.
        #[cfg(target_endian = "little")]
        #[test]
        fn a_kernel_row_reads_as_written() {
            let table = format!(
                "{HEAD}   3: 0100007F:2221 0100007F:C350 01 00000000:00000000 00:00000000 \
                 00000000  1000        0 98765 1 0000000000000000 20 4 30 10 -1\n"
            );
            let (client, server) = (at("127.0.0.1:8737"), at("127.0.0.1:50000"));
            assert_eq!(owner(&table, client, server), Some(1000));
        }

        #[test]
        fn a_broken_row_names_no_one() {
            let (client, server) = (at("127.0.0.1:51234"), at("127.0.0.1:8777"));
            let good = row(client, server, 1000);
            for broken in [
                good.replace(" 1000 ", " nobody "),
                good.replacen(&hex(client), "0100007F", 1),
                good.replacen(&hex(client), "XYZ:0001", 1),
                format!("   0: {}\n", hex(client)),
            ] {
                assert_eq!(owner(&format!("{HEAD}{broken}"), client, server), None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_peer_is_only_the_user_it_is_known_to_be() {
        assert!(Peer::User(1000).is(1000));
        assert!(!Peer::User(1000).is(1001));
        assert!(!Peer::Unknown.is(1000));
    }
}
