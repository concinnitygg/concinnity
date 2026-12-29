//! The only file that handles IP addresses. What it hands out cannot be
//! printed or saved.
#![allow(
    clippy::disallowed_types,
    clippy::disallowed_methods,
    reason = "the rest of the crate gets addresses only through this file"
)]

use std::fmt;
use std::hash::{BuildHasher, RandomState};
use std::io;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, UdpSocket};
use std::time::Duration;

use socket2::{Domain, Protocol, Socket, Type};

use super::LocalError;
use crate::host::MachineId;

// Where searches for worlds arrive. No service is registered for it.
const FINDING_PORT: u16 = 29_470;

// The first router a packet meets takes one off this, and drops it at zero.
const ROUTERS_ALLOWED: u32 = 1;

// The pause after a packet that could not be received, in case the next one
// cannot be either.
const RECEIVE_PAUSE: Duration = Duration::from_millis(5);

/// Where a computer on the local network can be reached.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Address(SocketAddrV4);

impl fmt::Debug for Address {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("address hidden")
    }
}

impl Address {
    fn new(address: SocketAddr) -> Option<Self> {
        match address {
            SocketAddr::V4(address) => Some(Self(address)),
            SocketAddr::V6(_) => None,
        }
    }

    /// Another port on the same computer.
    pub(super) fn with_port(self, port: u16) -> Self {
        Self(SocketAddrV4::new(*self.0.ip(), port))
    }
}

/// Gives each computer a number that says nothing about its address.
#[derive(Default)]
pub(super) struct MachineNumbers(RandomState);

impl MachineNumbers {
    pub(super) fn number(&self, address: Address) -> MachineId {
        MachineId(self.0.hash_one(address.0.ip()))
    }
}

/// The local networks this computer is on.
#[derive(Default)]
pub(super) struct Networks(Vec<Network>);

struct Network {
    address: u32,
    mask: u32,
}

impl Network {
    // `None` for one with no room for another computer, such as a VPN link.
    fn new(address: Ipv4Addr, mask: Ipv4Addr) -> Option<Self> {
        let (address, mask) = (address.to_bits(), mask.to_bits());
        let prefix = mask.leading_ones();
        let is_whole = prefix == mask.count_ones();
        (is_whole && (1..=30).contains(&prefix)).then_some(Self { address, mask })
    }

    fn broadcast(&self) -> u32 {
        self.address | !self.mask
    }

    fn contains(&self, address: u32) -> bool {
        let start = self.address & self.mask;
        address & self.mask == start && address != start && address != self.broadcast()
    }
}

impl Networks {
    /// The networks this computer is on now, without links that lead to one
    /// other computer.
    pub(super) fn read() -> io::Result<Self> {
        let networks = if_addrs::get_if_addrs()?.into_iter().filter_map(|found| {
            let is_down = found.oper_status == if_addrs::IfOperStatus::Down;
            if is_down || found.is_p2p() || found.is_loopback() {
                return None;
            }
            match found.addr {
                if_addrs::IfAddr::V4(v4) => Network::new(v4.ip, v4.netmask),
                if_addrs::IfAddr::V6(_) => None,
            }
        });
        Ok(Self(networks.collect()))
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn contains(&self, address: Address) -> bool {
        let address = address.0.ip().to_bits();
        self.0.iter().any(|network| network.contains(address))
    }

    // Where to ask every computer on each network for its worlds.
    fn everyone(&self) -> impl Iterator<Item = SocketAddrV4> {
        let everyone = |network: &Network| Ipv4Addr::from_bits(network.broadcast());
        let everyone = self.0.iter().map(everyone);
        everyone.map(|address| SocketAddrV4::new(address, FINDING_PORT))
    }
}

/// Opens a socket for connections, on any free port.
pub(super) fn open_connection_socket() -> io::Result<UdpSocket> {
    bind(new_socket()?, 0)
}

pub(super) fn port(socket: &UdpSocket) -> io::Result<u16> {
    socket.local_addr().map(|address| address.port())
}

// Everything here is sent on a socket from this function.
fn new_socket() -> io::Result<Socket> {
    let socket = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))?;
    socket.set_ttl_v4(ROUTERS_ALLOWED)?;
    socket.set_nonblocking(true)?;
    Ok(socket)
}

fn bind(socket: Socket, port: u16) -> io::Result<UdpSocket> {
    socket.bind(&SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, port).into())?;
    Ok(socket.into())
}

/// Who is calling. `None` for an address no local network uses.
pub(super) fn caller(incoming: &quinn::Incoming) -> Option<Address> {
    Address::new(incoming.remote_address())
}

/// Starts connecting. `None` when the address cannot be connected to.
pub(super) fn dial(
    endpoint: &quinn::Endpoint,
    config: quinn::ClientConfig,
    address: Address,
) -> Option<quinn::Connecting> {
    // Never sent, but quinn wants a name.
    let name = "host";
    let address = SocketAddr::V4(address.0);
    // The error can hold the address.
    endpoint.connect_with(config, address, name).ok()
}

/// A socket for asking which worlds there are, or for answering.
pub(super) struct FindingSocket(tokio::net::UdpSocket);

impl FindingSocket {
    /// Opens the socket that searches arrive on. Several programs on one
    /// computer can have it open.
    pub(super) fn answering() -> Result<UdpSocket, LocalError> {
        let socket = new_socket()?;
        #[cfg(target_vendor = "apple")]
        socket.set_reuse_port(true)?;
        #[cfg(not(target_vendor = "apple"))]
        socket.set_reuse_address(true)?;
        bind(socket, FINDING_PORT).map_err(|error| match error.kind() {
            io::ErrorKind::AddrInUse => LocalError::PortTaken,
            kind => LocalError::System(kind),
        })
    }

    /// Opens a socket to ask from.
    pub(super) fn asking() -> io::Result<UdpSocket> {
        let socket = new_socket()?;
        socket.set_broadcast(true)?;
        bind(socket, 0)
    }

    /// Takes the socket over. Call it on the thread that will use it.
    pub(super) fn new(socket: UdpSocket) -> io::Result<Self> {
        tokio::net::UdpSocket::from_std(socket).map(Self)
    }

    pub(super) async fn ask_everyone(&self, networks: &Networks, question: &[u8]) {
        for address in networks.everyone() {
            // One that is lost is asked again.
            let _sent = self.0.send_to(question, address).await;
        }
    }

    pub(super) async fn answer(&self, answer: &[u8], to: Address) {
        let _sent = self.0.send_to(answer, to.0).await;
    }

    /// The length of the next packet, and who sent it. `None` when it could
    /// not be received whole.
    pub(super) async fn receive(&self, buffer: &mut [u8]) -> Option<(usize, Address)> {
        if let Ok((len, from)) = self.0.recv_from(buffer).await {
            return Some((len, Address::new(from)?));
        }
        tokio::time::sleep(RECEIVE_PAUSE).await;
        None
    }
}

#[cfg(test)]
pub(super) fn test_address(host: u8) -> Address {
    Address(SocketAddrV4::new([192, 168, 1, host].into(), 5000))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn address(ip: [u8; 4]) -> Address {
        Address(SocketAddrV4::new(ip.into(), 5000))
    }

    #[test]
    fn an_address_cannot_be_printed() {
        assert_eq!(
            format!("{:?}", address([192, 168, 1, 20])),
            "address hidden"
        );
    }

    #[test]
    fn a_network_holds_only_its_own_computers() {
        let home = Network::new([192, 168, 1, 7].into(), [255, 255, 255, 0].into());
        let networks = Networks(vec![home.unwrap()]);
        assert!(networks.contains(address([192, 168, 1, 20])));
        assert!(networks.contains(address([192, 168, 1, 7])), "this one");
        assert!(!networks.contains(address([192, 168, 2, 20])));
        assert!(!networks.contains(address([8, 8, 8, 8])));
        assert!(!networks.contains(address([127, 0, 0, 1])));
        // An answer to either of these would go to everyone.
        assert!(!networks.contains(address([192, 168, 1, 0])));
        assert!(!networks.contains(address([192, 168, 1, 255])));
        let everyone: Vec<_> = networks.everyone().map(|to| to.ip().octets()).collect();
        assert_eq!(everyone, [[192, 168, 1, 255]]);
    }

    #[test]
    fn a_network_without_neighbors_or_without_an_edge_is_left_out() {
        let is_network = |mask: [u8; 4]| Network::new([10, 0, 0, 1].into(), mask.into()).is_some();
        assert!(is_network([255, 0, 0, 0]));
        assert!(is_network([255, 255, 255, 252]));
        assert!(!is_network([255, 255, 255, 254]));
        assert!(!is_network([255, 255, 255, 255]));
        assert!(!is_network([0, 0, 0, 0]));
        assert!(!is_network([255, 0, 255, 0]));
    }

    #[test]
    fn a_machine_keeps_its_number_whatever_the_port() {
        let numbers = MachineNumbers::default();
        let first = address([192, 168, 1, 20]);
        assert_eq!(numbers.number(first), numbers.number(first.with_port(9)));
        let other = numbers.number(address([192, 168, 1, 21]));
        assert_ne!(numbers.number(first), other);
        // Another session gives it another number.
        assert_ne!(
            numbers.number(first),
            MachineNumbers::default().number(first)
        );
    }
}
