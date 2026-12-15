# The ConnectX-7 link

One QSFP cable between the same port on both Sparks. Each Spark reaches that port
over two PCIe links, so it shows up as two network interfaces and two RDMA
devices, each with half the bandwidth. Both get an address, in separate subnets,
and NCCL uses both.

| Cabled port | Interfaces | RDMA devices |
|---|---|---|
| first | `enp1s0f0np0`, `enP2p1s0f0np0` | `rocep1s0f0`, `roceP2p1s0f0` |
| second | `enp1s0f1np1`, `enP2p1s0f1np1` | `rocep1s0f1`, `roceP2p1s0f1` |

`ip -br link` shows which interfaces are up.

## Addresses and MTU

Pick two private subnets that nothing else on your network uses. The addresses
below are documentation examples: replace them. On the head, as
`/etc/netplan/60-spark-link.yaml`, mode 0600:

```yaml
network:
    version: 2
    ethernets:
        enp1s0f1np1:
            dhcp4: false
            dhcp6: false
            mtu: 9000
            addresses:
                - 192.0.2.1/24
        enP2p1s0f1np1:
            dhcp4: false
            dhcp6: false
            mtu: 9000
            addresses:
                - 198.51.100.1/24
```

On the worker, the same with `.2` in both subnets. Then, on both:

```bash
sudo netplan apply
```

Check from the head that jumbo frames pass on both halves:

```bash
ping -c 3 -M do -s 8972 192.0.2.2
ping -c 3 -M do -s 8972 198.51.100.2
```

In `.env`, `HEAD_LINK_IP` and `WORKER_LINK_IP` are the first subnet's addresses
and `LINK_IFACE` is the interface that carries them. If a firewall runs on the
Sparks, allow all traffic between them on both interfaces.

## The RoCE GID

RDMA addresses a port by an index into its GID table, and both NCCL and the
one-shot all-reduce need the RoCE v2 entry for the IPv4 address. That entry moves,
from 3 to 4 for instance, when the link goes down and up, as it does when the
other Spark restarts. A stale index names an empty slot, and the one-shot
all-reduce then stays off. So nothing here pins it: NCCL finds it by itself, and
`roce/roce-gid-index.sh` looks it up for the all-reduce at each container start.

To see what it finds:

```bash
./roce/roce-gid-index.sh rocep1s0f1 roceP2p1s0f1
```

It prints one index. An error means the two devices have no such entry in common:
check that both interfaces have their address.
