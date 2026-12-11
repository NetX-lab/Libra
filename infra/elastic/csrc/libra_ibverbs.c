// Persistent in-memory bidirectional libibverbs RC QP transport for Libra.
//
// Replaces the legacy per-transfer temporary `.pt` file + `fork/exec` helper
// with persistent Reliable-Connected (RC) Queue Pairs and pre-registered
// host-pinned Memory Regions (`ibv_reg_mr`). Supports chunked bidirectional
// memory-to-memory `ibv_post_send` / `ibv_post_recv` for both:
//   1. Ring ReduceScatter / AllGather 16 MB chunk pipelining (Appendix C), and
//   2. Hybrid -> Core gradient payloads with Core -> Hybrid post-AllReduce
//      `GradientUpdate` return-path delivery (Appendix D).

#include <arpa/inet.h>
#include <errno.h>
#include <infiniband/verbs.h>
#include <netdb.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

struct libra_qp_wire {
    uint32_t lid;
    uint32_t qpn;
    uint32_t psn;
    uint8_t gid[16];
};

struct libra_ibv_session {
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_cq *send_cq;
    struct ibv_cq *recv_cq;
    struct ibv_qp *qp;
    struct ibv_mr *tx_mr;
    struct ibv_mr *rx_mr;
    uint8_t *tx_buf;
    uint8_t *rx_buf;
    size_t chunk_cap;
    int ctrl_fd;
};

static int send_all_fd(int fd, const void *buf, size_t len, int timeout_ms) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLOUT;
        int pr = poll(&pfd, 1, timeout_ms);
        if (pr <= 0) return -1;
        ssize_t n = send(fd, p + sent, len - sent, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        sent += (size_t)n;
    }
    return 0;
}

static int recv_all_fd(int fd, void *buf, size_t len, int timeout_ms) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < len) {
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLIN;
        int pr = poll(&pfd, 1, timeout_ms);
        if (pr <= 0) return -1;
        ssize_t n = recv(fd, p + got, len - got, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        got += (size_t)n;
    }
    return 0;
}

static uint64_t monotonic_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000ULL);
}

static int wait_cq_one(struct ibv_cq *cq, uint32_t *byte_len_out, int timeout_ms) {
    const uint64_t start = monotonic_ms();
    struct ibv_wc wc;
    while (1) {
        int n = ibv_poll_cq(cq, 1, &wc);
        if (n < 0) return -1;
        if (n > 0) {
            if (wc.status != IBV_WC_SUCCESS) return -2;
            if (byte_len_out) *byte_len_out = wc.byte_len;
            return 0;
        }
        if (timeout_ms > 0 && (int)(monotonic_ms() - start) > timeout_ms) {
            return -3;
        }
    }
}

void libra_ibv_session_close(struct libra_ibv_session *s) {
    if (!s) return;
    if (s->ctrl_fd >= 0) close(s->ctrl_fd);
    if (s->qp) ibv_destroy_qp(s->qp);
    if (s->tx_mr) ibv_dereg_mr(s->tx_mr);
    if (s->rx_mr) ibv_dereg_mr(s->rx_mr);
    if (s->send_cq) ibv_destroy_cq(s->send_cq);
    if (s->recv_cq) ibv_destroy_cq(s->recv_cq);
    if (s->pd) ibv_dealloc_pd(s->pd);
    if (s->ctx) ibv_close_device(s->ctx);
    free(s->tx_buf);
    free(s->rx_buf);
    free(s);
}

static int auto_select_roce_v2_gid(const char *actual_dev, int ib_port, int requested_gid) {
    const char *env_gid = getenv("NCCL_IB_GID_INDEX");
    if (requested_gid > 0) {
        return requested_gid;
    }
    if (env_gid && env_gid[0] != '\0') {
        int parsed = atoi(env_gid);
        if (parsed >= 0) return parsed;
    }
    // Scan sysfs for an IPv4-mapped RoCE v2 GID (`0000:...:ffff:...`), falling
    // back to any valid RoCE v2 GID.
    int fallback_v2 = -1;
    for (int idx = 0; idx < 16; ++idx) {
        char type_path[256], gid_path[256], type_buf[64], gid_buf[128];
        snprintf(type_path, sizeof(type_path), "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d", actual_dev, ib_port, idx);
        snprintf(gid_path, sizeof(gid_path), "/sys/class/infiniband/%s/ports/%d/gids/%d", actual_dev, ib_port, idx);
        FILE *tf = fopen(type_path, "r");
        FILE *gf = fopen(gid_path, "r");
        if (!tf || !gf) {
            if (tf) fclose(tf);
            if (gf) fclose(gf);
            continue;
        }
        int ok_t = fgets(type_buf, sizeof(type_buf), tf) != NULL;
        int ok_g = fgets(gid_buf, sizeof(gid_buf), gf) != NULL;
        fclose(tf);
        fclose(gf);
        if (!ok_t || !ok_g) continue;
        if (strstr(type_buf, "RoCE v2") != NULL) {
            if (strstr(gid_buf, "0000:0000:0000:0000:0000:ffff:") != NULL) {
                return idx;
            }
            if (fallback_v2 < 0 && strncmp(gid_buf, "0000:0000:0000:0000:0000:0000:0000:0000", 39) != 0) {
                fallback_v2 = idx;
            }
        }
    }
    return (fallback_v2 >= 0) ? fallback_v2 : (requested_gid >= 0 ? requested_gid : 0);
}

static struct libra_ibv_session *setup_qp_over_fd(
    int ctrl_fd,
    const char *dev_name,
    int ib_port,
    int gid_index,
    size_t chunk_cap,
    int timeout_ms
) {
    int num_devs = 0;
    struct ibv_device **dev_list = ibv_get_device_list(&num_devs);
    if (!dev_list || num_devs == 0) {
        if (dev_list) ibv_free_device_list(dev_list);
        return NULL;
    }

    const char *env_hca = getenv("NCCL_IB_HCA");
    char hca_prefix[64] = {0};
    if (env_hca && env_hca[0] != '\0') {
        const char * start = (env_hca[0] == '=' || env_hca[0] == '^') ? env_hca + 1 : env_hca;
        size_t plen = strcspn(start, ",:");
        if (plen >= sizeof(hca_prefix)) plen = sizeof(hca_prefix) - 1;
        memcpy(hca_prefix, start, plen);
    }

    struct ibv_device *chosen = NULL;
    // 1. Exact match on requested `dev_name` (if non-empty and not "auto").
    if (dev_name && dev_name[0] != '\0' && strcmp(dev_name, "auto") != 0) {
        for (int i = 0; i < num_devs; ++i) {
            if (strcmp(ibv_get_device_name(dev_list[i]), dev_name) == 0) {
                chosen = dev_list[i];
                break;
            }
        }
    }
    // 2. Prefix match against `NCCL_IB_HCA` (e.g. `mlx5_bond` -> `mlx5_bond_0`).
    if (!chosen && hca_prefix[0] != '\0') {
        for (int i = 0; i < num_devs; ++i) {
            if (strncmp(ibv_get_device_name(dev_list[i]), hca_prefix, strlen(hca_prefix)) == 0) {
                struct ibv_context *probe = ibv_open_device(dev_list[i]);
                if (probe) {
                    struct ibv_port_attr pa;
                    int active = (ibv_query_port(probe, (uint8_t)ib_port, &pa) == 0 && pa.state == IBV_PORT_ACTIVE);
                    ibv_close_device(probe);
                    if (active) {
                        chosen = dev_list[i];
                        break;
                    }
                }
            }
        }
    }
    // 3. Fallback to first active RDMA device on the host.
    if (!chosen) {
        for (int i = 0; i < num_devs; ++i) {
            struct ibv_context *probe = ibv_open_device(dev_list[i]);
            if (probe) {
                struct ibv_port_attr pa;
                int active = (ibv_query_port(probe, (uint8_t)ib_port, &pa) == 0 && pa.state == IBV_PORT_ACTIVE);
                ibv_close_device(probe);
                if (active) {
                    chosen = dev_list[i];
                    break;
                }
            }
        }
    }
    if (!chosen) {
        ibv_free_device_list(dev_list);
        return NULL;
    }
    char actual_dev_name[64];
    snprintf(actual_dev_name, sizeof(actual_dev_name), "%s", ibv_get_device_name(chosen));

    struct libra_ibv_session *s = (struct libra_ibv_session *)calloc(1, sizeof(*s));
    if (!s) {
        ibv_free_device_list(dev_list);
        return NULL;
    }
    s->ctrl_fd = ctrl_fd;
    s->chunk_cap = chunk_cap > 0 ? chunk_cap : (16 * 1024 * 1024);
    s->ctx = ibv_open_device(chosen);
    ibv_free_device_list(dev_list);
    if (!s->ctx) {
        libra_ibv_session_close(s);
        return NULL;
    }

    struct ibv_port_attr port_attr;
    if (ibv_query_port(s->ctx, (uint8_t)ib_port, &port_attr) != 0) {
        libra_ibv_session_close(s);
        return NULL;
    }

    s->pd = ibv_alloc_pd(s->ctx);
    s->send_cq = ibv_create_cq(s->ctx, 32, NULL, NULL, 0);
    s->recv_cq = ibv_create_cq(s->ctx, 32, NULL, NULL, 0);
    if (!s->pd || !s->send_cq || !s->recv_cq) {
        libra_ibv_session_close(s);
        return NULL;
    }

    if (posix_memalign((void **)&s->tx_buf, 4096, s->chunk_cap) != 0 ||
        posix_memalign((void **)&s->rx_buf, 4096, s->chunk_cap) != 0) {
        libra_ibv_session_close(s);
        return NULL;
    }
    memset(s->tx_buf, 0, s->chunk_cap);
    memset(s->rx_buf, 0, s->chunk_cap);

    int mr_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    s->tx_mr = ibv_reg_mr(s->pd, s->tx_buf, s->chunk_cap, mr_flags);
    s->rx_mr = ibv_reg_mr(s->pd, s->rx_buf, s->chunk_cap, mr_flags);
    if (!s->tx_mr || !s->rx_mr) {
        libra_ibv_session_close(s);
        return NULL;
    }

    struct ibv_qp_init_attr init_attr;
    memset(&init_attr, 0, sizeof(init_attr));
    init_attr.send_cq = s->send_cq;
    init_attr.recv_cq = s->recv_cq;
    init_attr.qp_type = IBV_QPT_RC;
    init_attr.cap.max_send_wr = 16;
    init_attr.cap.max_recv_wr = 16;
    init_attr.cap.max_send_sge = 1;
    init_attr.cap.max_recv_sge = 1;
    s->qp = ibv_create_qp(s->pd, &init_attr);
    if (!s->qp) {
        libra_ibv_session_close(s);
        return NULL;
    }

    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = (uint8_t)ib_port;
    attr.qp_access_flags = mr_flags;
    if (ibv_modify_qp(s->qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
        libra_ibv_session_close(s);
        return NULL;
    }

    int effective_gid_index = gid_index;
    if (port_attr.link_layer == IBV_LINK_LAYER_ETHERNET || port_attr.lid == 0) {
        effective_gid_index = auto_select_roce_v2_gid(actual_dev_name, ib_port, gid_index);
    }

    union ibv_gid local_gid;
    memset(&local_gid, 0, sizeof(local_gid));
    if (effective_gid_index >= 0) {
        ibv_query_gid(s->ctx, (uint8_t)ib_port, effective_gid_index, &local_gid);
    }

    uint32_t local_psn = (uint32_t)((monotonic_ms() ^ (uintptr_t)s) & 0xFFFFFFu);
    struct libra_qp_wire local_wire, remote_wire;
    local_wire.lid = htonl((uint32_t)port_attr.lid);
    local_wire.qpn = htonl(s->qp->qp_num);
    local_wire.psn = htonl(local_psn);
    memcpy(local_wire.gid, local_gid.raw, 16);

    if (send_all_fd(ctrl_fd, &local_wire, sizeof(local_wire), timeout_ms) != 0 ||
        recv_all_fd(ctrl_fd, &remote_wire, sizeof(remote_wire), timeout_ms) != 0) {
        libra_ibv_session_close(s);
        return NULL;
    }

    const char *env_sl = getenv("NCCL_IB_SL");
    const char *env_tc = getenv("NCCL_IB_TC");
    uint8_t sl_val = (env_sl && env_sl[0] != '\0') ? (uint8_t)atoi(env_sl) : 0;
    uint8_t tc_val = (env_tc && env_tc[0] != '\0') ? (uint8_t)atoi(env_tc) : 0;

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = port_attr.active_mtu ? port_attr.active_mtu : IBV_MTU_1024;
    attr.dest_qp_num = ntohl(remote_wire.qpn);
    attr.rq_psn = ntohl(remote_wire.psn);
    attr.max_dest_rd_atomic = 1;
    attr.min_rnr_timer = 12;
    attr.ah_attr.dlid = (uint16_t)ntohl(remote_wire.lid);
    attr.ah_attr.sl = sl_val;
    attr.ah_attr.src_path_bits = 0;
    attr.ah_attr.port_num = (uint8_t)ib_port;
    if (port_attr.link_layer == IBV_LINK_LAYER_ETHERNET || attr.ah_attr.dlid == 0) {
        attr.ah_attr.is_global = 1;
        memcpy(attr.ah_attr.grh.dgid.raw, remote_wire.gid, 16);
        attr.ah_attr.grh.sgid_index = (uint8_t)(effective_gid_index >= 0 ? effective_gid_index : 0);
        attr.ah_attr.grh.hop_limit = 64;
        attr.ah_attr.grh.traffic_class = tc_val;
    }

    if (ibv_modify_qp(
            s->qp,
            &attr,
            IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER
        ) != 0) {
        libra_ibv_session_close(s);
        return NULL;
    }

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.sq_psn = local_psn;
    attr.max_rd_atomic = 1;
    if (ibv_modify_qp(
            s->qp,
            &attr,
            IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC
        ) != 0) {
        libra_ibv_session_close(s);
        return NULL;
    }

    uint8_t ready = 1, peer_ready = 0;
    if (send_all_fd(ctrl_fd, &ready, 1, timeout_ms) != 0 ||
        recv_all_fd(ctrl_fd, &peer_ready, 1, timeout_ms) != 0 ||
        peer_ready != 1) {
        libra_ibv_session_close(s);
        return NULL;
    }
    return s;
}

struct libra_ibv_session *libra_ibv_session_from_fd(
    int dup_fd,
    const char *dev_name,
    int ib_port,
    int gid_index,
    size_t chunk_cap,
    int timeout_ms
) {
    int fd = dup(dup_fd);
    if (fd < 0) return NULL;
    return setup_qp_over_fd(fd, dev_name, ib_port, gid_index, chunk_cap, timeout_ms);
}

int libra_ibv_send_header_and_body(
    struct libra_ibv_session *s,
    const void *hdr,
    size_t hdr_len,
    const void *body,
    size_t body_len,
    int timeout_ms
) {
    if (!s || (!hdr && hdr_len > 0) || (!body && body_len > 0)) return -1;
    size_t total_len = hdr_len + body_len;
    uint64_t net_len = total_len;
    if (send_all_fd(s->ctrl_fd, &net_len, sizeof(net_len), timeout_ms) != 0) {
        return -2;
    }
    size_t off = 0;
    while (off < total_len) {
        uint8_t peer_posted = 0;
        if (recv_all_fd(s->ctrl_fd, &peer_posted, 1, timeout_ms) != 0 || peer_posted != 0xA5) {
            return -3;
        }
        size_t chunk = total_len - off;
        if (chunk > s->chunk_cap) chunk = s->chunk_cap;

        size_t copied = 0;
        if (off < hdr_len) {
            size_t h_copy = hdr_len - off;
            if (h_copy > chunk) h_copy = chunk;
            memcpy(s->tx_buf, (const uint8_t *)hdr + off, h_copy);
            copied += h_copy;
        }
        if (copied < chunk) {
            size_t b_off = (off > hdr_len) ? (off - hdr_len) : 0;
            memcpy(s->tx_buf + copied, (const uint8_t *)body + b_off, chunk - copied);
        }

        struct ibv_sge sge;
        memset(&sge, 0, sizeof(sge));
        sge.addr = (uintptr_t)s->tx_buf;
        sge.length = (uint32_t)chunk;
        sge.lkey = s->tx_mr->lkey;

        struct ibv_send_wr wr, *bad = NULL;
        memset(&wr, 0, sizeof(wr));
        wr.wr_id = 1;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_SEND;
        wr.send_flags = IBV_SEND_SIGNALED;
        if (ibv_post_send(s->qp, &wr, &bad) != 0) return -4;
        if (wait_cq_one(s->send_cq, NULL, timeout_ms) != 0) return -5;
        off += chunk;
    }
    return 0;
}

int libra_ibv_send_bytes(
    struct libra_ibv_session *s,
    const void *data,
    size_t total_len,
    int timeout_ms
) {
    if (!s || (!data && total_len > 0)) return -1;
    uint64_t net_len = total_len;
    if (send_all_fd(s->ctrl_fd, &net_len, sizeof(net_len), timeout_ms) != 0) {
        return -2;
    }
    const uint8_t *p = (const uint8_t *)data;
    size_t off = 0;
    while (off < total_len) {
        uint8_t peer_posted = 0;
        if (recv_all_fd(s->ctrl_fd, &peer_posted, 1, timeout_ms) != 0 || peer_posted != 0xA5) {
            return -3;
        }
        size_t chunk = total_len - off;
        if (chunk > s->chunk_cap) chunk = s->chunk_cap;
        memcpy(s->tx_buf, p + off, chunk);

        struct ibv_sge sge;
        memset(&sge, 0, sizeof(sge));
        sge.addr = (uintptr_t)s->tx_buf;
        sge.length = (uint32_t)chunk;
        sge.lkey = s->tx_mr->lkey;

        struct ibv_send_wr wr, *bad = NULL;
        memset(&wr, 0, sizeof(wr));
        wr.wr_id = 1;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_SEND;
        wr.send_flags = IBV_SEND_SIGNALED;
        if (ibv_post_send(s->qp, &wr, &bad) != 0) return -4;
        if (wait_cq_one(s->send_cq, NULL, timeout_ms) != 0) return -5;
        off += chunk;
    }
    return 0;
}

int libra_ibv_peek_next_len(
    struct libra_ibv_session *s,
    uint64_t *len_out,
    int timeout_ms
) {
    if (!s || !len_out) return -1;
    return recv_all_fd(s->ctrl_fd, len_out, sizeof(*len_out), timeout_ms);
}

int libra_ibv_recv_body(
    struct libra_ibv_session *s,
    void *out_buf,
    size_t expected_len,
    int timeout_ms
) {
    if (!s || (!out_buf && expected_len > 0)) return -1;
    uint8_t *p = (uint8_t *)out_buf;
    size_t off = 0;
    while (off < expected_len) {
        size_t chunk = expected_len - off;
        if (chunk > s->chunk_cap) chunk = s->chunk_cap;

        struct ibv_sge sge;
        memset(&sge, 0, sizeof(sge));
        sge.addr = (uintptr_t)s->rx_buf;
        sge.length = (uint32_t)chunk;
        sge.lkey = s->rx_mr->lkey;

        struct ibv_recv_wr wr, *bad = NULL;
        memset(&wr, 0, sizeof(wr));
        wr.wr_id = 2;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        if (ibv_post_recv(s->qp, &wr, &bad) != 0) return -2;

        uint8_t posted = 0xA5;
        if (send_all_fd(s->ctrl_fd, &posted, 1, timeout_ms) != 0) return -3;

        uint32_t got = 0;
        if (wait_cq_one(s->recv_cq, &got, timeout_ms) != 0 || got != chunk) {
            return -4;
        }
        memcpy(p + off, s->rx_buf, chunk);
        off += chunk;
    }
    return 0;
}
