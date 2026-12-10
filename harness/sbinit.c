/* sbinit: last trusted step before a candidate runs (harness v3).
 *
 * Called as root inside fresh net/pid/mount/ipc/uts namespaces, after the
 * launcher (sandbox.py) has built a new root file system under NEWROOT:
 *   sbinit NEWROOT UID ROLE
 * It then
 *   1. pivot_roots into NEWROOT and detaches the old root, so no host path
 *      (project tree, /run, /var, /home, ...) exists any more;
 *   2. sets rlimits (no core dumps, file size, open files, processes);
 *   3. drops all supplementary groups and switches to UID/GID (no caps left);
 *   4. sets no_new_privs and installs a seccomp filter that refuses
 *      (EPERM) system calls useful only for escaping, introspecting other
 *      processes or building covert channels (page-cache probing, ptrace,
 *      namespaces, mounts, io_uring, perf, bpf, keyrings, sockets);
 *   5. execs the sandbox interpreter on the runner.
 * x86_64 only: any other syscall ABI is killed by the filter.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <grp.h>
#include <sched.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

static void die(const char *what) { perror(what); _exit(111); }

#define NS_FLAGS (CLONE_NEWUSER | CLONE_NEWNS | CLONE_NEWPID | CLONE_NEWNET | CLONE_NEWIPC | \
                  CLONE_NEWUTS | CLONE_NEWCGROUP | 0x00000080 /* CLONE_NEWTIME */)

static const int DENY[] = {
    SYS_ptrace, SYS_process_vm_readv, SYS_process_vm_writev, SYS_perf_event_open,
    SYS_bpf, SYS_userfaultfd, SYS_io_uring_setup, SYS_io_uring_enter, SYS_io_uring_register,
    SYS_fanotify_init, SYS_mount, SYS_umount2, SYS_pivot_root, SYS_chroot, SYS_unshare,
    SYS_setns, SYS_keyctl, SYS_add_key, SYS_request_key, SYS_fadvise64, SYS_mincore,
    451 /* cachestat */, SYS_readahead, SYS_preadv2, SYS_pwritev2, SYS_kexec_load,
    SYS_kexec_file_load, SYS_init_module, SYS_finit_module, SYS_delete_module,
    SYS_personality, SYS_socket, SYS_socketpair, SYS_process_madvise, SYS_swapon,
    SYS_swapoff, SYS_syslog, SYS_acct, SYS_quotactl, SYS_open_by_handle_at,
    SYS_name_to_handle_at, SYS_move_pages, SYS_migrate_pages, SYS_ioperm, SYS_iopl,
    SYS_lookup_dcookie, SYS_vmsplice, SYS_memfd_secret, SYS_mknod, SYS_mknodat,
    SYS_setuid, SYS_setgid, SYS_setreuid, SYS_setregid, SYS_setresuid, SYS_setresgid,
    SYS_setgroups, SYS_settimeofday, SYS_clock_settime, SYS_adjtimex, SYS_clock_adjtime,
    SYS_reboot, SYS_sethostname, SYS_setdomainname, SYS_fsopen, SYS_fsmount,
    SYS_fsconfig, SYS_fspick, SYS_move_mount, SYS_open_tree, SYS_mount_setattr,
    SYS_pidfd_getfd, SYS_kcmp,
    SYS_fallocate,              /* round 3 (A-L1): reserving host disk past RLIMIT_FSIZE */
};

static void install_seccomp(void) {
    size_t n = sizeof(DENY) / sizeof(DENY[0]);
    struct sock_filter *f = calloc(2 * n + 16, sizeof(*f));  /* 2 per denied call + 14 */
    size_t i = 0;
    f[i++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, arch));
    f[i++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AUDIT_ARCH_X86_64, 1, 0);
    f[i++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS);
    f[i++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr));
    /* x32 ABI: syscall numbers with bit 30 set are killed */
    f[i++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JGE | BPF_K, 0x40000000u, 0, 1);
    f[i++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS);
    /* round 3 (A-M2): no new namespaces. clone3 passes its flags in memory
       seccomp cannot read: ENOSYS makes libc fall back to clone, whose flags
       (register arg0) are checked here */
    f[i++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_clone3, 0, 1);
    f[i++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | ENOSYS);
    f[i++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_clone, 0, 4);
    f[i++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, args[0]));
    f[i++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K, NS_FLAGS, 0, 1);
    f[i++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM);
    f[i++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW);
    for (size_t k = 0; k < n; k++) {
        f[i++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, (unsigned)DENY[k], 0, 1);
        f[i++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM);
    }
    f[i++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW);
    struct sock_fprog prog = {.len = (unsigned short)i, .filter = f};
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)) die("no_new_privs");
    if (syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_TSYNC, &prog)) die("seccomp");
}

static void lim(int res, rlim_t v) {
    struct rlimit r = {v, v};
    if (setrlimit(res, &r)) die("setrlimit");
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: sbinit NEWROOT UID ROLE\n"); return 2; }
    const char *root = argv[1];
    char *end;
    long uid = strtol(argv[2], &end, 10);
    if (*end || uid < 100000 || uid > 999999) { fprintf(stderr, "bad uid\n"); return 2; }
    const char *role = argv[3];

    if (chdir(root)) die("chdir newroot");
    if (mkdir(".oldroot", 0700) && errno != EEXIST) die("mkdir oldroot");
    if (syscall(SYS_pivot_root, ".", ".oldroot")) die("pivot_root");
    if (chdir("/")) die("chdir /");
    if (umount2("/.oldroot", MNT_DETACH)) die("umount oldroot");
    if (rmdir("/.oldroot")) die("rmdir oldroot");
    /* the new root itself becomes read-only (scratch tmpfs mounts stay rw) */
    if (mount(NULL, "/", NULL, MS_REMOUNT | MS_BIND | MS_RDONLY | MS_NOSUID | MS_NODEV, NULL))
        die("remount / ro");

    lim(RLIMIT_CORE, 0);
    lim(RLIMIT_FSIZE, 64ul << 20);
    lim(RLIMIT_NOFILE, 256);
    lim(RLIMIT_NPROC, 256);

    if (setgroups(0, NULL)) die("setgroups");
    if (setresgid(uid, uid, uid)) die("setresgid");
    if (setresuid(uid, uid, uid)) die("setresuid");
    if (prctl(PR_SET_DUMPABLE, 0, 0, 0, 0)) die("dumpable");
    install_seccomp();

    /* round 3 (A-L4): no -I, so that PYTHONHASHSEED=0 applies (equal string
       hashing in every sandbox); -I's other effects are kept by -P -s and by
       this fully explicit environment */
    char *const env[] = {"PATH=/rt/py/bin", "HOME=/tmp", "TMPDIR=/tmp", "LC_ALL=C.UTF-8",
                         "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1", "OMP_WAIT_POLICY=PASSIVE", "PYTHONDONTWRITEBYTECODE=1",
                         "PYTHONHASHSEED=0", "TORCH_FORCE_WEIGHTS_ONLY_LOAD=1", NULL};
    char *const args[] = {"/rt/py/bin/python3.12", "-P", "-s", "-S", "-B", "/rt/harness/sbstart.py",
                          "/work/candidate.py", (char *)role, NULL};
    execve(args[0], args, env);
    die("execve");
    return 111;
}
