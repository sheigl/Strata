// F7 supplemental: aggregate 4 KiB O_DIRECT random-read throughput on the PLE file.
// Python threads understate queue depth; one fd per thread, pthreads, no GIL.
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

static const char *path;
static uint64_t filesz;
static int reads_per_thread;
static double secs(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

struct worker { unsigned seed; long ok; long bad; double wall; };

static void *run(void *arg) {
    struct worker *w = arg;
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open"); w->bad = reads_per_thread; return NULL; }
    void *buf;
    if (posix_memalign(&buf, 4096, 4096)) { w->bad = reads_per_thread; close(fd); return NULL; }
    uint64_t x = 0x9E3779B97F4A7C15ull ^ w->seed;
    double t0 = secs();
    for (int i = 0; i < reads_per_thread; ++i) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        off_t off = (off_t)((x % ((filesz - 4096) / 4096)) * 4096);
        ssize_t n = pread(fd, buf, 4096, off);
        if (n == 4096) ++w->ok; else ++w->bad;
    }
    w->wall = secs() - t0;
    free(buf);
    close(fd);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s FILE READS_PER_THREAD THREADS\n", argv[0]); return 2; }
    path = argv[1];
    reads_per_thread = atoi(argv[2]);
    int threads = atoi(argv[3]);
    int fd = open(path, O_RDONLY);
    filesz = lseek(fd, 0, SEEK_END);
    close(fd);
    pthread_t *th = calloc(threads, sizeof(*th));
    struct worker *w = calloc(threads, sizeof(*w));
    double t0 = secs();
    for (int i = 0; i < threads; ++i) { w[i].seed = 1234 + i; pthread_create(&th[i], NULL, run, &w[i]); }
    long ok = 0, bad = 0;
    for (int i = 0; i < threads; ++i) { pthread_join(th[i], NULL); ok += w[i].ok; bad += w[i].bad; }
    double wall = secs() - t0;
    printf("4KiB O_DIRECT random: threads=%d reads/thread=%d total=%ld wall=%.3fs IOPS=%.0f MB/s=%.1f bad=%ld\n",
           threads, reads_per_thread, ok + bad, wall, (ok + bad) / wall, (ok + bad) * 4096.0 / wall / 1e6, bad);
    return 0;
}
