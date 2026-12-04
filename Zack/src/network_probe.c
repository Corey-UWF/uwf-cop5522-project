/*
 * network_probe.c - measures MPI bandwidth between nodes.
 *
 * The node-shared programs spend 8-14 ms moving a 10 MB matrix between nodes,
 * about 1 GB/s. This probe shows whether that is the network or the MPI
 * library: it times broadcast, allgather and point-to-point transfers between
 * one rank per node, and prints which MPI library is in use.
 *
 * Usage (inside an allocation, one rank per node):
 *   mpirun --map-by ppr:1:node -np <nodes> ./network-probe
 * With one rank per node, MPI_Comm_split_type is not needed: every rank is a leader.
 */
#include <mpi.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { WARMUP = 3, REPEAT = 20 };

static double time_it(void (*fn)(void *, size_t, int), void *buffer, size_t bytes, int ranks)
{
    double best = 1e30;
    for (int i = 0; i < WARMUP + REPEAT; i++) {
        MPI_Barrier(MPI_COMM_WORLD);
        const double start = MPI_Wtime();
        fn(buffer, bytes, ranks);
        MPI_Barrier(MPI_COMM_WORLD);
        const double t = MPI_Wtime() - start;
        if (i >= WARMUP && t < best) {
            best = t;
        }
    }
    return best;
}

static void do_bcast(void *buffer, size_t bytes, int ranks)
{
    (void)ranks;
    MPI_Bcast(buffer, (int)bytes, MPI_BYTE, 0, MPI_COMM_WORLD);
}

static void do_allgather(void *buffer, size_t bytes, int ranks)
{
    /* each rank owns bytes/ranks of the buffer; afterwards everyone has all of it */
    const int piece = (int)(bytes / (size_t)ranks);
    MPI_Allgather(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, buffer, piece, MPI_BYTE, MPI_COMM_WORLD);
}

static void do_pingpong(void *buffer, size_t bytes, int ranks)
{
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (ranks < 2) {
        return;
    }
    if (rank == 0) {
        MPI_Send(buffer, (int)bytes, MPI_BYTE, 1, 0, MPI_COMM_WORLD);
        MPI_Recv(buffer, (int)bytes, MPI_BYTE, 1, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    } else if (rank == 1) {
        MPI_Recv(buffer, (int)bytes, MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Send(buffer, (int)bytes, MPI_BYTE, 0, 1, MPI_COMM_WORLD);
    }
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    char name[MPI_MAX_PROCESSOR_NAME];
    int length;
    MPI_Get_processor_name(name, &length);
    if (rank == 0) {
        char version[MPI_MAX_LIBRARY_VERSION_STRING];
        int version_length;
        MPI_Get_library_version(version, &version_length);
        version[strcspn(version, "\n")] = '\0';
        printf("MPI library: %s\nRanks: %d (run with one rank per node)\n", version, ranks);
    }
    /* Which hosts are these? Print rank 0 and 1 so the log shows they differ. */
    if (rank < 2) {
        printf("rank %d runs on %s\n", rank, name);
    }
    if (rank == 0) {
        printf("%10s %12s %12s %12s   (best of %d, GB/s = bytes / time)\n", "bytes", "bcast GB/s",
               "allgather", "pingpong", REPEAT);
    }
    const size_t sizes[] = {1u << 16, 1u << 20, 10u << 20, 40u << 20};
    for (size_t k = 0; k < sizeof sizes / sizeof sizes[0]; k++) {
        const size_t bytes = sizes[k] - sizes[k] % (size_t)(ranks > 0 ? ranks : 1);
        char *buffer = malloc(bytes);
        if (buffer == NULL) {
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
        memset(buffer, 1, bytes);
        const double bcast = time_it(do_bcast, buffer, bytes, ranks);
        const double allgather = time_it(do_allgather, buffer, bytes, ranks);
        const double pingpong = ranks > 1 ? time_it(do_pingpong, buffer, bytes, ranks) / 2.0 : 0.0;
        if (rank == 0) {
            printf("%10zu %12.3f %12.3f %12.3f\n", bytes, bytes / bcast / 1e9,
                   bytes / allgather / 1e9, pingpong > 0 ? bytes / pingpong / 1e9 : 0.0);
        }
        free(buffer);
    }
    MPI_Finalize();
    return EXIT_SUCCESS;
}
