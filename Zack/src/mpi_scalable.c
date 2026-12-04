/*
 * mpi_scalable.c - Y = A X W with parallel input and output.
 *
 * Why this exists: on Expanse the earlier MPI programs spent 8-30 ms in MPI but
 * 2.6-4.5 s in the whole run. Almost all of that is rank 0 reading and parsing
 * the text files alone and then printing Y alone. What this program changes:
 *
 *   1. Parallel input. The ranks of each node split every input file by byte
 *      range, parse their share and store it in one shared-memory window per
 *      node. Each node reads the files itself, so no CSR or X data is sent
 *      over the network.
 *   2. Parallel output. Every rank formats its own rows of Y and writes them
 *      with MPI-IO at the right offset. There is no gather.
 *   3. XW is computed on every node (SCALE_XW=replicate, no communication), or
 *      split between the nodes and exchanged (SCALE_XW=distribute).
 *   4. Rows of A are split among all ranks by SCALE_PARTITION=equal|nnz|cost|io
 *      (default io).
 *
 * Usage:  mpirun -np P ./mpi-scalable A.csr X.dense W.dense [Y.dense]
 * The input files must be readable from every node (a shared file system).
 * With three arguments the output goes to $SCALE_OUTPUT, or Y.dense if that is
 * unset; "-" means standard output (then the report goes to standard error).
 * Order: A(XW) if H <= F, otherwise (AX)W, as in Rolando's sequential v21.
 */
#define _POSIX_C_SOURCE 200809L
#include <mpi.h>

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

/* OpenBLAS declarations, because some systems have no cblas.h. */
enum { CblasRowMajor = 101, CblasNoTrans = 111 };
extern void cblas_sgemm(const int order, const int trans_a, const int trans_b,
                        const int m, const int n, const int k, const float alpha,
                        const float *a, const int lda, const float *b,
                        const int ldb, const float beta, float *c, const int ldc);
extern void openblas_set_num_threads(int threads);
extern int openblas_get_num_threads(void);

enum { OVERLAP_BYTES = 1024 };       /* extra bytes read so a token at a chunk end is complete */
enum { WRITE_PIECE = 1 << 30 };      /* largest single MPI-IO write or message, in bytes */

typedef struct {
    int n;        /* A is n x n */
    int nnz;      /* nonzeros in A */
    int features; /* X is n x features */
    int hidden;   /* W is features x hidden, Y is n x hidden */
} Dims;

/* Pointers into the node's shared window. */
typedef struct {
    int *row_ptr;
    int *col_idx;
    float *values;
    float *x;
    float *w;
    float *z; /* XW, n x hidden; only used for A(XW) */
} Data;

typedef struct {
    int world_rank, world_size;
    MPI_Comm node;      /* the ranks on this node */
    int node_rank, node_size;
    MPI_Comm leaders;   /* one rank per node; MPI_COMM_NULL on the others */
    int node_id, nodes; /* number of this node, and how many nodes there are */
    MPI_Win win;
} Node;

typedef enum { PARTITION_EQUAL, PARTITION_NNZ, PARTITION_COST, PARTITION_IO } Partition;
typedef enum { XW_REPLICATE, XW_DISTRIBUTE } XwMode;
typedef struct {
    Partition partition;
    XwMode xw;
} Options;

static void fail(const char *message)
{
    fprintf(stderr, "Error: %s\n", message);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    exit(EXIT_FAILURE);
}

static void *allocate(size_t count, size_t size)
{
    void *memory = calloc(count == 0 ? 1 : count, size);
    if (memory == NULL) {
        fail("Out of memory");
    }
    return memory;
}

/* ---------- Options ---------- */

static Options read_options(void)
{
    Options o = {PARTITION_IO, XW_REPLICATE};
    const char *p = getenv("SCALE_PARTITION");
    if (p != NULL && *p != '\0') {
        if (strcmp(p, "equal") == 0) o.partition = PARTITION_EQUAL;
        else if (strcmp(p, "nnz") == 0) o.partition = PARTITION_NNZ;
        else if (strcmp(p, "cost") == 0) o.partition = PARTITION_COST;
        else if (strcmp(p, "io") == 0) o.partition = PARTITION_IO;
        else fail("SCALE_PARTITION must be equal, nnz, cost or io");
    }
    const char *x = getenv("SCALE_XW");
    if (x != NULL && *x != '\0') {
        if (strcmp(x, "replicate") == 0) o.xw = XW_REPLICATE;
        else if (strcmp(x, "distribute") == 0) o.xw = XW_DISTRIBUTE;
        else fail("SCALE_XW must be replicate or distribute");
    }
    return o;
}

static const char *partition_name(Partition p)
{
    return p == PARTITION_EQUAL ? "equal" : p == PARTITION_NNZ ? "nnz" :
           p == PARTITION_COST ? "cost" : "io";
}

/* ---------- Reading: every rank of a node parses its own byte range ---------- */

static int is_space(char c)
{
    return c == ' ' || c == '\n' || c == '\t' || c == '\r' || c == '\f' || c == '\v';
}

/* Reads the first few numbers of a file (its header). */
static void read_head(const char *path, long long *values, int count)
{
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        fprintf(stderr, "Cannot open %s\n", path);
        fail("Input file missing");
    }
    char text[512];
    const size_t got = fread(text, 1, sizeof text - 1, file);
    fclose(file);
    text[got] = '\0';
    char *position = text;
    for (int i = 0; i < count; i++) {
        char *end;
        values[i] = strtoll(position, &end, 10);
        if (end == position) {
            fprintf(stderr, "Bad header in %s\n", path);
            fail("Input file header is not numeric");
        }
        position = end;
    }
}

typedef enum { FILE_A, FILE_X, FILE_W } FileKind;

/* Where each token of a file goes. Tokens before `header` are skipped. */
typedef struct {
    FileKind kind;
    const Dims *d;
    const Data *s;
    long long header;   /* numbers at the start of the file that are not data */
    long long expected; /* data numbers the header promises */
} Sink;

static long long checked_int(const char *text, char **end)
{
    const long long value = strtoll(text, end, 10);
    if (*end == text || (**end != '\0' && !is_space(**end)) || value < INT_MIN || value > INT_MAX) {
        fail("Bad integer in an input file");
    }
    return value;
}

static float checked_float(const char *text, char **end)
{
    const float value = strtof(text, end);
    if (*end == text || (**end != '\0' && !is_space(**end))) {
        fail("Bad number in an input file");
    }
    return value;
}

static void store_token(const Sink *k, long long index, const char *text)
{
    index -= k->header;
    if (index < 0 || index >= k->expected) {
        return; /* header number, or extra numbers after the data */
    }
    char *end;
    if (k->kind == FILE_A) {
        const long long pointers = (long long)k->d->n + 1;
        if (index < pointers) {
            k->s->row_ptr[index] = (int)checked_int(text, &end);
        } else if (index < pointers + k->d->nnz) {
            k->s->col_idx[index - pointers] = (int)checked_int(text, &end);
        } else {
            k->s->values[index - pointers - k->d->nnz] = checked_float(text, &end);
        }
    } else if (k->kind == FILE_X) {
        k->s->x[index] = checked_float(text, &end);
    } else {
        k->s->w[index] = checked_float(text, &end);
    }
}

/*
 * The ranks of `comm` split one text file by byte range. A number belongs to the
 * rank whose range holds its first byte. Each rank counts its numbers, an
 * exclusive scan gives the index of its first number, and then it parses them.
 * Only whitespace between numbers matters, so the line layout does not.
 * Returns the number of whitespace-separated numbers in the whole file.
 */
static long long parse_file(MPI_Comm comm, const char *path, const Sink *sink)
{
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        fprintf(stderr, "Cannot open %s\n", path);
        fail("Input file missing");
    }
    if (fseeko(file, 0, SEEK_END) != 0) {
        fail("Cannot find the size of an input file");
    }
    const long long file_size = (long long)ftello(file);
    const long long begin = file_size * rank / size;
    const long long end = file_size * (rank + 1) / size;
    const long long read_from = begin > 0 ? begin - 1 : 0; /* one byte before: was it whitespace? */
    const long long read_to = end + OVERLAP_BYTES < file_size ? end + OVERLAP_BYTES : file_size;
    const size_t length = (size_t)(read_to - read_from);

    char *buffer = allocate(length + 1, 1);
    if (fseeko(file, (off_t)read_from, SEEK_SET) != 0 || fread(buffer, 1, length, file) != length) {
        fail("Could not read an input file");
    }
    fclose(file);
    buffer[length] = '\0';
    const char *chunk = buffer + (begin - read_from);
    const long long chunk_length = end - begin;
    const int starts_in_space = begin == 0 ? 1 : is_space(buffer[0]);

    long long count = 0;
    int previous_space = starts_in_space;
    for (long long i = 0; i < chunk_length; i++) {
        const int space = is_space(chunk[i]);
        count += (!space && previous_space);
        previous_space = space;
    }

    long long first = 0;
    MPI_Exscan(&count, &first, 1, MPI_LONG_LONG, MPI_SUM, comm);
    if (rank == 0) {
        first = 0;
    }

    long long index = first;
    const char *last_token = NULL;
    previous_space = starts_in_space;
    for (long long i = 0; i < chunk_length; i++) {
        const int space = is_space(chunk[i]);
        if (!space && previous_space) {
            store_token(sink, index++, chunk + i);
            last_token = chunk + i;
        }
        previous_space = space;
    }
    /* The last number of a chunk may run past the bytes we read: make sure it did not. */
    if (last_token != NULL && read_to < file_size) {
        const char *p = last_token;
        while (*p != '\0' && !is_space(*p)) {
            p++;
        }
        if (*p == '\0') {
            fail("An input file has a number longer than 1024 characters");
        }
    }
    free(buffer);

    long long total = 0;
    MPI_Allreduce(&count, &total, 1, MPI_LONG_LONG, MPI_SUM, comm);
    return total;
}

/* ---------- Nodes and shared memory ---------- */

static Node split_nodes(void)
{
    Node nd = {0};
    MPI_Comm_rank(MPI_COMM_WORLD, &nd.world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nd.world_size);

    /* SCALE_TEST_NODES=k pretends there are k nodes (for testing on one machine). */
    const char *pretend = getenv("SCALE_TEST_NODES");
    if (pretend != NULL && atoi(pretend) > 0) {
        MPI_Comm_split(MPI_COMM_WORLD, nd.world_rank % atoi(pretend), nd.world_rank, &nd.node);
    } else {
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, nd.world_rank,
                            MPI_INFO_NULL, &nd.node);
    }
    MPI_Comm_rank(nd.node, &nd.node_rank);
    MPI_Comm_size(nd.node, &nd.node_size);

    /* The leader is the lowest rank on each node. */
    MPI_Comm_split(MPI_COMM_WORLD, nd.node_rank == 0 ? 0 : MPI_UNDEFINED, nd.world_rank,
                   &nd.leaders);
    int ids[2] = {0, 0};
    if (nd.node_rank == 0) {
        MPI_Comm_rank(nd.leaders, &ids[0]);
        MPI_Comm_size(nd.leaders, &ids[1]);
    }
    MPI_Bcast(ids, 2, MPI_INT, 0, nd.node);
    nd.node_id = ids[0];
    nd.nodes = ids[1];
    return nd;
}

/* One window per node, carved into the arrays we need. */
static Data make_shared_data(const Dims *d, Node *nd, int need_z)
{
    const size_t n = (size_t)d->n, nnz = (size_t)d->nnz;
    const size_t f = (size_t)d->features, h = (size_t)d->hidden;
    const size_t bytes[6] = {(n + 1) * sizeof(int), nnz * sizeof(int), nnz * sizeof(float),
                             n * f * sizeof(float), f * h * sizeof(float),
                             need_z ? n * h * sizeof(float) : 0};
    size_t offset[6];
    size_t total = 0;
    for (int i = 0; i < 6; i++) {
        offset[i] = total;
        total += (bytes[i] + 63) / 64 * 64;
    }

    char *base;
    MPI_Win_allocate_shared(nd->node_rank == 0 ? (MPI_Aint)total : 0, 1, MPI_INFO_NULL,
                            nd->node, &base, &nd->win);
    if (nd->node_rank != 0) {
        MPI_Aint size;
        int unit;
        MPI_Win_shared_query(nd->win, 0, &size, &unit, &base);
    }
    MPI_Win_lock_all(MPI_MODE_NOCHECK, nd->win);

    Data s;
    s.row_ptr = (int *)(base + offset[0]);
    s.col_idx = (int *)(base + offset[1]);
    s.values = (float *)(base + offset[2]);
    s.x = (float *)(base + offset[3]);
    s.w = (float *)(base + offset[4]);
    s.z = (float *)(base + offset[5]);
    return s;
}

/* Makes writes by one rank on the node visible to the others. */
static void node_sync(const Node *nd)
{
    MPI_Win_sync(nd->win);
    MPI_Barrier(nd->node);
    MPI_Win_sync(nd->win);
}

/* ---------- Work distribution ---------- */

/* Ranks are numbered node by node, so each node owns one block of rows. */
static int *first_worker_of_each_node(const Node *nd)
{
    int *node_of_rank = allocate((size_t)nd->world_size, sizeof(int));
    MPI_Allgather(&nd->node_id, 1, MPI_INT, node_of_rank, 1, MPI_INT, MPI_COMM_WORLD);
    int *first = allocate((size_t)nd->nodes + 1, sizeof(int));
    for (int r = 0; r < nd->world_size; r++) {
        first[node_of_rank[r] + 1]++;
    }
    for (int k = 0; k < nd->nodes; k++) {
        first[k + 1] += first[k];
    }
    free(node_of_rank);
    return first;
}

/*
 * Splits the rows into `workers` contiguous blocks. Block w is rows bounds[w] to
 * bounds[w+1]-1.
 *   equal: the same number of rows each.
 *   nnz:   about the same number of nonzeros each.
 *   cost:  about the same nonzeros + per-row cost; for (AX)W every row also pays
 *          for a dense multiply with W (about hidden/2 nonzeros).
 *   io:    cost, plus the price of formatting and writing the row's output. On
 *          Expanse (job 56170406, 1 rank) sparse compute took 12.4 ns per nonzero
 *          at 64 columns while formatting and writing took 0.47 us per output
 *          value, so one output row is worth about 2400 * hidden / width nonzeros
 *          (width = columns of the dense matrix the sparse kernel multiplies).
 *          This keeps the output work, which dominates the program, balanced.
 * A matrix with no nonzeros is split by rows.
 */
enum { IO_ROW_NNZ_EQUIVALENT = 2400 };

static void partition_rows(const Dims *d, const int *row_ptr, Partition mode, int use_xw_first,
                           int workers, int *bounds)
{
    bounds[0] = 0;
    if (mode == PARTITION_EQUAL || d->nnz == 0) {
        for (int w = 1; w <= workers; w++) {
            bounds[w] = (int)((long long)d->n * w / workers);
        }
        return;
    }
    long long row_cost = 0;
    if (mode != PARTITION_NNZ) {
        row_cost = 1 + (use_xw_first ? 0 : d->hidden / 2);
    }
    if (mode == PARTITION_IO) {
        const int width = use_xw_first ? d->hidden : d->features;
        row_cost += (long long)IO_ROW_NNZ_EQUIVALENT * d->hidden / width;
    }
    const long long total = d->nnz + row_cost * d->n;
    int row = 0;
    for (int w = 1; w < workers; w++) {
        while (row < d->n && (row_ptr[row] + row_cost * row) * workers < total * w) {
            row++;
        }
        bounds[w] = row;
    }
    bounds[workers] = d->n; /* trailing empty rows still belong to the last block */
}

/* ---------- Arithmetic ---------- */

/*
 * out = (rows row_begin..row_end-1 of A) * b, where b has `width` columns.
 * Same shape as Rolando's v21 kernel: dense columns in blocks of 128, kept out of
 * line (his log, entries 05-06: noinline cut the sparse stage by 20-30%) and
 * without `restrict` (it made the sparse stage slower in his tests).
 */
enum { FEATURE_BLOCK = 128 };
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void sparse_times_dense(const Data *s, int row_begin, int row_end,
                               const float *b, int width, float *out)
{
    for (int row = row_begin; row < row_end; row++) {
        float *y = out + (size_t)(row - row_begin) * width;
        memset(y, 0, (size_t)width * sizeof(float));
        for (int block = 0; block < width;) {
            const int end = width - block < FEATURE_BLOCK ? width : block + FEATURE_BLOCK;
            for (int p = s->row_ptr[row]; p < s->row_ptr[row + 1]; p++) {
                const float *x = b + (size_t)s->col_idx[p] * width;
                const float value = s->values[p];
                for (int j = block; j < end; j++) {
                    y[j] += value * x[j];
                }
            }
            block = end;
        }
    }
}

/* c (m x n) = a (m x k) * b (k x n), all row-major. */
static void dense_multiply(int m, int k, int n, const float *a, const float *b, float *c)
{
    if (m > 0) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0f,
                    a, k, b, n, 0.0f, c, n);
    }
}

/* ---------- Output: every rank formats and writes its own rows ---------- */

typedef struct {
    char *text;
    size_t length;
} Text;

static Text format_rows(const float *y, int rows, int columns)
{
    size_t capacity = (size_t)rows * (size_t)columns * 13 + 64;
    char *text = allocate(capacity, 1);
    size_t length = 0;
    for (int row = 0; row < rows; row++) {
        for (int col = 0; col < columns; col++) {
            if (length + 40 > capacity) {
                capacity *= 2;
                text = realloc(text, capacity);
                if (text == NULL) {
                    fail("Out of memory while formatting output");
                }
            }
            length += (size_t)snprintf(text + length, 40, "%.9g%c",
                                       y[(size_t)row * columns + col],
                                       col + 1 == columns ? '\n' : ' ');
        }
    }
    Text out = {text, length};
    return out;
}

/*
 * Writes the header and every rank's rows. `worker` is this rank's block of rows;
 * blocks are in row order, so each block's offset is the sum of the lengths of
 * the blocks before it. With path "-" the rows go to standard output through
 * rank 0 instead.
 */
static void write_output(const char *path, const Dims *d, const Node *nd, int worker,
                         const Text *mine)
{
    long long pair[2] = {worker, (long long)mine->length};
    long long *all = allocate((size_t)2 * nd->world_size, sizeof(long long));
    MPI_Allgather(pair, 2, MPI_LONG_LONG, all, 2, MPI_LONG_LONG, MPI_COMM_WORLD);

    long long *length_of = allocate((size_t)nd->world_size, sizeof(long long));
    int *rank_of = allocate((size_t)nd->world_size, sizeof(int));
    for (int r = 0; r < nd->world_size; r++) {
        length_of[all[2 * r]] = all[2 * r + 1];
        rank_of[all[2 * r]] = r;
    }
    char header[64];
    const int header_length = snprintf(header, sizeof header, "%d %d\n", d->n, d->hidden);
    long long offset = header_length;
    long long total = header_length;
    for (int w = 0; w < nd->world_size; w++) {
        if (w < worker) {
            offset += length_of[w];
        }
        total += length_of[w];
    }

    if (strcmp(path, "-") == 0) {
        if (nd->world_rank == 0) {
            fwrite(header, 1, (size_t)header_length, stdout);
        }
        for (int w = 0; w < nd->world_size; w++) {
            const int owner = rank_of[w];
            if (nd->world_rank == 0) {
                if (owner == 0) {
                    fwrite(mine->text, 1, mine->length, stdout);
                } else {
                    char *piece = allocate((size_t)(length_of[w] < WRITE_PIECE ? length_of[w] : WRITE_PIECE) + 1, 1);
                    for (long long done = 0; done < length_of[w]; ) {
                        const int n = (int)(length_of[w] - done < WRITE_PIECE ? length_of[w] - done : WRITE_PIECE);
                        MPI_Recv(piece, n, MPI_BYTE, owner, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                        fwrite(piece, 1, (size_t)n, stdout);
                        done += n;
                    }
                    free(piece);
                }
            } else if (nd->world_rank == owner) {
                for (size_t done = 0; done < mine->length; ) {
                    const int n = (int)(mine->length - done < WRITE_PIECE ? mine->length - done : WRITE_PIECE);
                    MPI_Send(mine->text + done, n, MPI_BYTE, 0, 0, MPI_COMM_WORLD);
                    done += (size_t)n;
                }
            }
        }
        fflush(stdout);
    } else {
        MPI_File file;
        if (MPI_File_open(MPI_COMM_WORLD, path, MPI_MODE_CREATE | MPI_MODE_WRONLY,
                          MPI_INFO_NULL, &file) != MPI_SUCCESS) {
            fail("Cannot open the output file");
        }
        if (MPI_File_set_size(file, total) != MPI_SUCCESS) { /* also drops any older, longer file */
            fail("Cannot size the output file");
        }
        int failed = 0;
        if (nd->world_rank == 0) {
            failed |= MPI_File_write_at(file, 0, header, header_length, MPI_BYTE,
                                        MPI_STATUS_IGNORE) != MPI_SUCCESS;
        }
        for (size_t done = 0; done < mine->length; ) {
            const int n = (int)(mine->length - done < WRITE_PIECE ? mine->length - done : WRITE_PIECE);
            failed |= MPI_File_write_at(file, (MPI_Offset)(offset + (long long)done),
                                        mine->text + done, n, MPI_BYTE,
                                        MPI_STATUS_IGNORE) != MPI_SUCCESS;
            done += (size_t)n;
        }
        failed |= MPI_File_close(&file) != MPI_SUCCESS;
        if (failed) {
            fail("Could not write the output file");
        }
    }
    free(all);
    free(length_of);
    free(rank_of);
}

/* ---------- Report ---------- */

static void print_report(FILE *out, const Dims *d, const Data *s, const Node *nd,
                         const Options *opt, int use_xw_first, const int *bounds,
                         const double *phase_max, double elapsed, double inclusive,
                         double compute_min, double compute_sum, double read_time,
                         double write_time, double program_time)
{
    int rows_min = d->n, rows_max = 0, nnz_min = d->nnz, nnz_max = 0;
    for (int w = 0; w < nd->world_size; w++) {
        const int rows = bounds[w + 1] - bounds[w];
        const int nnz = s->row_ptr[bounds[w + 1]] - s->row_ptr[bounds[w]];
        rows_min = rows < rows_min ? rows : rows_min;
        rows_max = rows > rows_max ? rows : rows_max;
        nnz_min = nnz < nnz_min ? nnz : nnz_min;
        nnz_max = nnz > nnz_max ? nnz : nnz_max;
    }
    const double nnz_average = (double)d->nnz / nd->world_size;
    const double moved_mib = (use_xw_first && opt->xw == XW_DISTRIBUTE && nd->nodes > 1)
        ? (double)d->n * d->hidden * sizeof(float) / (1024.0 * 1024.0) * (nd->nodes - 1) / nd->nodes
        : 0.0;

    fprintf(out, "Order=%s Ranks=%d Nodes=%d OpenBLAS_threads=%d\n",
            use_xw_first ? "A(XW)" : "(AX)W", nd->world_size, nd->nodes,
            openblas_get_num_threads());
    fprintf(out, "Options: partition=%s xw=%s input=parallel output=parallel\n",
            partition_name(opt->partition), opt->xw == XW_REPLICATE ? "replicate" : "distribute");
    /* The six labels below match the earlier programs so the same drivers can parse them. */
    fprintf(out, "CSR distribution = %.9f seconds\nRoot XW = %.9f seconds\n"
                 "Dense broadcast = %.9f seconds\nLocal computation = %.9f seconds\n"
                 "Output gathering = %.9f seconds\nMPI elapsed time = %.9f seconds\n"
                 "MPI setup-inclusive time = %.9f seconds\n",
            phase_max[0], phase_max[1], phase_max[2], phase_max[3], 0.0, elapsed, inclusive);
    fprintf(out, "Input reading = %.9f seconds (not in MPI elapsed time)\n", read_time);
    fprintf(out, "Output writing = %.9f seconds (not in MPI elapsed time)\n", write_time);
    fprintf(out, "Program time (read + compute + write) = %.9f seconds\n", program_time);
    fprintf(out, "Data moved between nodes: CSR and X = 0 MiB, dense XW = %.3f MiB per node\n",
            moved_mib);
    fprintf(out, "Rows per rank: min=%d max=%d\n", rows_min, rows_max);
    fprintf(out, "Nonzeros per rank: min=%d max=%d average=%.6f\n", nnz_min, nnz_max, nnz_average);
    if (d->nnz > 0) {
        fprintf(out, "Nonzero imbalance ratio = %.6f\n", nnz_max / nnz_average);
    } else {
        fprintf(out, "Nonzero imbalance ratio = N/A (zero nonzeros)\n");
    }
    fprintf(out, "Rank-local computation: min=%.9f max=%.9f average=%.9f seconds\n",
            compute_min, phase_max[3], compute_sum / nd->world_size);
}

/* Checks what the header promised, once the data is in shared memory. */
static void validate_csr(const Dims *d, const Data *s, const Node *nd)
{
    if (nd->node_rank == 0 && (s->row_ptr[0] != 0 || s->row_ptr[d->n] != d->nnz)) {
        fail("CSR row pointers must start at 0 and end at nnz");
    }
    const long long rows = d->n;
    for (long long i = rows * nd->node_rank / nd->node_size; i < rows * (nd->node_rank + 1) / nd->node_size; i++) {
        if (s->row_ptr[i] > s->row_ptr[i + 1] || s->row_ptr[i] < 0) {
            fail("CSR row pointers must not decrease");
        }
    }
    const long long nnz = d->nnz;
    for (long long p = nnz * nd->node_rank / nd->node_size; p < nnz * (nd->node_rank + 1) / nd->node_size; p++) {
        if (s->col_idx[p] < 0 || s->col_idx[p] >= d->n) {
            fail("CSR column index out of range");
        }
    }
}

static Dims make_dims(const long long *h)
{
    /* h: A header (rows, columns, nnz), X header (rows, columns), W header (rows, columns). */
    if (h[0] <= 0 || h[1] != h[0] || h[2] < 0 || h[3] != h[0] || h[4] <= 0 || h[5] != h[4] ||
        h[6] <= 0) {
        fail("Expected A = NxN, X = NxF and W = FxH with positive sizes");
    }
    if (h[0] > INT_MAX || h[2] > INT_MAX || h[4] > INT_MAX || h[6] > INT_MAX ||
        h[0] * h[6] > INT_MAX) {
        fail("Matrices are too large for this program (N*H must fit in an int)");
    }
    Dims d = {(int)h[0], (int)h[2], (int)h[4], (int)h[6]};
    return d;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    const double program_start = MPI_Wtime();
    if (argc != 4 && argc != 5) {
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank == 0) {
            fprintf(stderr, "Usage: %s A.csr X.dense W.dense [Y.dense]\n", argv[0]);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    openblas_set_num_threads(1);
    const Options opt = read_options();
    const char *output_path = argc == 5 ? argv[4]
                              : getenv("SCALE_OUTPUT") != NULL ? getenv("SCALE_OUTPUT") : "Y.dense";
    FILE *report = strcmp(output_path, "-") == 0 ? stderr : stdout;

    /* Setup: node communicators, then (once sizes are known) the shared window. */
    double setup_time = 0.0;
    double t = MPI_Wtime();
    Node node = split_nodes();
    setup_time += MPI_Wtime() - t;

    long long head[7];
    if (node.node_rank == 0) {
        read_head(argv[1], head, 3);
        read_head(argv[2], head + 3, 2);
        read_head(argv[3], head + 5, 2);
    }
    MPI_Bcast(head, 7, MPI_LONG_LONG, 0, node.node);
    const Dims d = make_dims(head);
    const int use_xw_first = d.hidden <= d.features;

    t = MPI_Wtime();
    const Data s = make_shared_data(&d, &node, use_xw_first);
    int *first_worker = first_worker_of_each_node(&node);
    const int worker = first_worker[node.node_id] + node.node_rank;
    int *bounds = allocate((size_t)node.world_size + 1, sizeof(int));
    setup_time += MPI_Wtime() - t;

    /* Input: each node parses all three files, split among its ranks. */
    const double read_start = MPI_Wtime();
    const Sink sinks[3] = {
        {FILE_A, &d, &s, 3, (long long)d.n + 1 + 2LL * d.nnz},
        {FILE_X, &d, &s, 2, (long long)d.n * d.features},
        {FILE_W, &d, &s, 2, (long long)d.features * d.hidden},
    };
    for (int i = 0; i < 3; i++) {
        const long long found = parse_file(node.node, argv[1 + i], &sinks[i]);
        if (found < sinks[i].header + sinks[i].expected) {
            fprintf(stderr, "%s has %lld numbers but its header needs %lld\n", argv[1 + i], found,
                    sinks[i].header + sinks[i].expected);
            fail("An input file has fewer numbers than its header promises");
        }
    }
    node_sync(&node);
    validate_csr(&d, &s, &node);
    MPI_Barrier(MPI_COMM_WORLD);
    const double read_time = MPI_Wtime() - read_start;

    /* ---- Timed section: the same work as the earlier programs, without I/O ---- */
    double phase[4] = {0}; /* partition, XW, dense exchange, local compute */
    const double start = MPI_Wtime();
    t = start;
    partition_rows(&d, s.row_ptr, opt.partition, use_xw_first, node.world_size, bounds);
    phase[0] = MPI_Wtime() - t;

    t = MPI_Wtime();
    if (use_xw_first) {
        /* replicate: this node computes every row of XW. distribute: only its slice. */
        long long node_lo = 0, node_hi = d.n;
        if (opt.xw == XW_DISTRIBUTE) {
            node_lo = (long long)d.n * node.node_id / node.nodes;
            node_hi = (long long)d.n * (node.node_id + 1) / node.nodes;
        }
        const long long span = node_hi - node_lo;
        const long long lo = node_lo + span * node.node_rank / node.node_size;
        const long long hi = node_lo + span * (node.node_rank + 1) / node.node_size;
        dense_multiply((int)(hi - lo), d.features, d.hidden, s.x + (size_t)lo * d.features, s.w,
                       s.z + (size_t)lo * d.hidden);
        node_sync(&node);
    }
    phase[1] = MPI_Wtime() - t;

    t = MPI_Wtime();
    if (use_xw_first && opt.xw == XW_DISTRIBUTE && node.nodes > 1) {
        if (node.node_rank == 0) {
            int *counts = allocate((size_t)node.nodes, sizeof(int));
            int *displs = allocate((size_t)node.nodes, sizeof(int));
            for (int k = 0; k < node.nodes; k++) {
                const long long lo = (long long)d.n * k / node.nodes;
                const long long hi = (long long)d.n * (k + 1) / node.nodes;
                displs[k] = (int)(lo * d.hidden);
                counts[k] = (int)((hi - lo) * d.hidden);
            }
            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, s.z, counts, displs, MPI_FLOAT,
                           node.leaders);
            free(counts);
            free(displs);
        }
        node_sync(&node);
    }
    phase[2] = MPI_Wtime() - t;

    t = MPI_Wtime();
    const int row_begin = bounds[worker], row_end = bounds[worker + 1];
    const int my_rows = row_end - row_begin;
    float *y = allocate((size_t)my_rows * d.hidden, sizeof(float));
    if (use_xw_first) {
        sparse_times_dense(&s, row_begin, row_end, s.z, d.hidden, y);
    } else {
        float *ax = allocate((size_t)my_rows * d.features, sizeof(float));
        sparse_times_dense(&s, row_begin, row_end, s.x, d.features, ax);
        dense_multiply(my_rows, d.features, d.hidden, ax, s.w, y);
        free(ax);
    }
    phase[3] = MPI_Wtime() - t;
    const double elapsed = MPI_Wtime() - start;
    /* ---- End of timed section ---- */

    const double write_start = MPI_Wtime();
    Text mine = format_rows(y, my_rows, d.hidden);
    write_output(output_path, &d, &node, worker, &mine);
    const double write_time = MPI_Wtime() - write_start;
    const double program_time = MPI_Wtime() - program_start;

    double phase_max[4], mine_times[5] = {elapsed, elapsed + setup_time, read_time, write_time, program_time};
    double max_times[5], compute_min, compute_sum;
    MPI_Reduce(phase, phase_max, 4, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(mine_times, max_times, 5, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&phase[3], &compute_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&phase[3], &compute_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    if (node.world_rank == 0) {
        print_report(report, &d, &s, &node, &opt, use_xw_first, bounds, phase_max, max_times[0],
                     max_times[1], compute_min, compute_sum, max_times[2], max_times[3],
                     max_times[4]);
    }

    free(mine.text);
    free(y);
    MPI_Win_unlock_all(node.win);
    MPI_Win_free(&node.win);
    MPI_Comm_free(&node.node);
    if (node.leaders != MPI_COMM_NULL) {
        MPI_Comm_free(&node.leaders);
    }
    free(first_worker);
    free(bounds);
    MPI_Finalize();
    return EXIT_SUCCESS;
}
