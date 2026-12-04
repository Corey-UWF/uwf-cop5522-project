/*
 * mpi_nodeshared_proposal.c - the proposal's MPI structure, with node-shared dense data.
 *
 * The project proposal describes this MPI design, and this program keeps it exactly:
 *   - rank 0 reads A (CSR), X and W;
 *   - the rows of A are split into contiguous blocks of about equal work and each
 *     rank receives ITS OWN rows with MPI_Scatterv (a private local CSR);
 *   - X, W (or the dense intermediate XW) are replicated to every rank;
 *   - every rank multiplies its rows, and MPI_Gatherv collects Y on rank 0.
 * The only addition is how "replicated to every rank" is done. Ranks on the same
 * node share ONE copy of the dense matrices in an MPI-3 shared-memory window, so
 * the network carries one copy per node rather than one per rank, and the ranks on
 * the root node compute X*W together instead of rank 0 doing it alone.
 * Compare with mpi_nodeshared_spec.c, which also shares A and Y inside a node.
 *
 * Arithmetic and order are the project's: Y = A (X W) when H <= F, otherwise
 * (A X) W; single-precision floats; Rolando's v21 sparse kernel (128-column blocks,
 * noinline, no restrict); OpenBLAS SGEMM with one thread.
 * Rows are split with the same rule as mpi_nodeshared (nonzeros + a per-row cost).
 *
 * Usage: mpirun -np P ./mpi-nodeshared-proposal A.csr X.dense W.dense [Y.dense]
 *   With three arguments Y goes to $SCALE_OUTPUT (default Y.dense; "-" = stdout,
 *   and then the report goes to stderr).
 */
#include <mpi.h>

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* OpenBLAS declarations, because some systems have no cblas.h. */
enum { CblasRowMajor = 101, CblasNoTrans = 111 };
extern void cblas_sgemm(const int order, const int trans_a, const int trans_b,
                        const int m, const int n, const int k, const float alpha,
                        const float *a, const int lda, const float *b,
                        const int ldb, const float beta, float *c, const int ldc);
extern void openblas_set_num_threads(int threads);
extern int openblas_get_num_threads(void);

typedef struct {
    int n;        /* A is n x n */
    int nnz;      /* nonzeros in A */
    int features; /* X is n x features */
    int hidden;   /* W is features x hidden, Y is n x hidden */
} Dims;

/* A block of rows of A in CSR form; row_ptr[0] == 0 and row_ptr[rows] == nnz. */
typedef struct {
    int rows;
    int *row_ptr;
    int *col_idx;
    float *values;
} Csr;

/* The dense matrices, in the node's shared window. */
typedef struct {
    float *x;
    float *w;
    float *xw; /* n x hidden, only used for A(XW) */
} Dense;

typedef struct {
    int world_rank, world_size;
    MPI_Comm node;          /* the ranks on this node */
    int node_rank;
    int node_size;
    MPI_Comm leaders;       /* one rank per node; MPI_COMM_NULL on the others */
    int node_id, nodes;     /* number of this node, and how many nodes there are */
    MPI_Win win;            /* shared window owned by `node` */
} Node;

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

/* ---------- Reading and writing files (rank 0 only) ---------- */

static char *read_file(const char *path)
{
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        fprintf(stderr, "Cannot open %s\n", path);
        fail("Input file missing");
    }
    fseek(file, 0, SEEK_END);
    long size = ftell(file);
    rewind(file);
    char *text = allocate((size_t)size + 1, 1);
    if (fread(text, 1, (size_t)size, file) != (size_t)size) {
        fail("Could not read input file");
    }
    fclose(file);
    return text;
}

static int next_int(char **position)
{
    char *end;
    long value = strtol(*position, &end, 10);
    if (end == *position || value < INT_MIN || value > INT_MAX) {
        fail("Bad integer in input file");
    }
    *position = end;
    return (int)value;
}

static float next_float(char **position)
{
    char *end;
    float value = strtof(*position, &end);
    if (end == *position) {
        fail("Bad number in input file");
    }
    *position = end;
    return value;
}

/* Text of the three input files and the current parse positions. */
typedef struct {
    char *a_text, *x_text, *w_text;
    char *a, *x, *w;
} Inputs;

static Dims read_headers(Inputs *in, char **argv)
{
    in->a = in->a_text = read_file(argv[1]);
    in->x = in->x_text = read_file(argv[2]);
    in->w = in->w_text = read_file(argv[3]);

    Dims d;
    const int rows = next_int(&in->a);
    const int columns = next_int(&in->a);
    d.n = rows;
    d.nnz = next_int(&in->a);
    const int x_rows = next_int(&in->x);
    d.features = next_int(&in->x);
    const int w_rows = next_int(&in->w);
    d.hidden = next_int(&in->w);

    if (d.n <= 0 || columns != d.n || d.nnz < 0 || d.features <= 0 ||
        d.hidden <= 0 || x_rows != d.n || w_rows != d.features) {
        fail("Expected A = NxN, X = NxF and W = FxH with positive sizes");
    }
    /* Keeps every MPI count and BLAS dimension inside a 32-bit int. */
    if ((long long)d.n * d.features > INT_MAX || (long long)d.n * d.hidden > INT_MAX ||
        (long long)d.features * d.hidden > INT_MAX) {
        fail("Matrices are too large for this program");
    }
    return d;
}

/* Fills the whole of A (private to rank 0) and X, W (in the shared window). */
static void read_bodies(Inputs *in, const Dims *d, const Csr *a, const Dense *dense)
{
    a->row_ptr[0] = next_int(&in->a);
    for (int i = 1; i <= d->n; i++) {
        a->row_ptr[i] = next_int(&in->a);
        if (a->row_ptr[i] < a->row_ptr[i - 1] || a->row_ptr[i] > d->nnz) {
            fail("CSR row pointers must not decrease and must end at nnz");
        }
    }
    if (a->row_ptr[0] != 0 || a->row_ptr[d->n] != d->nnz) {
        fail("CSR row pointers must start at 0 and end at nnz");
    }
    for (int p = 0; p < d->nnz; p++) {
        a->col_idx[p] = next_int(&in->a);
        if (a->col_idx[p] < 0 || a->col_idx[p] >= d->n) {
            fail("CSR column index out of range");
        }
    }
    for (int p = 0; p < d->nnz; p++) {
        a->values[p] = next_float(&in->a);
    }
    for (size_t i = 0; i < (size_t)d->n * d->features; i++) {
        dense->x[i] = next_float(&in->x);
    }
    for (size_t i = 0; i < (size_t)d->features * d->hidden; i++) {
        dense->w[i] = next_float(&in->w);
    }
    free(in->a_text);
    free(in->x_text);
    free(in->w_text);
}

/* Writes the n x columns matrix to `path`; "-" means stdout. */
static void write_dense(const char *path, const float *values, int rows, int columns)
{
    const int to_stdout = strcmp(path, "-") == 0;
    FILE *file = to_stdout ? stdout : fopen(path, "w");
    if (file == NULL) {
        fail("Cannot open the output file");
    }
    fprintf(file, "%d %d\n", rows, columns);
    for (int row = 0; row < rows; row++) {
        for (int col = 0; col < columns; col++) {
            fprintf(file, "%.9g%c", values[(size_t)row * columns + col],
                    col + 1 == columns ? '\n' : ' ');
        }
    }
    if (ferror(file) || (to_stdout ? fflush(file) : fclose(file)) != 0) {
        fail("Could not finish writing the output file");
    }
}

/* ---------- Nodes and shared memory ---------- */

static Node split_nodes(void)
{
    Node nd = {0};
    MPI_Comm_rank(MPI_COMM_WORLD, &nd.world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nd.world_size);

    /* NODESHARED_TEST_NODES=k pretends there are k nodes (for testing on one machine). */
    const char *pretend = getenv("NODESHARED_TEST_NODES");
    if (pretend != NULL && atoi(pretend) > 0) {
        MPI_Comm_split(MPI_COMM_WORLD, nd.world_rank % atoi(pretend), nd.world_rank, &nd.node);
    } else {
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, nd.world_rank,
                            MPI_INFO_NULL, &nd.node);
    }
    MPI_Comm_rank(nd.node, &nd.node_rank);
    MPI_Comm_size(nd.node, &nd.node_size);

    /* The leader is the lowest rank on each node, so rank 0 leads the root node. */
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

/* One shared window per node holding X, W and the dense intermediate XW. */
static Dense make_shared_dense(const Dims *d, Node *nd)
{
    const size_t n = (size_t)d->n, f = (size_t)d->features, h = (size_t)d->hidden;
    const size_t bytes[3] = {n * f * sizeof(float), f * h * sizeof(float),
                             n * h * sizeof(float)};
    size_t offset[3];
    size_t total = 0;
    for (int i = 0; i < 3; i++) {
        offset[i] = total;
        total += (bytes[i] + 63) / 64 * 64;
    }

    char *base;
    MPI_Win_allocate_shared(nd->node_rank == 0 ? (MPI_Aint)total : 0, 1,
                            MPI_INFO_NULL, nd->node, &base, &nd->win);
    if (nd->node_rank != 0) {
        MPI_Aint size;
        int unit;
        MPI_Win_shared_query(nd->win, 0, &size, &unit, &base);
    }
    MPI_Win_lock_all(MPI_MODE_NOCHECK, nd->win);

    Dense dense;
    dense.x = (float *)(base + offset[0]);
    dense.w = (float *)(base + offset[1]);
    dense.xw = (float *)(base + offset[2]);
    return dense;
}

/* Makes writes by one rank on the node visible to the others. */
static void node_sync(const Node *nd)
{
    MPI_Win_sync(nd->win);
    MPI_Barrier(nd->node);
    MPI_Win_sync(nd->win);
}

/* Broadcast from the root node's leader to the other leaders, in 1 GiB pieces. */
static void broadcast_between_nodes(const Node *nd, void *buffer, size_t bytes)
{
    if (nd->node_rank != 0) {
        return;
    }
    char *position = buffer;
    while (bytes > 0) {
        const int piece = bytes > ((size_t)1 << 30) ? (1 << 30) : (int)bytes;
        MPI_Bcast(position, piece, MPI_BYTE, 0, nd->leaders);
        position += piece;
        bytes -= (size_t)piece;
    }
}

/* ---------- Work distribution ---------- */

/*
 * Splits the rows into `workers` contiguous blocks with about equal work (rank 0).
 * Row cost = its nonzeros + row_cost. For (AX)W every row also pays for a
 * dense multiply with W (about hidden/2 nonzero-equivalents).
 * Block w is rows bounds[w] .. bounds[w+1]-1. A row is never split, so one very
 * long row can leave its block heavier than the others; that imbalance is
 * reported by the "Nonzero imbalance ratio".
 */
static void partition_rows(const Dims *d, const int *row_ptr, int use_xw_first,
                           int workers, int *bounds)
{
    const long long row_cost = 1 + (use_xw_first ? 0 : d->hidden / 2);
    const long long total = d->nnz + row_cost * d->n;
    int row = 0;
    bounds[0] = 0;
    for (int w = 1; w < workers; w++) {
        while (row < d->n && (row_ptr[row] + row_cost * row) * workers < total * w) {
            row++;
        }
        bounds[w] = row;
    }
    bounds[workers] = d->n; /* trailing empty rows still belong to the last block */
}

/*
 * Every rank receives its block of rows as a private CSR with MPI_Scatterv.
 * `all` is the whole matrix on rank 0 and unused elsewhere.
 */
static Csr scatter_rows(const Csr *all, const int *bounds, const Node *nd)
{
    const int workers = nd->world_size;
    int *counts = allocate((size_t)workers, sizeof(int));
    int *displs = allocate((size_t)workers, sizeof(int));

    /* Row pointers: rows + 1 entries per rank. Neighbouring blocks share one entry,
     * which is fine for the send side of MPI_Scatterv. */
    Csr mine = {0};
    mine.rows = bounds[nd->world_rank + 1] - bounds[nd->world_rank];
    mine.row_ptr = allocate((size_t)mine.rows + 1, sizeof(int));
    for (int w = 0; w < workers; w++) {
        counts[w] = bounds[w + 1] - bounds[w] + 1;
        displs[w] = bounds[w];
    }
    MPI_Scatterv(nd->world_rank == 0 ? all->row_ptr : NULL, counts, displs, MPI_INT,
                 mine.row_ptr, mine.rows + 1, MPI_INT, 0, MPI_COMM_WORLD);

    /* Column indices and values: one run of nonzeros per rank. */
    const int first = mine.row_ptr[0];
    const int nnz = mine.row_ptr[mine.rows] - first;
    for (int p = 0; p <= mine.rows; p++) { /* local row pointers start at zero */
        mine.row_ptr[p] -= first;
    }
    mine.col_idx = allocate((size_t)nnz, sizeof(int));
    mine.values = allocate((size_t)nnz, sizeof(float));
    if (nd->world_rank == 0) {
        for (int w = 0; w < workers; w++) {
            displs[w] = all->row_ptr[bounds[w]];
            counts[w] = all->row_ptr[bounds[w + 1]] - displs[w];
        }
    }
    /* Only rank 0 needs the counts; the others pass dummies that MPI ignores. */
    MPI_Scatterv(all->col_idx, counts, displs, MPI_INT, mine.col_idx, nnz, MPI_INT, 0,
                 MPI_COMM_WORLD);
    MPI_Scatterv(all->values, counts, displs, MPI_FLOAT, mine.values, nnz, MPI_FLOAT, 0,
                 MPI_COMM_WORLD);
    free(counts);
    free(displs);
    return mine;
}

/* ---------- Arithmetic ---------- */

/*
 * out = (rows of A) * b, where b has `width` columns.
 * Same shape as Rolando's v21 kernel: dense columns in blocks of 128, kept out of
 * line (his log, entries 05-06: noinline cut the sparse stage by 20-30%) and
 * without `restrict` (it made the sparse stage slower in his tests).
 */
enum { FEATURE_BLOCK = 128 };
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void sparse_times_dense(const Csr *a, const float *b, int width, float *out)
{
    for (int row = 0; row < a->rows; row++) {
        float *y = out + (size_t)row * width;
        memset(y, 0, (size_t)width * sizeof(float));
        for (int block = 0; block < width;) {
            const int end = width - block < FEATURE_BLOCK ? width : block + FEATURE_BLOCK;
            for (int p = a->row_ptr[row]; p < a->row_ptr[row + 1]; p++) {
                const float *x = b + (size_t)a->col_idx[p] * width;
                const float value = a->values[p];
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

/* ---------- Report ---------- */

static void print_report(FILE *out, const Dims *d, const Csr *a, const Node *nd,
                         int use_xw_first, const int *bounds, const double *phase_max,
                         double compute_min, double compute_sum, double total,
                         double inclusive, double read_time, double write_time)
{
    int rows_min = d->n, rows_max = 0, nnz_min = d->nnz, nnz_max = 0;
    for (int w = 0; w < nd->world_size; w++) {
        const int rows = bounds[w + 1] - bounds[w];
        const int nnz = a->row_ptr[bounds[w + 1]] - a->row_ptr[bounds[w]];
        rows_min = rows < rows_min ? rows : rows_min;
        rows_max = rows > rows_max ? rows : rows_max;
        nnz_min = nnz < nnz_min ? nnz : nnz_min;
        nnz_max = nnz > nnz_max ? nnz : nnz_max;
    }
    const double nnz_average = (double)d->nnz / nd->world_size;

    fprintf(out, "Order=%s Ranks=%d Nodes=%d OpenBLAS_threads=%d\n",
            use_xw_first ? "A(XW)" : "(AX)W", nd->world_size, nd->nodes,
            openblas_get_num_threads());
    fprintf(out, "CSR distribution = %.9f seconds\nRoot XW = %.9f seconds\n"
            "Dense broadcast = %.9f seconds\nLocal computation = %.9f seconds\n"
            "Output gathering = %.9f seconds\nMPI elapsed time = %.9f seconds\n"
            "MPI setup-inclusive time = %.9f seconds\n",
            phase_max[0], phase_max[1], phase_max[2], phase_max[3], phase_max[4],
            total, inclusive);
    fprintf(out, "Rows per rank: min=%d max=%d\n", rows_min, rows_max);
    fprintf(out, "Nonzeros per rank: min=%d max=%d average=%.6f\n", nnz_min, nnz_max,
            nnz_average);
    if (d->nnz > 0) {
        fprintf(out, "Nonzero imbalance ratio = %.6f\n", nnz_max / nnz_average);
    } else {
        fprintf(out, "Nonzero imbalance ratio = N/A (zero nonzeros)\n");
    }
    fprintf(out, "Rank-local computation: min=%.9f max=%.9f average=%.9f seconds\n",
            compute_min, phase_max[3], compute_sum / nd->world_size);
    fprintf(out, "Input reading = %.9f seconds (not in MPI elapsed time)\n", read_time);
    fprintf(out, "Output writing = %.9f seconds (not in MPI elapsed time)\n", write_time);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    if (argc != 4 && argc != 5) {
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank == 0) {
            fprintf(stderr, "Usage: %s A.csr X.dense W.dense [Y.dense]\n", argv[0]);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    const char *output_path = argc == 5 ? argv[4] : getenv("SCALE_OUTPUT");
    if (output_path == NULL || output_path[0] == '\0') {
        output_path = "Y.dense";
    }
    openblas_set_num_threads(1);

    /* Setup (communicators, shared window) is timed separately from the timed section. */
    double setup_time = 0.0;
    double t = MPI_Wtime();
    Node node = split_nodes();
    setup_time += MPI_Wtime() - t;
    const int is_root = node.world_rank == 0;

    /* Rank 0 reads the headers (not timed). */
    Inputs in = {0};
    Dims d = {0};
    double read_time = 0.0;
    if (is_root) {
        t = MPI_Wtime();
        d = read_headers(&in, argv);
        read_time += MPI_Wtime() - t;
    }
    MPI_Bcast(&d, (int)sizeof d, MPI_BYTE, 0, MPI_COMM_WORLD);
    const int use_xw_first = d.hidden <= d.features;
    const int width = use_xw_first ? d.hidden : d.features; /* columns of the dense input */

    t = MPI_Wtime();
    Dense dense = make_shared_dense(&d, &node);
    int *bounds = allocate((size_t)node.world_size + 1, sizeof(int));
    setup_time += MPI_Wtime() - t;

    /* Rank 0 holds all of A and writes X and W into its node's window (not timed). */
    Csr all = {0};
    if (is_root) {
        all.rows = d.n;
        all.row_ptr = allocate((size_t)d.n + 1, sizeof(int));
        all.col_idx = allocate((size_t)d.nnz, sizeof(int));
        all.values = allocate((size_t)d.nnz, sizeof(float));
        t = MPI_Wtime();
        read_bodies(&in, &d, &all, &dense);
        read_time += MPI_Wtime() - t;
    }
    node_sync(&node);
    MPI_Barrier(MPI_COMM_WORLD);

    /* ---- Timed section ---- */
    double phase[5] = {0};
    const double start = MPI_Wtime();
    t = start;

    /* 1. Rank 0 chooses the row blocks; every rank receives its own rows of A. */
    if (is_root) {
        partition_rows(&d, all.row_ptr, use_xw_first, node.world_size, bounds);
    }
    MPI_Bcast(bounds, node.world_size + 1, MPI_INT, 0, MPI_COMM_WORLD);
    Csr mine = scatter_rows(&all, bounds, &node);
    phase[0] = MPI_Wtime() - t;

    /* 2. A(XW) only: the root node computes XW, each rank doing a slice of rows. */
    t = MPI_Wtime();
    if (use_xw_first) {
        if (node.node_id == 0) {
            const int first = (int)((long long)d.n * node.node_rank / node.node_size);
            const int last = (int)((long long)d.n * (node.node_rank + 1) / node.node_size);
            dense_multiply(last - first, d.features, d.hidden,
                           dense.x + (size_t)first * d.features, dense.w,
                           dense.xw + (size_t)first * d.hidden);
        }
        node_sync(&node);
    }
    phase[1] = MPI_Wtime() - t;

    /* 3. Other nodes receive the dense input (XW, or X and W for (AX)W). */
    t = MPI_Wtime();
    if (node.nodes > 1) {
        broadcast_between_nodes(&node, use_xw_first ? dense.xw : dense.x,
                                (size_t)d.n * width * sizeof(float));
        if (!use_xw_first) {
            broadcast_between_nodes(&node, dense.w, (size_t)d.features * d.hidden * sizeof(float));
        }
        node_sync(&node);
    }
    phase[2] = MPI_Wtime() - t;

    /* 4. Each rank computes its own rows of Y into private memory. */
    t = MPI_Wtime();
    float *y_mine = allocate((size_t)mine.rows * d.hidden, sizeof(float));
    if (use_xw_first) {
        sparse_times_dense(&mine, dense.xw, d.hidden, y_mine);
    } else {
        float *ax = allocate((size_t)mine.rows * d.features, sizeof(float));
        sparse_times_dense(&mine, dense.x, d.features, ax);
        dense_multiply(mine.rows, d.features, d.hidden, ax, dense.w, y_mine);
        free(ax);
    }
    phase[3] = MPI_Wtime() - t;

    /* 5. MPI_Gatherv collects Y on rank 0. */
    t = MPI_Wtime();
    float *y_all = NULL;
    int *y_counts = allocate((size_t)node.world_size, sizeof(int));
    int *y_displs = allocate((size_t)node.world_size, sizeof(int));
    if (is_root) {
        y_all = allocate((size_t)d.n * d.hidden, sizeof(float));
        for (int w = 0; w < node.world_size; w++) {
            y_counts[w] = (bounds[w + 1] - bounds[w]) * d.hidden;
            y_displs[w] = bounds[w] * d.hidden;
        }
    }
    MPI_Gatherv(y_mine, mine.rows * d.hidden, MPI_FLOAT, y_all, y_counts, y_displs,
                MPI_FLOAT, 0, MPI_COMM_WORLD);
    phase[4] = MPI_Wtime() - t;
    const double elapsed = MPI_Wtime() - start;
    /* ---- End of timed section ---- */

    double phase_max[5], total, inclusive, compute_min, compute_sum;
    const double setup_and_elapsed = setup_time + elapsed;
    MPI_Reduce(phase, phase_max, 5, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&elapsed, &total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&setup_and_elapsed, &inclusive, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&phase[3], &compute_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&phase[3], &compute_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    if (is_root) {
        const double write_start = MPI_Wtime();
        write_dense(output_path, y_all, d.n, d.hidden);
        print_report(strcmp(output_path, "-") == 0 ? stderr : stdout, &d, &all, &node,
                     use_xw_first, bounds, phase_max, compute_min, compute_sum, total,
                     inclusive, read_time, MPI_Wtime() - write_start);
    }

    free(y_all);
    free(y_counts);
    free(y_displs);
    free(y_mine);
    free(mine.row_ptr);
    free(mine.col_idx);
    free(mine.values);
    free(all.row_ptr);
    free(all.col_idx);
    free(all.values);
    MPI_Win_unlock_all(node.win);
    MPI_Win_free(&node.win);
    MPI_Comm_free(&node.node);
    if (node.leaders != MPI_COMM_NULL) {
        MPI_Comm_free(&node.leaders);
    }
    free(bounds);
    MPI_Finalize();
    return EXIT_SUCCESS;
}
