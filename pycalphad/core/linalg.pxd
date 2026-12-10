cdef int lstsq(double *A, int M, int N, double* x, double rcond, bint equilibrate=*) noexcept nogil
cdef bint solve_positive_definite(double* A, int N, double* x, double* factor, double rcond) noexcept nogil
cpdef void lstsq_check_infeasible(double[:,::] A, double[::] b, double[::] out_x)
cdef void solve(double* A, int N, double* x, int* ipiv) noexcept nogil
cdef int num_negative_eigenvalues(double* factor, int* ipiv, int N) noexcept nogil
cdef void reflect_negative_curvature(double* matrix, int n, int m, double* lowest_direction,
                                     double* gradient) noexcept nogil
