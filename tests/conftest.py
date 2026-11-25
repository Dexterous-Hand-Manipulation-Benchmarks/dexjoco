import os

# One BLAS thread per process: measured 1.8-2.5x faster steps than the default thread count.
SINGLE_THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for _name in SINGLE_THREAD_ENV:
    os.environ[_name] = "1"
