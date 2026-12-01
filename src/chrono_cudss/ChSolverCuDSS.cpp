#include "chrono_cudss/ChSolverCuDSS.h"

#include <iostream>
#include <string>

    static bool cudss_check(cudssStatus_t s, cudssStatus_t& last_status) {
        if (s != CUDSS_STATUS_SUCCESS) {
            last_status = s;
            return false;
        }
        return true;
    }


namespace chrono {

struct CuDSSTimer {
    cudaEvent_t start, stop;
    bool active;
    std::string name;
    CuDSSTimer(bool verbose, const std::string& phase_name) : active(verbose), name(phase_name) {
        if (active) {
            cudaEventCreate(&start);
            cudaEventCreate(&stop);
            std::cout << "  CuDSS " << name << " Phase... " << std::flush;
            cudaEventRecord(start);
        }
    }
    ~CuDSSTimer() {
        if (active) {
            cudaEventRecord(stop);
            cudaEventSynchronize(stop);
            float ms = 0;
            cudaEventElapsedTime(&ms, start, stop);
            std::cout << "Done in " << ms << " ms." << std::endl;
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
        }
    }
};
    
// ChSolverCuDSS
ChSolverCuDSS::ChSolverCuDSS(int device_id) : m_device(device_id) {
    cudaSetDevice(m_device);
    cudssCreate(&m_handle);
    cudssConfigCreate(&m_config);

    // Solver settings used in the paper: no matching, pivot perturbation threshold 1e-8,
    // no iterative refinement (the cuDSS default, set here explicitly)
    cudssMatchingAlg_t matching_alg = CUDSS_MATCHING_ALG_NONE;
    double pivot_epsilon = 1e-8;
    int ir_steps = 0;
    if (!cudss_check(cudssConfigSet(m_config, CUDSS_CONFIG_MATCHING_ALG, &matching_alg, sizeof(matching_alg)), m_last_status) ||
        !cudss_check(cudssConfigSet(m_config, CUDSS_CONFIG_PIVOT_EPSILON, &pivot_epsilon, sizeof(pivot_epsilon)), m_last_status) ||
        !cudss_check(cudssConfigSet(m_config, CUDSS_CONFIG_IR_N_STEPS, &ir_steps, sizeof(ir_steps)), m_last_status))
        PrintErrorMessage();

    cudssDataCreate(m_handle, &m_data);
}

ChSolverCuDSS::~ChSolverCuDSS() {
    if (m_mat_b) cudssMatrixDestroy(m_mat_b);
    if (m_mat_x) cudssMatrixDestroy(m_mat_x);
    if (m_mat_A) cudssMatrixDestroy(m_mat_A);

    cudaFree(d_b);
    cudaFree(d_x);
    cudaFree(d_values);
    cudaFree(d_col_ind);
    cudaFree(d_row_ptr);

    cudssDataDestroy(m_handle, m_data);
    cudssConfigDestroy(m_config);
    cudssDestroy(m_handle);
}


bool ChSolverCuDSS::FactorizeMatrix(bool analyze) {
    cudaSetDevice(m_device);

    const int n   = (int)m_mat.rows();
    const int nnz = (int)m_mat.nonZeros();

    const bool realloc = (n != m_n || nnz != m_nnz);
    if (realloc) {
        cudaFree(d_row_ptr); cudaFree(d_col_ind); cudaFree(d_values);
        cudaFree(d_x);       cudaFree(d_b);

        if (m_mat_x) { cudssMatrixDestroy(m_mat_x); m_mat_x = nullptr; }
        if (m_mat_b) { cudssMatrixDestroy(m_mat_b); m_mat_b = nullptr; }

        cudaMalloc((void**)&d_row_ptr, (n + 1) * sizeof(int));
        cudaMalloc((void**)&d_col_ind, nnz     * sizeof(int));
        cudaMalloc((void**)&d_values,  nnz     * sizeof(double));
        cudaMalloc((void**)&d_x,       n       * sizeof(double));
        cudaMalloc((void**)&d_b,       n       * sizeof(double));

        m_n   = n;
        m_nnz = nnz;
    }

    {
        // Host-to-device copy of the matrix: values always, index arrays only with a new analysis
        CuDSSTimer timer(this->verbose, "CopyMatrixH2D");
        cudaMemcpy(d_values,  m_mat.valuePtr(),      nnz     * sizeof(double), cudaMemcpyHostToDevice);
        if (analyze || realloc) {
            cudaMemcpy(d_row_ptr, m_mat.outerIndexPtr(), (n + 1) * sizeof(int),    cudaMemcpyHostToDevice);
            cudaMemcpy(d_col_ind, m_mat.innerIndexPtr(), nnz     * sizeof(int),    cudaMemcpyHostToDevice);
        }
    }

    if (analyze || realloc) {
        if (m_mat_A) { cudssMatrixDestroy(m_mat_A); m_mat_A = nullptr; }

        if (!cudss_check(cudssMatrixCreateCsr(
                &m_mat_A, (int64_t)n, (int64_t)n, (int64_t)nnz,
                d_row_ptr, nullptr, d_col_ind, d_values,
                CUDSS_R_32I, CUDSS_R_32I, CUDSS_R_64F,
                CUDSS_MTYPE_GENERAL, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO), m_last_status)) return false;

        {
            CuDSSTimer timer(this->verbose, "Analysis");
            if (!cudss_check(cudssExecute(m_handle, CUDSS_PHASE_ANALYSIS,
                    m_config, m_data, m_mat_A, nullptr, nullptr),m_last_status)) return false;
        }

        {
            CuDSSTimer timer(this->verbose, "Factorization");
            if (!cudss_check(cudssExecute(m_handle, CUDSS_PHASE_FACTORIZATION,
                    m_config, m_data, m_mat_A, nullptr, nullptr),m_last_status)) return false;
        }
    } else {
        {
            CuDSSTimer timer(this->verbose, "Refactorization");
            if (!cudss_check(cudssExecute(m_handle, CUDSS_PHASE_REFACTORIZATION,
                    m_config, m_data, m_mat_A, nullptr, nullptr),m_last_status)) return false;
        }
    }

    return true;
}

bool ChSolverCuDSS::SolveSystem() {
    cudaSetDevice(m_device);

    const int n = m_n;
    {
        CuDSSTimer timer(this->verbose, "CopyRhsH2D");
        cudaMemcpy(d_b, m_rhs.data(), n * sizeof(double), cudaMemcpyHostToDevice);
    }

    // Dense vector descriptors are created once and recreated only after a reallocation (see FactorizeMatrix)
    if (!m_mat_x)
        if (!cudss_check(cudssMatrixCreateDn(&m_mat_x, n, 1, n, d_x, CUDSS_R_64F, CUDSS_LAYOUT_COL_MAJOR), m_last_status)) return false;
    if (!m_mat_b)
        if (!cudss_check(cudssMatrixCreateDn(&m_mat_b, n, 1, n, d_b, CUDSS_R_64F, CUDSS_LAYOUT_COL_MAJOR), m_last_status)) return false;

    {
        CuDSSTimer timer(this->verbose, "Solve");
        if (!cudss_check(cudssExecute(m_handle, CUDSS_PHASE_SOLVE,
                                      m_config, m_data, m_mat_A, m_mat_x, m_mat_b),m_last_status)) return false;
    }

    // Copy solution
    {
        CuDSSTimer timer(this->verbose, "CopySolD2H");
        cudaMemcpy(m_sol.data(), d_x, n * sizeof(double), cudaMemcpyDeviceToHost);
    }

    return true;
}

void ChSolverCuDSS::PrintErrorMessage() {
    std::cout << "ChSolverCuDSS: cuDSS error status " << (int)m_last_status << std::endl;
}

}