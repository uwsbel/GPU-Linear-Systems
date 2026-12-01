/**
 * cuDSS Driver
 *
 * Author(s): Ganesh Arivoli
 * Email(s): arivoli@wisc.edu
 *
 * Usage: run_cudss <prefix>
 *
 * Solves one exported Newton system with cuDSS and prints the time of each phase and the errors.
 * <prefix> is the path prefix of the exported files, for example data/sample/panel_10x10/solve_4_0, which
 * reads <prefix>_Z.dat (matrix), <prefix>_rhs.dat (right-hand side), and <prefix>_Dv.dat and <prefix>_Dl.dat
 * (Chrono's solution, used for the relative error).
 */
#include <iostream>
#include <string>

#include "cudss_solver.h"
#include "utils.h"

int main(int argc, char *argv[])
{
    if (argc != 2)
    {
        std::cerr << "Usage: " << argv[0] << " <prefix>" << std::endl;
        return 1;
    }

    try
    {
        return runCudss<double>(problemFilesFromPrefix(argv[1]));
    }
    catch (const std::exception &error_message)
    {
        std::cerr << "Error: " << error_message.what() << std::endl;
        return 1;
    }
}
