/**
 * PARDISO Driver
 *
 * Author(s): Ganesh Arivoli
 * Email(s): arivoli@wisc.edu
 *
 * Usage: run_pardiso <prefix> [--threads <num_threads>]
 *
 * Solves one exported Newton system with oneMKL PARDISO and prints the time of each phase and the errors.
 * <prefix> is the path prefix of the exported files, for example data/sample/panel_10x10/solve_4_0, which
 * reads <prefix>_Z.dat (matrix), <prefix>_rhs.dat (right-hand side), and <prefix>_Dv.dat and <prefix>_Dl.dat
 * (Chrono's solution, used for the relative error). --threads sets the number of PARDISO threads
 * (default: the oneMKL default).
 */
#include <iostream>
#include <string>

#include "pardiso_solver.h"
#include "utils.h"

int main(int argc, char *argv[])
{
    const bool with_threads = argc == 4 && std::string(argv[2]) == "--threads";
    if (argc != 2 && !with_threads)
    {
        std::cerr << "Usage: " << argv[0] << " <prefix> [--threads <num_threads>]" << std::endl;
        return 1;
    }

    PardisoRunOptions options{0};
    if (with_threads && !tryParsePositiveInt(argv[3], options.num_threads))
    {
        std::cerr << "Error: --threads expects a positive integer" << std::endl;
        return 1;
    }

    try
    {
        return runPardiso<double>(problemFilesFromPrefix(argv[1]), options);
    }
    catch (const std::exception &error_message)
    {
        std::cerr << "Error: " << error_message.what() << std::endl;
        return 1;
    }
}
