option(CH_ENABLE_MODULE_CUDSS "Enable the Chrono cuDSS module" OFF)

if(NOT CH_ENABLE_MODULE_CUDSS)
    return()
endif()

message(STATUS "\n==== Chrono cuDSS module ====\n")

find_package(CUDAToolkit REQUIRED)
find_package(cudss 1.0 REQUIRED)  # NVIDIA cuDSS 1.0 or newer; set cudss_DIR if it is not found

message(STATUS "cuDSS version: ${cudss_VERSION}")

set(Chrono_CuDSS_HEADERS
    ChApiCuDSS.h
    ChSolverCuDSS.h
)

set(Chrono_CuDSS_SOURCES
    ChSolverCuDSS.cpp
)

source_group("" FILES ${Chrono_CuDSS_HEADERS} ${Chrono_CuDSS_SOURCES})

# Add the Chrono_cudss library
add_library(Chrono_cudss
    ${Chrono_CuDSS_SOURCES}
    ${Chrono_CuDSS_HEADERS}
)
add_library(Chrono::cudss ALIAS Chrono_cudss)

set_target_properties(Chrono_cudss PROPERTIES DEBUG_POSTFIX ${CH_DEBUG_POSTFIX})

if(CH_WHOLE_PROG_OPT)
    set_target_properties(Chrono_cudss PROPERTIES COMPILE_FLAGS "/GL")
    set_target_properties(Chrono_cudss PROPERTIES LINK_FLAGS    "/LTCG")
endif()

if(CH_STATIC)
    set_target_properties(Chrono_cudss PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

if(MSVC)
    set_target_properties(Chrono_cudss PROPERTIES MSVC_RUNTIME_LIBRARY ${CH_MSVC_RUNTIME_LIBRARY})
endif()

target_link_libraries(Chrono_cudss
    Chrono_core
    cudss
    CUDA::cudart
)

target_compile_definitions(Chrono_cudss PRIVATE "CH_API_COMPILE_CUDSS")

# Install
install(TARGETS Chrono_cudss
    EXPORT   ChronoTargets
    RUNTIME  DESTINATION bin
    LIBRARY  DESTINATION lib
    ARCHIVE  DESTINATION lib
    INCLUDES DESTINATION include/chrono_cudss
)

install(FILES ${Chrono_CuDSS_HEADERS}
    DESTINATION include/chrono_cudss
)