add_subdirectory(Distributed)
if (NOT TRITON_BUILD_ASCEND)
    add_subdirectory(SIMT)
endif()
