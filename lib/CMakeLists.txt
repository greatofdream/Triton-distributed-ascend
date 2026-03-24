if (NOT TRITON_BUILD_ASCEND)
    add_subdirectory(Conversion)
endif()
add_subdirectory(Dialect)
