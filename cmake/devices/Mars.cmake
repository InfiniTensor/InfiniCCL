include_guard(GLOBAL)

set(HPCC_PATH "$ENV{HPCC_PATH}" CACHE PATH "Mars HPCC SDK root")
if(NOT HPCC_PATH)
    set(HPCC_PATH "/opt/hpcc")
endif()

function(infiniccl_detect_mars output)
    if(EXISTS "${HPCC_PATH}/include/hcr/hc_runtime.h" AND EXISTS "${HPCC_PATH}/lib/libhcruntime.so")
        set(${output} TRUE PARENT_SCOPE)
    else()
        set(${output} FALSE PARENT_SCOPE)
    endif()
endfunction()

function(infiniccl_configure_mars)
    find_path(_INFINICCL_MARS_INC hcr/hc_runtime.h PATHS "${HPCC_PATH}/include" NO_DEFAULT_PATH REQUIRED)
    find_library(_INFINICCL_MARS_RUNTIME_LIB hcruntime PATHS "${HPCC_PATH}/lib" NO_DEFAULT_PATH REQUIRED)
endfunction()
