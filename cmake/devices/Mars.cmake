include_guard(GLOBAL)

function(infiniccl_collect_mars_hints output)
    set(_hints)
    if(HPCC_PATH)
        list(APPEND _hints "${HPCC_PATH}")
    endif()
    if(DEFINED ENV{HPCC_PATH} AND NOT "$ENV{HPCC_PATH}" STREQUAL "")
        list(APPEND _hints "$ENV{HPCC_PATH}")
    endif()
    list(APPEND _hints /opt/hpcc)
    list(REMOVE_DUPLICATES _hints)
    set(${output} "${_hints}" PARENT_SCOPE)
endfunction()

function(infiniccl_detect_mars output)
    infiniccl_collect_mars_hints(_hints)
    find_program(_INFINICCL_MARS_SMI_PATH NAMES ht-smi
        HINTS ${_hints} PATH_SUFFIXES bin)
    if(_INFINICCL_MARS_SMI_PATH)
        execute_process(
            COMMAND "${_INFINICCL_MARS_SMI_PATH}" -L
            RESULT_VARIABLE _smi_result
            OUTPUT_QUIET ERROR_QUIET TIMEOUT 15)
        if(_smi_result STREQUAL "0")
            set(${output} TRUE PARENT_SCOPE)
        else()
            set(${output} FALSE PARENT_SCOPE)
        endif()
        return()
    endif()

    foreach(_root IN LISTS _hints)
        if(EXISTS "${_root}/include/hcr/hc_runtime.h" AND
           (EXISTS "${_root}/lib/libhcruntime.so" OR EXISTS "${_root}/lib64/libhcruntime.so"))
            set(${output} TRUE PARENT_SCOPE)
            return()
        endif()
    endforeach()
    set(${output} FALSE PARENT_SCOPE)
endfunction()

function(infiniccl_configure_mars)
    infiniccl_collect_mars_hints(_hints)
    find_path(_INFINICCL_MARS_INC NAMES hcr/hc_runtime.h
        HINTS ${_hints} PATH_SUFFIXES include NO_DEFAULT_PATH REQUIRED)
    find_library(_INFINICCL_MARS_RUNTIME_LIB NAMES hcruntime
        HINTS ${_hints} PATH_SUFFIXES lib lib64 NO_DEFAULT_PATH REQUIRED)

    set(_INFINICCL_MARS_INC "${_INFINICCL_MARS_INC}" PARENT_SCOPE)
    set(_INFINICCL_MARS_RUNTIME_LIB "${_INFINICCL_MARS_RUNTIME_LIB}" PARENT_SCOPE)
endfunction()
