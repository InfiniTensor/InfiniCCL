include_guard(GLOBAL)

function(_infiniccl_find_hccl_average prefix required hints include_output library_output)
    set(_include_var "${prefix}_ACLNN_INC")
    set(_library_var "${prefix}_OPAPI_LIB")
    set(_find_mode "")
    if(required)
        set(_find_mode REQUIRED)
    endif()

    find_path(${_include_var} NAMES aclnnop/aclnn_div.h
        HINTS ${hints} PATH_SUFFIXES include aarch64-linux/include x86_64-linux/include ${_find_mode})
    find_library(${_library_var} NAMES opapi
        HINTS ${hints} PATH_SUFFIXES lib64 aarch64-linux/lib64 x86_64-linux/lib64 ${_find_mode})

    set(${include_output} "${${_include_var}}" PARENT_SCOPE)
    set(${library_output} "${${_library_var}}" PARENT_SCOPE)
endfunction()

# HPCC and Ascend both ship `libhccl.so` with incompatible APIs.
function(_infiniccl_find_mars_hccl prefix required include_output library_output)
    infiniccl_collect_mars_hints(_hints)
    set(_find_mode "")
    if(required)
        set(_find_mode REQUIRED)
    endif()

    find_path(${prefix}_INC NAMES hccl.h
        HINTS ${_hints} PATH_SUFFIXES include NO_DEFAULT_PATH ${_find_mode})
    find_library(${prefix}_LIB NAMES hccl
        HINTS ${_hints} PATH_SUFFIXES lib lib64 NO_DEFAULT_PATH ${_find_mode})

    set(${include_output} "${${prefix}_INC}" PARENT_SCOPE)
    set(${library_output} "${${prefix}_LIB}" PARENT_SCOPE)
endfunction()

function(_infiniccl_configure_mars_hccl_capabilities include_dir library)
    set(_api_operations
        "AllToAll|hcclAllToAll(nullptr, nullptr, 0, hcclFloat32, nullptr, nullptr)"
        "Scatter|hcclScatter(nullptr, nullptr, 0, hcclFloat32, 0, nullptr, nullptr)"
        "Gather|hcclGather(nullptr, nullptr, 0, hcclFloat32, 0, nullptr, nullptr)"
    )
    infiniccl_configure_ccl_capabilities(
        PROVIDER hccl
        HEADER "hccl.h"
        OPS ${_api_operations}
        INCLUDES "${PROJECT_SOURCE_DIR}/src" "${include_dir}" "${_INFINICCL_MARS_INC}"
        LIBRARIES "${library}" "${_INFINICCL_MARS_RUNTIME_LIB}"
    )
endfunction()

function(_infiniccl_find_ascend_hccl prefix required include_output library_output aclnn_include_output opapi_library_output)
    infiniccl_collect_ascend_hints(_hints)
    set(_include_var "${prefix}_INC")
    set(_library_var "${prefix}_LIB")
    set(_aclnn_include "")
    set(_opapi_library "")

    if(required)
        find_path(${_include_var} NAMES hccl/hccl.h
            HINTS ${_hints} PATH_SUFFIXES include aarch64-linux/include x86_64-linux/include REQUIRED)
        find_library(${_library_var} NAMES hccl
            HINTS ${_hints} PATH_SUFFIXES lib64 aarch64-linux/lib64 x86_64-linux/lib64 REQUIRED)
        # AVG dependencies are required for configuration, not basic HCCL probing.
        _infiniccl_find_hccl_average(${prefix} TRUE "${_hints}"
            _aclnn_include _opapi_library)
    else()
        find_path(${_include_var} NAMES hccl/hccl.h
            HINTS ${_hints} PATH_SUFFIXES include aarch64-linux/include x86_64-linux/include)
        find_library(${_library_var} NAMES hccl
            HINTS ${_hints} PATH_SUFFIXES lib64 aarch64-linux/lib64 x86_64-linux/lib64)
    endif()

    set(${include_output} "${${_include_var}}" PARENT_SCOPE)
    set(${library_output} "${${_library_var}}" PARENT_SCOPE)
    set(${aclnn_include_output} "${_aclnn_include}" PARENT_SCOPE)
    set(${opapi_library_output} "${_opapi_library}" PARENT_SCOPE)
endfunction()

function(_infiniccl_configure_ascend_hccl_capabilities include_dir library)
    set(_api_operations
        "AllToAll|HcclAlltoAll(nullptr, 0, HCCL_DATA_TYPE_FP32, nullptr, 0, HCCL_DATA_TYPE_FP32, nullptr, nullptr)"
        "Scatter|HcclScatter(nullptr, nullptr, 0, HCCL_DATA_TYPE_FP32, 0, nullptr, nullptr)"
        "Gather|HcclGather(nullptr, nullptr, 0, HCCL_DATA_TYPE_FP32, 0, nullptr, nullptr)"
    )
    infiniccl_configure_ccl_capabilities(
        PROVIDER hccl
        HEADER "hccl/hccl.h"
        OPS ${_api_operations}
        INCLUDES "${PROJECT_SOURCE_DIR}/src" "${include_dir}" "${ASCEND_INC}"
        LIBRARIES "${library}" "${ASCENDCL_LIB}"
    )
endfunction()

function(_infiniccl_find_hccl prefix required include_output library_output aclnn_include_output opapi_library_output)
    set(_aclnn_include "")
    set(_opapi_library "")
    if(WITH_MARS AND WITH_ASCEND)
        message(FATAL_ERROR "Mars and Ascend require different `libhccl.so` implementations. Select one provider per build.")
    elseif(WITH_MARS)
        _infiniccl_find_mars_hccl(${prefix}_MARS ${required} _include _library)
    elseif(WITH_ASCEND)
        _infiniccl_find_ascend_hccl(${prefix} ${required}
            _include _library _aclnn_include _opapi_library)
    elseif(required)
        message(FATAL_ERROR "HCCL requires either `WITH_ASCEND` or `WITH_MARS`.")
    else()
        set(_include "")
        set(_library "")
    endif()

    set(${include_output} "${_include}" PARENT_SCOPE)
    set(${library_output} "${_library}" PARENT_SCOPE)
    set(${aclnn_include_output} "${_aclnn_include}" PARENT_SCOPE)
    set(${opapi_library_output} "${_opapi_library}" PARENT_SCOPE)
endfunction()

function(infiniccl_probe_hccl output)
    _infiniccl_find_hccl(_INFINICCL_AUTO_HCCL FALSE
        _include _library _aclnn_include _opapi_library)
    if(_include AND _library)
        set(${output} TRUE PARENT_SCOPE)
    else()
        set(${output} FALSE PARENT_SCOPE)
    endif()
endfunction()

function(infiniccl_configure_hccl include_output library_output)
    _infiniccl_find_hccl(_INFINICCL_HCCL TRUE
        _include _library _aclnn_include _opapi_library)

    if(WITH_MARS)
        _infiniccl_configure_mars_hccl_capabilities("${_include}" "${_library}")
    else()
        _infiniccl_configure_ascend_hccl_capabilities("${_include}" "${_library}")
    endif()

    set(HCCL_ACLNN_INC "${_aclnn_include}" PARENT_SCOPE)
    set(HCCL_OPAPI_LIB "${_opapi_library}" PARENT_SCOPE)
    set(${include_output} "${_include}" PARENT_SCOPE)
    set(${library_output} "${_library}" PARENT_SCOPE)
endfunction()
