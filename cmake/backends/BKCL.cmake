include_guard(GLOBAL)

function(infiniccl_probe_bkcl output)
    infiniccl_collect_kunlun_hints(_hints)
    find_path(_INFINICCL_AUTO_BKCL_INC NAMES xccl.h
        HINTS ${_hints} PATH_SUFFIXES xccl/include include)
    find_library(_INFINICCL_AUTO_BKCL_LIB NAMES bkcl
        HINTS ${_hints} PATH_SUFFIXES lib lib64)
    if(_INFINICCL_AUTO_BKCL_INC AND _INFINICCL_AUTO_BKCL_LIB)
        set(${output} TRUE PARENT_SCOPE)
    else()
        set(${output} FALSE PARENT_SCOPE)
    endif()
endfunction()

function(infiniccl_configure_bkcl include_output library_output)
    if(NOT WITH_KUNLUN)
        message(FATAL_ERROR "BKCL backend requires Kunlun XPU support. Please enable `WITH_KUNLUN`.")
    endif()

    infiniccl_collect_kunlun_hints(_hints)
    find_path(_INFINICCL_BKCL_INC NAMES xccl.h
        HINTS ${_hints} PATH_SUFFIXES xccl/include include REQUIRED)
    find_library(_INFINICCL_BKCL_LIB NAMES bkcl
        HINTS ${_hints} PATH_SUFFIXES lib lib64 REQUIRED)

    # Probe optional native operations against the selected SDK so a future
    # BKCL/xccl release that adds `xccl_gather`/`xccl_scatter` is picked up
    # without code changes (same mechanism as CNCL/HCCL/MCCL/NCCL).
    set(_api_operations
        "AllToAll|xccl_all_to_all(nullptr, nullptr, 0, nullptr, XCCL_FLOAT, nullptr)"
        "Scatter|xccl_scatter(nullptr, nullptr, nullptr, 0, XCCL_FLOAT, 0, nullptr)"
        "Gather|xccl_gather(nullptr, nullptr, 0, nullptr, XCCL_FLOAT, 0, nullptr)"
    )
    # The probes compile AND link against the SDK. `xccl.h` includes
    # `xpu/runtime.h`, so the probe needs the XRE include dir (`KUNLUN_INC`);
    # `libbkcl.so` links `libxpurt`, and GNU ld defaults to
    # `--no-allow-shlib-undefined` for probe executables, so the `libxpurt`
    # library must be on the probe link line — without it every probe fails
    # at link time and even the native `xccl_all_to_all` is wrongly recorded
    # unavailable. Reuse the REQUIRED hits from
    # `infiniccl_configure_kunlun()` (`KUNLUN_INC` / `KUNLUN_XPURT_LIB`).
    #
    # The `Gather`/`Scatter` spellings follow the XCCL argument convention
    # (`recvbuf` before `count`, as in `xccl_broadcast`/`xccl_reduce`;
    # `gather` follows `xccl_all_gather`). They are fail-closed: an SDK
    # without the symbols probes as unavailable and the grouped `Send`/`Recv`
    # fallback stays; if a future SDK ships a different signature, update
    # the spelling here.
    set(_INFINICCL_BKCL_PROBE_LIBS
        "${_INFINICCL_BKCL_LIB}" "${KUNLUN_XPURT_LIB}")

    infiniccl_configure_ccl_capabilities(
        PROVIDER bkcl
        HEADER "xccl.h"
        OPS ${_api_operations}
        INCLUDES "${_INFINICCL_BKCL_INC}" "${KUNLUN_INC}"
        LIBRARIES ${_INFINICCL_BKCL_PROBE_LIBS}
    )

    set(${include_output} "${_INFINICCL_BKCL_INC}" PARENT_SCOPE)
    set(${library_output} "${_INFINICCL_BKCL_LIB}" PARENT_SCOPE)
endfunction()
