import os
import re
import sys

# =================================================================
# CONFIGURATION
# =================================================================

# The standardized warning header for generated files.
AUTOGEN_HEADER = """/*
 * -----------------------------------------------------------------
 * AUTO-GENERATED FILE — DO NOT EDIT.
 * -----------------------------------------------------------------
 * This file is generated during the build process.
 * Any changes made here may be overwritten during the build or code
 * generation process.
 * -----------------------------------------------------------------
 */
"""

# Hardware traits to look for in device directories.
DEVICE_TRAIT_FILES = {
    "caster_": ["h", "cuh"],
    "device_": ["h"],
    "runtime_": ["h", "cuh"],
    "data_type_": ["h", "cuh"],
}

# Map logical backend names (from CMake) to their internal implementation paths.
BACKEND_IMPL_PATH_MAP = {
    "ompi": ["backends/mpi/ompi/impl"],
    "mpich": ["backends/mpi/ompi/impl"],
    "nccl": ["backends/ccl/nccl/impl"],
    "mccl": ["backends/ccl/mccl/impl"],
    "cncl": ["backends/ccl/cncl/impl"],
    "hccl": ["backends/ccl/hccl/impl"],
    "bkcl": ["backends/ccl/bkcl/impl"],
}

BACKEND_COMMON_HEADERS = {
    "nccl": ["backends/ccl/nccl/type_map.h"],
    "mccl": ["backends/ccl/mccl/type_map.h"],
    "cncl": ["backends/ccl/cncl/type_map.h"],
    "bkcl": ["backends/ccl/bkcl/type_map.h", "backends/ccl/bkcl/visibility.h"],
}

CCL_PROVIDER_BACKENDS = {
    "nccl": "backends/ccl/nccl",
    "mccl": "backends/ccl/mccl",
    "cncl": "backends/ccl/cncl",
    "hccl": "backends/ccl/hccl",
    "bkcl": "backends/ccl/bkcl",
}

# =================================================================
# LOGIC
# =================================================================


def snake_to_camel(name):
    """Converts `infiniccl_all_reduce` or `infinicclAllReduce` to `AllReduce`."""
    clean_name = re.sub(r"^infiniccl", "", name)
    if "_" in clean_name:
        return "".join(x.capitalize() for x in clean_name.split("_"))
    return clean_name[0].upper() + clean_name[1:]


def parse_signatures(header_paths):
    """Extracts function metadata from the public C headers.

    The caller supplies the explicit public declaration headers.
    Later declarations of an already-seen name are ignored,
    so header ordering does not matter.
    """
    signatures = []
    seen_names = set()
    regex = r"((?:const\s+)?[\w:]+(?:\s*\*)?)\s*(infiniccl\w+)\s*\((.*?)\);"

    for header_path in header_paths:
        if not os.path.exists(header_path):
            continue

        with open(header_path, "r") as f:
            content = f.read()
            for m in re.finditer(regex, content, re.DOTALL):
                ret_type, func_name, params_raw = (
                    m.group(1).strip(),
                    m.group(2),
                    m.group(3).strip(),
                )
                if func_name in seen_names:
                    continue
                seen_names.add(func_name)

                param_names = []
                if params_raw and params_raw != "void":
                    for p in params_raw.split(","):
                        # Extract the variable name (last word before comma/bracket).
                        param_names.append(p.strip().split()[-1].replace("*", ""))

                signatures.append(
                    {
                        "ret": ret_type,
                        "name": func_name,
                        "params": params_raw,
                        "args": ", ".join(param_names),
                        "key": snake_to_camel(func_name),
                    }
                )
    return signatures


def generate(project_root, output_dir, devices, backends):
    src_dir = os.path.join(project_root, "src")
    base_dir = os.path.join(src_dir, "base")
    public_header_dir = os.path.join(project_root, "include")
    direct_dir = os.path.join(base_dir, "direct")

    # Public headers declaring the exported C ABI. Keep this list explicit:
    # `data_type.h` and `return_status.h` define public types, while
    # `comm.h` and `version.h` declare the functions to bridge.
    header_paths = [
        os.path.join(public_header_dir, name)
        for name in ("comm.h", "version.h")
        if os.path.exists(os.path.join(public_header_dir, name))
    ]

    # Direct operations are executed at the operation layer itself. They never join
    # backend implementation discovery and always get a bridge wrapper.
    direct_ops = set()
    direct_includes = []
    if os.path.exists(direct_dir):
        for name in sorted(os.listdir(direct_dir)):
            if not name.endswith(".h"):
                continue
            direct_ops.add(name[:-2])
            direct_includes.append(os.path.join("base", "direct", name))

    # Get the list of all operations defined in the base directory.
    ops_in_base = (
        [f[:-2] for f in os.listdir(base_dir) if f.endswith(".h")]
        if os.path.exists(base_dir)
        else []
    )
    sigs = parse_signatures(header_paths)

    # 1. Generate `backend_manifest.h`.
    implemented_ops = set()
    manifest_lines = [
        AUTOGEN_HEADER,
        "#ifndef INFINI_CCL_BACKEND_MANIFEST_H_",
        "#define INFINI_CCL_BACKEND_MANIFEST_H_",
    ]

    found_devices = []

    if direct_includes:
        manifest_lines.append("\n// --- DIRECT OPERATIONS ---")
        manifest_lines.extend(f'#include "{path}"' for path in direct_includes)

    # Process Active Devices
    for dev in devices:
        if not dev:
            continue

        device_included = False
        manifest_lines.append(f"\n// --- DEVICE: {dev.upper()} ---")

        for trait, extensions in DEVICE_TRAIT_FILES.items():
            for ext in extensions:
                rel_path = f"devices/{dev}/{trait}.{ext}"

                if os.path.exists(os.path.join(src_dir, rel_path)):
                    manifest_lines.append(f'#include "{rel_path}"')
                    device_included = True
                    break

        if device_included:
            found_devices.append(f"Device::Type::k{dev.capitalize()}")

    # Process Active Backends
    for bb in backends:
        if not bb or bb not in BACKEND_IMPL_PATH_MAP:
            continue

        manifest_lines.append(f"\n// --- BACKEND: {bb.upper()} ---")

        provider_root = CCL_PROVIDER_BACKENDS.get(bb)
        if provider_root:
            for dev in devices:
                provider_dir = dev
                provider_path = f"{provider_root}/{provider_dir}/api.h"
                if os.path.exists(os.path.join(src_dir, provider_path)):
                    manifest_lines.append(f'#include "{provider_path}"')
                    type_map = f"{provider_root}/{provider_dir}/type_map.h"
                    if os.path.exists(os.path.join(src_dir, type_map)):
                        manifest_lines.append(f'#include "{type_map}"')

        for rel_path in BACKEND_COMMON_HEADERS.get(bb, []):
            if os.path.exists(os.path.join(src_dir, rel_path)):
                manifest_lines.append(f'#include "{rel_path}"')

        for impl_subpath in BACKEND_IMPL_PATH_MAP[bb]:
            if not os.path.exists(os.path.join(src_dir, impl_subpath)):
                continue

            for op in ops_in_base:
                rel_path = f"{impl_subpath}/{op}.h"
                if os.path.exists(os.path.join(src_dir, rel_path)):
                    manifest_lines.append(f'#include "{rel_path}"')
                    implemented_ops.add(op)

    # Add the Type Alias `EnabledDevices`
    manifest_lines.append("\nnamespace infini::ccl {\n")
    if found_devices:
        dev_list_str = ", ".join(found_devices)
        manifest_lines.append(f"using EnabledDevices = List<{dev_list_str}>;")
    else:
        manifest_lines.append("using EnabledDevices = List<>;")
    manifest_lines.append("\n} // namespace infini::ccl")

    manifest_lines.append("\n#endif // INFINI_CCL_BACKEND_MANIFEST_H_\n")

    with open(os.path.join(output_dir, "backend_manifest.h"), "w") as f:
        f.write("\n".join(manifest_lines))

    # 2. Generate `comm_bridge.cc`.
    bridge_lines = [
        AUTOGEN_HEADER,
        '#include "backend_manifest.h"',
        '#include "comm.h"',
        '#include "comm_impl.h"',
        '#include "data_type_impl.h"',
        '#include "operation.h"',
        "\nnamespace infini::ccl {",
        '\nextern "C" {',
    ]

    for s in sigs:
        # Both rank initialization signatures use the same backend capability.
        key = s["key"]
        op_filename = re.sub(
            r"^infiniccl_", "", re.sub(r"(?<!^)(?=[A-Z])", "_", s["name"])
        ).lower()

        if key == "CommInitRankWithProcessSize":
            key = "CommInitRank"
            op_filename = "comm_init_rank"

        # Direct operations are always available; backend-dispatched
        # operations require a matching backend implementation in this
        # build configuration.
        is_direct = op_filename in direct_ops or s["key"].lower() in direct_ops
        wrapper = "DirectOperation" if is_direct else "Operation"
        if (
            op_filename in direct_ops
            or s["key"].lower() in direct_ops
            or op_filename in implemented_ops
            or s["key"].lower() in implemented_ops
        ):
            params_list = s["params"].split(",")
            args_with_casts = []
            for p in params_list:
                p = p.strip()
                if not p or p == "void":
                    continue
                parts = p.split()
                arg_type = parts[0]
                arg_name = parts[-1].replace("*", "")

                # Apply `static_cast` for specialized `Infini` types.
                if arg_type == "infinicclDataType_t":
                    args_with_casts.append(f"static_cast<DataType>({arg_name})")
                elif arg_type == "infinicclRedOp_t":
                    args_with_casts.append(f"static_cast<ReductionOpType>({arg_name})")
                else:
                    args_with_casts.append(arg_name)

            casted_args_str = ", ".join(args_with_casts)
            call = f"{wrapper}<{key}>::Call({casted_args_str})"
            if s["ret"] == "void":
                body = f"    {call};"
            else:
                body = f"    return static_cast<{s['ret']}>({call});"
        else:
            if s["ret"] != "infinicclResult_t":
                raise ValueError(
                    f"Cannot generate unsupported API {s['name']} "
                    f"with return type {s['ret']}"
                )
            body = f"    return static_cast<{s['ret']}>(ReturnStatus::kNotSupported);"

        bridge_lines.append(f"\n{s['ret']} {s['name']}({s['params']}) {{\n{body}\n}}")

    bridge_lines.append('\n} // extern "C"')
    bridge_lines.append("} // namespace infini::ccl\n")

    with open(os.path.join(output_dir, "comm_bridge.cc"), "w") as f:
        f.write("\n".join(bridge_lines))


if __name__ == "__main__":
    # Path/List arguments passed from CMake.
    root = sys.argv[1]
    out = sys.argv[2]
    devs = sys.argv[3].split(";") if len(sys.argv) > 3 else []
    backs = sys.argv[4].split(";") if len(sys.argv) > 4 else []

    generate(root, out, devs, backs)
