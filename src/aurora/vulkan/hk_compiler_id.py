# Copyright 2026 Aurora Silicon
# SPDX-License-Identifier: MIT

"""Generate the Borealis shader cache compatibility ID, including dirty builds."""

import hashlib
import os
from pathlib import Path
import sys


# Keep new driver sources in the hash by default. In particular hk_cmd_draw.c
# persists prologs/epilogs, and hk_ray_tracing_pipeline.c writes pipeline
# binaries. Exclusions apply only to implementations, never shared headers.
RUNTIME_ONLY = {
    'hk_cmd_buffer.c', 'hk_device_memory.c', 'hk_queue.c', 'hk_wsi.c',
}

# Include shared serializers (NIR, Vulkan pipeline/shader objects, util blobs),
# compiler helpers, hardware descriptions and the headers defining their ABI.
TREES = (
    'src/aurora/clc', 'src/aurora/compiler', 'src/aurora/genxml', 'src/aurora/isa',
    'src/aurora/layout', 'src/aurora/lib', 'src/aurora/libagx',
    'src/aurora/vulkan', 'src/compiler/nir', 'src/compiler/spirv',
    'src/compiler/clc', 'src/compiler/libcl', 'src/c11',
    'src/poly', 'src/vulkan/runtime', 'src/vulkan/util', 'src/util',
    'src/gallium/include', 'include',
)


def sources(root, dependencies):
    def fail(error):
        raise error

    for tree in TREES:
        for directory, dirs, files in os.walk(root / tree, onerror=fail):
            dirs[:] = [d for d in dirs if d not in ('test', 'tests', '__pycache__')]
            # Watch directories too, so additions and renames trigger Ninja.
            dependencies.append(directory)
            for name in files:
                if name.startswith(('test-', 'test_')):
                    continue
                if Path(directory) == root / 'src/aurora/vulkan' and name in RUNTIME_ONLY:
                    continue
                path = Path(directory) / name
                if name == 'meson.build' or path.suffix in (
                        '.c', '.cpp', '.h', '.hpp', '.inc', '.cl', '.py',
                        '.xml', '.json', '.yaml', '.csv', '.txt'):
                    dependencies.append(str(path))
                    yield path.relative_to(root)


def generate(root, output, depfile, *args):
    digest = hashlib.sha256()
    dependencies = []

    def add(data):
        digest.update(len(data).to_bytes(8, 'little'))
        digest.update(data)

    # Use relative names, independent of the Git revision and ELF metadata.
    # Generated files also capture external shader tool output.
    split = args.index('--')
    for arg in args[:split]:
        add(arg.encode())
    for name in args[split + 1:]:
        add(Path(name).name.encode())
        add(Path(name).read_bytes())
    for path in sorted(sources(root, dependencies)):
        add(path.as_posix().encode())
        add((root / path).read_bytes())

    escaped = [p.replace('$', '$$').replace(' ', '\\ ').replace('#', '\\#')
               for p in dependencies]
    Path(depfile).write_text(output + ': ' + ' '.join(escaped) + '\n')
    values = ', '.join(f'0x{b:02x}' for b in digest.digest())
    header = f'static const uint8_t hk_compiler_id[32] = {{ {values} }};\n'
    path = Path(output)
    if not path.exists() or path.read_text() != header:
        path.write_text(header)


if __name__ == '__main__':
    generate(Path(__file__).resolve().parents[3], *sys.argv[1:])
