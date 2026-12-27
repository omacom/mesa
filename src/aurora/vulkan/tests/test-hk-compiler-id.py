# Copyright 2026 Aurora Silicon
# SPDX-License-Identifier: MIT

"""Check dirty builds, Ninja dependencies and the runtime exclusions."""

from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hk_compiler_id


def check(root):
    for tree in hk_compiler_id.TREES:
        (root / tree).mkdir(parents=True, exist_ok=True)
    output = root / 'id.h'
    depfile = root / 'id.d'
    generated = root / 'builtin_types.h'
    generated.write_bytes(b'one')

    def identity(target='aarch64'):
        hk_compiler_id.generate(root, str(output), depfile, target, '--', generated)
        return output.read_bytes()

    base = identity()
    for name in ('queue', 'cmd_buffer', 'wsi', 'device_memory'):
        (root / f'src/aurora/vulkan/hk_{name}.c').write_bytes(b'runtime')
    assert identity() == base
    assert identity('arm') != base
    generated.write_bytes(b'two')
    assert identity() != base
    generated.write_bytes(b'one')

    for name in ('aurora/compiler/agx_compile.c', 'compiler/nir/nir_serialize.c',
                 'compiler/spirv/spirv_to_nir.c', 'aurora/vulkan/hk_shader.h',
                 'aurora/vulkan/hk_nir_lower_descriptors.c',
                 'aurora/vulkan/hk_descriptor_set_layout.c',
                 'aurora/vulkan/hk_cmd_draw.c', 'aurora/vulkan/hk_cmd_buffer.h',
                 'aurora/vulkan/hk_physical_device.c',
                 'aurora/vulkan/hk_ray_tracing_pipeline.c', 'util/blob.c',
                 'vulkan/runtime/vk_pipeline_cache.c', 'vulkan/runtime/vk_shader.c'):
        path = root / 'src' / name
        path.write_bytes(b'one')
        first = identity()
        assert first != base and str(path) in depfile.read_text(), name
        path.write_bytes(b'two')
        assert identity() != first, name
        path.unlink()
    assert identity() == base


with tempfile.TemporaryDirectory() as directory:
    check(Path(directory))
