#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Host-side tests for the siliconforest tools that run without a GPU."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DRM_UAPI = REPO / 'include' / 'drm-uapi'
ABI_CHECK = HERE / 'check-kernel-abi.py'


def run(*args, **kwargs):
    env = dict(os.environ)
    env.update(kwargs.pop('env', {}))
    return subprocess.run([sys.executable, *map(str, args)],
                          capture_output=True, text=True, env=env, **kwargs)


def abi_dicts():
    """Pull the probe field dicts out of check-kernel-abi.py itself so the
    fixture always matches the gate it feeds."""
    import ast
    common = {}
    result = {}
    for node in ast.parse(ABI_CHECK.read_text()).body:
        if not isinstance(node, ast.Assign):
            continue
        name = node.targets[0].id
        if name == 'common':
            common = ast.literal_eval(node.value)
        elif name in ('mesa', 'native'):
            extras = {kw.arg: ast.literal_eval(kw.value)
                      for kw in node.value.keywords}
            result[name] = {**common, **extras}
    return result['mesa'], result['native']


def mesa_values(tmp: Path, fields):
    """Compile the same probe the gate emits, against the real header."""
    lines = [f'printf("{k} %llu\\n", (unsigned long long)({expr}));'
             for k, expr in fields.items()]
    source = tmp / 'probe.c'
    source.write_text('#define __user\n#include <stddef.h>\n#include <stdio.h>\n'
                      '#include "drm-uapi/asahi_drm.h"\nint main(void) {\n'
                      + '\n'.join(lines) + '\nreturn 0; }\n')
    binary = tmp / 'probe'
    subprocess.run(['cc', '-std=c11', '-Werror', '-I' + str(REPO / 'include'),
                    str(source), '-o', str(binary)], check=True)
    return {k: int(v) for k, v in
            (line.split() for line in subprocess.check_output([binary]).decode().splitlines())}


def make_kernel(root: Path, fields, values, drift=None, header='asahi_drm.h'):
    """Emit a minimal kernel uapi header where every probed symbol yields the
    given value: macros become literals, struct sizes become padding, and
    offsetof'd members become char arrays at the right byte position."""
    structs = {}
    macros = {}
    drift = drift or {}
    for key, expr in fields.items():
        value = values[key] + drift.get(key, 0)
        m = re.fullmatch(r'sizeof\(struct (\w+)\)', expr)
        if m:
            structs.setdefault(m.group(1), {})['size'] = value
            continue
        m = re.fullmatch(r'offsetof\(struct (\w+), (\w+)\)', expr)
        if m:
            structs.setdefault(m.group(1), {}).setdefault('fields', {})[m.group(2)] = value
        else:
            macros[expr] = value
    body = []
    for name, fields_ in sorted(structs.items()):
        members, cursor = [], 0
        for member, offset in sorted(fields_.get('fields', {}).items(),
                                     key=lambda item: item[1]):
            assert offset >= cursor
            if offset > cursor:
                members.append(f'char pad_{cursor}[{offset - cursor}];')
            members.append(f'char {member}[8];')
            cursor = offset + 8
        if fields_['size'] > cursor:
            members.append(f'char tail[{fields_["size"] - cursor}];')
        body.append(f'struct __attribute__((packed)) {name} {{'
                    + ' '.join(members) + '};')
    for symbol, value in sorted(macros.items()):
        body.append(f'#define {symbol} {value}')
    include = root / 'include' / 'uapi' / 'drm'
    include.mkdir(parents=True, exist_ok=True)
    (include / header).write_text('\n'.join(body) + '\n')
    return root


def stub_ninja(tmp: Path):
    """A ninja that records its argv instead of building."""
    log = tmp / 'ninja.argv'
    ninja = tmp / 'bin' / 'ninja'
    ninja.parent.mkdir(exist_ok=True)
    ninja.write_text(f'#!/bin/sh\nprintf \'%s\\n\' "$@" > "{log}"\n')
    ninja.chmod(0o755)
    return log


class KernelAbiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesa_fields, cls.native_fields = abi_dicts()
        cls._tmp = tempfile.TemporaryDirectory()
        cls.values = mesa_values(Path(cls._tmp.name), cls.mesa_fields)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def make_tree(self, td, **kwargs):
        return make_kernel(Path(td) / 'kernel', self.native_fields,
                           self.values, **kwargs)

    def test_matching_header_reports_no_differences(self):
        with tempfile.TemporaryDirectory() as td:
            result = run(ABI_CHECK, self.make_tree(td))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertTrue(report['matched'])
        self.assertEqual(report['kernel_header'], 'asahi_drm.h')
        self.assertEqual(report['differences'], {})
        self.assertIn('vm_ioctl', report['values'])

    def test_one_drifted_feature_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            result = run(ABI_CHECK, self.make_tree(
                td, drift={'per_command_syncs': 1 << 10}))
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(result.stdout)
        self.assertFalse(report['matched'])
        self.assertEqual(set(report['differences']), {'per_command_syncs'})

    def test_header_flag_selects_the_m3_contract(self):
        with tempfile.TemporaryDirectory() as td:
            kernel = self.make_tree(td, header='asahi_m3_drm.h')
            result = run(ABI_CHECK, kernel, '--header', 'asahi_m3_drm.h')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['kernel_header'], 'asahi_m3_drm.h')

    def test_m3_only_tree_selects_it_without_the_flag(self):
        with tempfile.TemporaryDirectory() as td:
            kernel = self.make_tree(td, header='asahi_m3_drm.h')
            result = run(ABI_CHECK, kernel)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['kernel_header'], 'asahi_m3_drm.h')


class BuildTargetsTests(unittest.TestCase):
    REQUIRED = {'vulkan_asahi', 'asahi_noop_drm_shim', 'GL', 'EGL', 'gbm'}

    def meson_info(self, build: Path, required=True):
        info = build / 'meson-info'
        info.mkdir(parents=True)
        (info / 'intro-tests.json').write_text(json.dumps([
            {'suite': ['asahi'], 'depends': ['dep@exe'],
             'cmd': [str(build / 'tests' / 'asahi-unit')]},
            {'suite': ['freedreno'], 'depends': [],
             'cmd': ['/usr/bin/not-under-build']},
        ]))
        targets = [
            {'name': 'dep-target', 'id': 'dep@exe',
             'filename': [str(build / 'deps' / 'dep-target')]},
            {'name': 'gallium-g15', 'id': 'g@exe',
             'filename': [str(build / 'lib' / 'gallium-g15.so')]},
            {'name': 'asahi_icd.g15.json', 'id': 'icd@json',
             'filename': [str(build / 'share' / 'asahi_icd.g15.json')]},
        ]
        for name in sorted(self.REQUIRED):
            targets.append({'name': name, 'id': name,
                            'filename': [str(build / 'out' / name)]})
        if not required:
            targets = targets[:-1]
        (info / 'intro-targets.json').write_text(json.dumps(targets))

    def test_only_asahi_outputs_reach_ninja(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            build = tmp / 'build'
            self.meson_info(build)
            log = stub_ninja(tmp)
            env = {'PATH': f"{tmp / 'bin'}:{os.environ['PATH']}", 'JOBS': '3'}
            result = run(HERE / 'build-targets.py', build, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            argv = log.read_text().splitlines()
        outputs = argv[argv.index('-j') + 2:]
        self.assertEqual(argv[:2], ['-C', str(build)])
        self.assertIn('3', argv)
        self.assertEqual(outputs, sorted(outputs))
        self.assertIn('tests/asahi-unit', outputs)
        self.assertIn('deps/dep-target', outputs)
        self.assertIn('lib/gallium-g15.so', outputs)
        self.assertIn('share/asahi_icd.g15.json', outputs)
        self.assertIn('out/vulkan_asahi', outputs)
        self.assertNotIn('not-under-build', outputs)

    def test_missing_required_output_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            build = tmp / 'build'
            self.meson_info(build, required=False)
            stub_ninja(tmp)
            env = {'PATH': f"{tmp / 'bin'}:{os.environ['PATH']}"}
            result = run(HERE / 'build-targets.py', build, env=env)
        self.assertNotEqual(result.returncode, 0)


class CheckTests(unittest.TestCase):
    """check.py runs from ROOT=parents[2]; a copied tree makes the JSON
    record validation and the C test programs observable."""

    CASE_SOURCES = [
        'src/asahi/lib/agx_chip.c',
        'src/asahi/lib/agx_va_runtime_hole.c',
        'src/util/vma.c',
        'src/asahi/lib/tests/test-chip-admission.c',
        'src/asahi/vulkan/tests/test-hk-g17p-compression.c',
        'src/asahi/vulkan/hk_image_layout_core.c',
        'src/asahi/vulkan/tests/test-hk-image-layout-core.c',
        'src/asahi/lib/agx_scs_layout.c',
        'src/asahi/lib/tests/test-scs-layout.c',
    ]

    def make_root(self, tmp: Path, sources):
        (tmp / 'tools' / 'siliconforest').mkdir(parents=True, exist_ok=True)
        shutil.copy(HERE / 'check.py', tmp / 'tools' / 'siliconforest' / 'check.py')
        (tmp / 'tools' / 'siliconforest' / 'test-geometry-heap.py').write_text('pass\n')
        for source in self.CASE_SOURCES:
            path = tmp / source
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('int main(void) { return 0; }\n' if 'test-' in path.name
                            else 'static void unused(void) {}\n')
        (tmp / 'SILICONFOREST-SOURCES.json').write_text(json.dumps({
            'source_snapshots': sources,
            'profiles': [],
        }))
        return tmp / 'tools' / 'siliconforest' / 'check.py'

    def record(self, tag, url='https://github.com/example/repo', commit='a' * 40):
        return {'commit': commit, 'tag': tag, 'url': url}

    def test_clean_records_compile_and_pass(self):
        with tempfile.TemporaryDirectory() as td:
            script = self.make_root(Path(td), [self.record('mesa-26.0'),
                                               self.record('linux-6.19')])
            result = run(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('2 source records and 5 production CPU test programs passed',
                      result.stdout)

    def test_records_fail_closed(self):
        cases = [
            [self.record('t', commit='xyz')],                       # not a 40-hex commit
            [self.record('dup'), self.record('dup')],               # repeated tag
            [self.record('t', url='file:///etc/passwd')],           # unpinned fetch URL
        ]
        with tempfile.TemporaryDirectory() as td:
            for sources in cases:
                script = self.make_root(Path(td), sources)
                result = run(script)
                self.assertNotEqual(result.returncode, 0)


class DrircGenTests(unittest.TestCase):
    def test_generation_contains_every_declared_option(self):
        with tempfile.TemporaryDirectory() as td:
            cpath, hpath = Path(td) / 'hk_drirc.c', Path(td) / 'hk_drirc.h'
            result = run(REPO / 'src' / 'asahi' / 'vulkan' / 'hk_drirc_gen.py',
                         '-p', REPO / 'src' / 'util',
                         '--drirc-src', cpath, '--drirc-hdr', hpath,
                         '--validate', REPO / 'src' / 'asahi' / 'vulkan' / '00-hk-defaults.conf')
            self.assertEqual(result.returncode, 0, result.stderr)
            body = cpath.read_text() + hpath.read_text()
        for name in ['geometry_heap_size_mb', 'disable_border_emulation',
                     'fake_minmax', 'image_view_min_lod',
                     'enable_vertex_pipeline_stores_atomics',
                     'mutable_format_srgb_pair']:
            self.assertIn(name, body)
        self.assertIn('DRI_CONF', body)


if __name__ == '__main__':
    unittest.main()
