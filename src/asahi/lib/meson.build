# Copyright 2018 Rob Clark
# Copyright 2019 Collabora, Ltd.
# Copyright 2017 Intel Corporation
# SPDX-License-Identifier: MIT

libasahi_lib_files = files(
  'agx_bo.c',
  'agx_border.c',
  'agx_device.c',
  'agx_device_virtio.c',
  'agx_linker.c',
  'agx_bg_eot.c',
  'agx_tilebuffer.c',
  'agx_nir_lower_msaa.c',
  'agx_nir_lower_sample_intrinsics.c',
  'agx_nir_lower_tilebuffer.c',
  'agx_nir_lower_uvs.c',
  'agx_nir_lower_vbo.c',
  'agx_nir_prolog_epilog.c',
  'agx_ppp.h',
  'agx_scratch.c',
  'agx_va.c',
  'pool.c',
)

libasahi_decode_files = files(
  'decode.c',
)

libasahi_decode = static_library(
  'asahi_decode',
  [libasahi_decode_files, agx_pack],
  dependencies : [dep_valgrind, idep_mesautil],
  c_args : [no_override_init_args, '-Wno-c2x-extensions'],
  gnu_symbol_visibility : 'hidden',
  link_with : [libagx2_disasm],
  build_by_default : false,
)

libasahi_decode_shared = shared_library(
  'asahi_decode',
  [libasahi_decode_files, agx_pack],
  dependencies : [dep_valgrind, idep_mesautil],
  c_args : [no_override_init_args, '-Wno-c2x-extensions'],
  build_by_default : with_tools.contains('asahi'),
  link_with : [libagx2_disasm],
)

with_full_asahi_lib = with_gallium_asahi or with_asahi_vk or with_tools.contains('asahi')

if with_full_asahi_lib
  libagx_shaders = custom_target(
    input : libagx_spv,
    output : ['libagx_shaders.h', 'libagx_shaders.c'],
    command : [prog_asahi_clc, libagx_spv, '@OUTPUT0@', '@OUTPUT1@'],
  )

  idep_libagx_shaders_h = declare_dependency(
    sources : [libagx_shaders],
    include_directories : include_directories('.'),
  )

  libasahi_lib = static_library(
    'asahi_lib',
    [libasahi_lib_files, libagx_shaders, agx_pack, sha1_h],
    include_directories : [inc_asahi, inc_virtio_gpu, inc_virtio_vdrm],
    c_args : [no_override_init_args, '-Wno-c2x-extensions'],
    gnu_symbol_visibility : 'hidden',
    link_with: [libasahi_decode, libvdrm, libpoly_nir],
    dependencies: [dep_libdrm, dep_valgrind, idep_nir, idep_mesautil, idep_libagx, idep_libpoly],
    build_by_default : false,
  )
endif

if with_tests
  if with_full_asahi_lib
    libasahi_test_files = files(
      'tests/test-drm-name.cpp',
      'tests/test-packing.cpp',
      'tests/test-tilebuffer.cpp',
      'tests/test-va-layout.cpp',
    )
    libasahi_test_links = [libasahi_lib, libasahi_layout]
  else
    # Reduced path (darwin r/e tooling): the DRM-name predicates are
    # header-only, so the gtest needs no driver objects.
    libasahi_test_files = files('tests/test-drm-name.cpp')
    libasahi_test_links = []
  endif
  test(
    'libasahi_tests',
    executable(
      'libasahi_tests',
      libasahi_test_files,
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_asahi],
      dependencies: [idep_gtest, idep_agx_pack, idep_mesautil],
      link_with : libasahi_test_links,
    ),
    suite : ['asahi'],
    protocol : 'gtest',
  )
endif

if dep_iokit.found()
  libasahi_wrap = shared_library(
    'wrap',
    'wrap.c',
    include_directories : [inc_src, inc_asahi],
    dependencies : [idep_mesautil, dep_iokit],
    c_args : [no_override_init_args, '-Wno-missing-prototypes'],
    gnu_symbol_visibility : 'hidden',
    build_by_default : with_tools.contains('asahi'),
    link_with: libasahi_decode,
  )
endif
