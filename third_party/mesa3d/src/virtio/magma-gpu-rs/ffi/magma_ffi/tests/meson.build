# Copyright 2026 The Magma GPU Project
# SPDX-License-Identifier: MIT

cc = meson.get_compiler('c')
dep_thread = dependency('threads')
dep_dl = cc.find_library('dl', required : false)
dep_m = cc.find_library('m', required : false)

magma_ffi_test = executable(
  'magma_ffi_test',
  'magma_ffi_test.c',
  c_args : host_machine.system() != 'windows' ? ['-D_GNU_SOURCE'] : [],
  dependencies : [dep_magma_ffi, dep_thread, dep_dl, dep_m],
)

test(
  'magma_ffi_test',
  magma_ffi_test,
  suite : ['magma'],
)
