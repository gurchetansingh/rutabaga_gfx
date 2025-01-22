# Copyright 2025 Magma-GPU project
# SPDX-License-Identifier: MIT

with_magma = host_machine.system() in ['linux', 'android', 'windows']
if with_magma
  subdir('mesa3d/src/virtio/magma-gpu-rs/magma/headers')
  subdir('mesa3d/src/virtio/magma-gpu-rs/magma')
endif
subdir('mesa3d/src/virtio/magma-gpu-rs/lib')
if with_magma and with_ffi
  subdir('mesa3d/src/virtio/magma-gpu-rs/ffi/magma_ffi/src')
  if with_tests
    subdir('mesa3d/src/virtio/magma-gpu-rs/ffi/magma_ffi/tests')
  endif
endif
