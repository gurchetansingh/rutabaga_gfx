// Copyright 2026 The Magma GPU Project
// SPDX-License-Identifier: MIT

use std::os::fd::AsFd;
use std::sync::Arc;

use zerocopy::IntoBytes;

use crate::util::OwnedDescriptor;

use crate::magma::defines::MagmaAddressSpaceProperties;
use crate::magma::defines::MagmaBufferFlag;
use crate::magma::defines::MagmaCacheMode;
use crate::magma::defines::MagmaCreateBufferInfo;
use crate::magma::defines::MagmaCreateQueueInfo;
use crate::magma::defines::MagmaCreateSemaphoreInfo;
use crate::magma::defines::MagmaHeap;
use crate::magma::defines::MagmaHeapBudget;
use crate::magma::defines::MagmaHeapFlag;
use crate::magma::defines::MagmaImportHandleInfo;
use crate::magma::defines::MagmaPhysicalDeviceInfo;
use crate::magma::defines::MagmaQueueFamilyProperties;
use crate::magma::defines::MagmaQueueFlags;
use crate::magma::defines::MagmaQueuePriority;
use crate::magma::defines::MagmaSyncType;
use crate::magma::defines::MagmaTimestampProperties;
use crate::magma::error::Error;
use crate::magma::error::Result;
use crate::magma::sys::linux::amdgpu::ioctl::amdgpu_info_dev;
use crate::magma::sys::linux::amdgpu::ioctl::amdgpu_info_gtt_usage;
use crate::magma::sys::linux::amdgpu::ioctl::amdgpu_info_hw_ip;
use crate::magma::sys::linux::amdgpu::ioctl::amdgpu_info_memory;
use crate::magma::sys::linux::amdgpu::ioctl::amdgpu_info_vis_vram_usage;
use crate::magma::sys::linux::amdgpu::ioctl::amdgpu_info_vram_gtt;
use crate::magma::sys::linux::amdgpu::ioctl::amdgpu_info_vram_usage;
use crate::magma::sys::linux::amdgpu::memory::AmdGpuAddressSpace;
use crate::magma::sys::linux::amdgpu::memory::AmdGpuBuffer;
use crate::magma::sys::linux::amdgpu::queue::AmdGpuQueue;
use crate::magma::sys::linux::bindings::amdgpu_bindings::AMDGPU_HW_IP_COMPUTE;
use crate::magma::sys::linux::bindings::amdgpu_bindings::AMDGPU_HW_IP_GFX;
use crate::magma::sys::linux::bindings::amdgpu_bindings::AMDGPU_IDS_FLAGS_TMZ;
use crate::magma::sys::linux::drm::DrmSemaphore;
use crate::magma::sys::linux::LinuxDescriptor;
use crate::magma::sys::linux::PlatformDevice;
use crate::magma::sys::linux::PlatformPhysicalDevice;
use crate::magma::traits::write_vendor_query_bytes;
use crate::magma::traits::AsVirtGpu;
use crate::magma::traits::BackendAddressSpace;
use crate::magma::traits::BackendBuffer;
use crate::magma::traits::BackendDevice;
use crate::magma::traits::BackendPhysicalDevice;
use crate::magma::traits::BackendQueue;
use crate::magma::traits::BackendSemaphore;
use crate::magma::traits::GenericDevice;
use crate::magma::traits::GenericPhysicalDevice;
use crate::magma::traits::GenericSemaphore;
use crate::magma::traits::MagmaVendorQueryResult;
use crate::magma::traits::MagmaVendorQueryValue;
use crate::magma::vendor::amdgpu::MagmaAmdgpuDeviceInfo;
use crate::magma::vendor::amdgpu::MAGMA_AMDGPU_QUERY_DEVICE_INFO;

#[derive(Debug)]
pub struct AmdGpuPhysicalDevice {
    descriptor: LinuxDescriptor,
}

pub struct AmdGpu {
    physical_device: Arc<dyn BackendPhysicalDevice>,
    mem_heaps: Vec<MagmaHeap>,
}

impl AmdGpuPhysicalDevice {
    pub fn new(descriptor: OwnedDescriptor) -> AmdGpuPhysicalDevice {
        AmdGpuPhysicalDevice {
            descriptor: LinuxDescriptor::new(descriptor),
        }
    }

    fn query_memory_heaps(&self) -> Result<Vec<MagmaHeap>> {
        let memory_info = amdgpu_info_memory(self.descriptor.as_fd())?;
        let protected_flag = amdgpu_info_dev(self.descriptor.as_fd())
            .ok()
            .filter(|dev| (dev.ids_flags & AMDGPU_IDS_FLAGS_TMZ as u64) != 0)
            .map_or(MagmaBufferFlag::empty(), |_| MagmaBufferFlag::Protected);
        let mut heaps = Vec::new();
        let has_vram = memory_info.vram.total_heap_size > 0
            || memory_info.cpu_accessible_vram.total_heap_size > 0;

        if memory_info.gtt.total_heap_size > 0 {
            let mut heap_flags = MagmaHeapFlag::CpuVisibleBit;
            if !has_vram {
                heap_flags |= MagmaHeapFlag::DeviceLocalBit;
            }
            heaps.push(MagmaHeap {
                heap_size: memory_info.gtt.total_heap_size,
                heap_flags,
                supported_cache_modes: MagmaCacheMode::WriteBackCoherent
                    | MagmaCacheMode::WriteCombining,
                supported_flags: MagmaBufferFlag::External | protected_flag,
                _padding: 0,
            });
        }

        if memory_info.vram.total_heap_size > 0 {
            heaps.push(MagmaHeap {
                heap_size: memory_info.vram.total_heap_size,
                heap_flags: MagmaHeapFlag::DeviceLocalBit,
                supported_cache_modes: MagmaCacheMode::None,
                supported_flags: MagmaBufferFlag::External
                    | MagmaBufferFlag::Scanout
                    | protected_flag,
                _padding: 0,
            });
        }

        if memory_info.cpu_accessible_vram.total_heap_size > 0 {
            heaps.push(MagmaHeap {
                heap_size: memory_info.cpu_accessible_vram.total_heap_size,
                heap_flags: MagmaHeapFlag::DeviceLocalBit | MagmaHeapFlag::CpuVisibleBit,
                supported_cache_modes: MagmaCacheMode::WriteCombining,
                supported_flags: MagmaBufferFlag::External
                    | MagmaBufferFlag::Scanout
                    | protected_flag,
                _padding: 0,
            });
        }

        Ok(heaps)
    }
}

impl PlatformPhysicalDevice for AmdGpuPhysicalDevice {
    fn as_linux_descriptor(&self) -> Option<&LinuxDescriptor> {
        Some(&self.descriptor)
    }
}

impl AsVirtGpu for AmdGpuPhysicalDevice {}
impl BackendPhysicalDevice for AmdGpuPhysicalDevice {}

impl GenericPhysicalDevice for AmdGpuPhysicalDevice {
    fn create_device(
        self: Arc<AmdGpuPhysicalDevice>,
        _info: &MagmaPhysicalDeviceInfo,
    ) -> Result<Arc<dyn BackendDevice>> {
        Ok(Arc::new(AmdGpu::new(self)?))
    }

    fn get_memory_heaps(&self) -> Result<Vec<MagmaHeap>> {
        self.query_memory_heaps()
    }

    fn get_queue_family_properties(&self) -> Result<Vec<MagmaQueueFamilyProperties>> {
        let mut queue_families: Vec<MagmaQueueFamilyProperties> = Vec::new();
        let fd = self.descriptor.as_fd();

        let gfx_hw_ip = amdgpu_info_hw_ip(fd, AMDGPU_HW_IP_GFX, 0)?;
        if gfx_hw_ip.available_rings > 0 {
            queue_families.push(MagmaQueueFamilyProperties::new(
                MagmaQueueFlags::Graphics | MagmaQueueFlags::Compute,
                1,
            ));
        }

        if let Ok(compute_hw_ip) = amdgpu_info_hw_ip(fd, AMDGPU_HW_IP_COMPUTE, 0) {
            if compute_hw_ip.available_rings > 0 {
                queue_families.push(MagmaQueueFamilyProperties::new(
                    MagmaQueueFlags::Compute,
                    compute_hw_ip.available_rings.count_ones(),
                ));
            }
        }

        if queue_families.is_empty() {
            return Err(Error::InternalError);
        }

        Ok(queue_families)
    }

    fn get_address_space_properties(&self) -> Result<MagmaAddressSpaceProperties> {
        let dev = amdgpu_info_dev(self.descriptor.as_fd())?;
        let va_start = dev.virtual_address_offset;
        let va_size = dev
            .virtual_address_max
            .saturating_sub(dev.virtual_address_offset);
        let mem_alignment = dev.virtual_address_alignment as u64;
        Ok(MagmaAddressSpaceProperties::new(
            va_start,
            va_size,
            mem_alignment,
        ))
    }

    fn get_timestamp_properties(&self) -> Result<MagmaTimestampProperties> {
        let dev = amdgpu_info_dev(self.descriptor.as_fd())?;
        Ok(MagmaTimestampProperties::new(
            dev.gpu_counter_freq as u64 * 1000,
        ))
    }

    fn query_vendor(
        &self,
        query_id: u64,
        buffer: Option<&mut [u8]>,
    ) -> Result<MagmaVendorQueryResult> {
        match query_id {
            MAGMA_AMDGPU_QUERY_DEVICE_INFO => {
                let info = self.build_amdgpu_device_info()?;
                Ok(write_vendor_query_bytes(info.as_bytes(), buffer))
            }
            _ => Err(Error::Unimplemented),
        }
    }

    fn export_vendor_queries(&self) -> Vec<(u64, MagmaVendorQueryValue)> {
        let mut entries = Vec::new();
        if let Ok(info) = self.build_amdgpu_device_info() {
            entries.push((
                MAGMA_AMDGPU_QUERY_DEVICE_INFO,
                MagmaVendorQueryValue::Buffer(info.as_bytes().to_vec()),
            ));
        }
        entries
    }
}

impl AmdGpuPhysicalDevice {
    fn build_amdgpu_device_info(&self) -> Result<MagmaAmdgpuDeviceInfo> {
        let dev = amdgpu_info_dev(self.descriptor.as_fd())?;
        Ok(MagmaAmdgpuDeviceInfo {
            max_engine_clock: dev.max_engine_clock,
            max_memory_clock: dev.max_memory_clock,
            ids_flags: dev.ids_flags,
            chip_rev: dev.chip_rev,
            external_rev: dev.external_rev,
            family: dev.family,
            num_shader_engines: dev.num_shader_engines,
            num_shader_arrays_per_engine: dev.num_shader_arrays_per_engine,
            cu_active_number: dev.cu_active_number,
            enabled_rb_pipes_mask: dev.enabled_rb_pipes_mask,
            num_rb_pipes: dev.num_rb_pipes,
            vram_type: dev.vram_type,
            vram_bit_width: dev.vram_bit_width,
            wave_front_size: dev.wave_front_size,
            num_shader_visible_vgprs: dev.num_shader_visible_vgprs,
            num_cu_per_sh: dev.num_cu_per_sh,
            num_tcc_blocks: dev.num_tcc_blocks,
        })
    }
}

impl AmdGpu {
    pub fn new(physical_device: Arc<dyn BackendPhysicalDevice>) -> Result<AmdGpu> {
        let mem_heaps = physical_device.get_memory_heaps()?;

        Ok(AmdGpu {
            physical_device,
            mem_heaps,
        })
    }
}

impl GenericDevice for AmdGpu {
    fn get_memory_budget(&self, heap_idx: u32) -> Result<MagmaHeapBudget> {
        let heap = self
            .mem_heaps
            .get(heap_idx as usize)
            .ok_or(Error::InvalidArgs)?;
        let fd = self.physical_device.as_fd().unwrap();

        let vram_gtt = amdgpu_info_vram_gtt(fd)?;

        let (budget, usage) = if heap.is_device_local() && heap.is_cpu_visible() {
            (
                vram_gtt.vram_cpu_accessible_size,
                amdgpu_info_vis_vram_usage(fd)?,
            )
        } else if heap.is_device_local() {
            (vram_gtt.vram_size, amdgpu_info_vram_usage(fd)?)
        } else if heap.is_cpu_visible() {
            (vram_gtt.gtt_size, amdgpu_info_gtt_usage(fd)?)
        } else {
            return Err(Error::Unimplemented);
        };

        Ok(MagmaHeapBudget { budget, usage })
    }

    fn create_address_space(self: Arc<AmdGpu>) -> Result<Arc<dyn BackendAddressSpace>> {
        Ok(Arc::new(AmdGpuAddressSpace {
            physical_device: self.physical_device.clone(),
        }))
    }

    fn create_queue(
        self: Arc<AmdGpu>,
        address_space: &Arc<dyn BackendAddressSpace>,
        info: &MagmaCreateQueueInfo,
    ) -> Result<Arc<dyn BackendQueue>> {
        let priority = match info.priority {
            MagmaQueuePriority::Low => -512,
            MagmaQueuePriority::Medium => 0,
            MagmaQueuePriority::High => 512,
            MagmaQueuePriority::Realtime => 1023,
        };
        let queue = AmdGpuQueue::new(
            self.physical_device.clone(),
            address_space.clone(),
            priority,
        )?;
        Ok(Arc::new(queue))
    }

    fn create_buffer(
        self: Arc<AmdGpu>,
        create_info: &MagmaCreateBufferInfo,
    ) -> Result<Arc<dyn BackendBuffer>> {
        let buf = AmdGpuBuffer::new(self.physical_device.clone(), create_info, &self.mem_heaps)?;
        let buf: Arc<dyn BackendBuffer> = Arc::new(buf);
        self.physical_device.register_buffer(&buf);
        Ok(buf)
    }

    fn import(self: Arc<AmdGpu>, info: MagmaImportHandleInfo) -> Result<Arc<dyn BackendBuffer>> {
        let map_info = info.cache_mode.map_info();
        let gem_handle = self.physical_device.import(info.handle)?;
        if let Some(existing) = self.physical_device.find_buffer(gem_handle) {
            return Ok(existing);
        }
        let buf = AmdGpuBuffer::from_existing(
            self.physical_device.clone(),
            gem_handle,
            info.size.try_into()?,
            map_info,
        )?;
        let buf: Arc<dyn BackendBuffer> = Arc::new(buf);
        self.physical_device.register_buffer(&buf);
        Ok(buf)
    }

    fn create_semaphore(
        self: Arc<AmdGpu>,
        info: &MagmaCreateSemaphoreInfo,
    ) -> Result<Arc<dyn BackendSemaphore>> {
        let semaphore = DrmSemaphore::new_from_info(self.physical_device.clone(), info)?;
        Ok(Arc::new(semaphore))
    }

    fn import_semaphore(
        self: Arc<AmdGpu>,
        info: MagmaImportHandleInfo,
    ) -> Result<Arc<dyn BackendSemaphore>> {
        let semaphore = DrmSemaphore::new(self.physical_device.clone(), MagmaSyncType::Binary)?;
        semaphore.import(info.handle)?;
        Ok(Arc::new(semaphore))
    }
}

impl BackendDevice for AmdGpu {}
impl PlatformDevice for AmdGpu {}
