// Copyright 2026 The Magma GPU Project
// SPDX-License-Identifier: MIT

use std::sync::Arc;

use zerocopy::TryFromBytes;

use crate::magma::defines::MagmaAddressSpaceProperties;
use crate::magma::defines::MagmaCreateBufferInfo;
use crate::magma::defines::MagmaCreateQueueInfo;
use crate::magma::defines::MagmaCreateSemaphoreInfo;
use crate::magma::defines::MagmaDeviceType;
use crate::magma::defines::MagmaEnumeratePhysicalDevicesInfo;
use crate::magma::defines::MagmaHeap;
use crate::magma::defines::MagmaHeapBudget;
use crate::magma::defines::MagmaImportHandleInfo;
use crate::magma::defines::MagmaPhysicalDeviceInfo;
use crate::magma::defines::MagmaQueueFamilyProperties;
use crate::magma::defines::MagmaSyncProperties;
use crate::magma::defines::MagmaTimestampProperties;
use crate::magma::defines::MagmaVendorId;
use crate::magma::defines::MAGMA_STRUCTURE_TYPE_ENUMERATE_PHYSICAL_DEVICES_INFO;
use crate::magma::error::Error;
use crate::magma::error::Result;
use crate::magma::memory::AddressSpace;
use crate::magma::memory::Buffer;
use crate::magma::queue::Queue;
use crate::magma::semaphore::Semaphore;
#[cfg(target_os = "fuchsia")]
use crate::magma::sys::platform::count_devices as platform_count_devices;
use crate::magma::sys::platform::enumerate_devices as platform_enumerate_devices;
use crate::magma::traits::BackendDevice;
use crate::magma::traits::BackendPhysicalDevice;
use crate::magma::traits::MagmaVendorQueryResult;
use crate::magma::traits::MagmaVendorQueryValue;
use crate::magma::virtgpu_shared::kumquat::enumerate_devices as kumquat_enumerate_devices;

const VIRTGPU_KUMQUAT_ENABLED: &str = "VIRTGPU_KUMQUAT";

#[repr(C)]
#[derive(Clone)]
pub struct PhysicalDevice {
    physical_device: Arc<dyn BackendPhysicalDevice>,
    info: MagmaPhysicalDeviceInfo,
}

#[derive(Clone)]
pub struct Device {
    device: Arc<dyn BackendDevice>,
}

pub fn parse_enumerate_info(bytes: &[u8]) -> Result<MagmaEnumeratePhysicalDevicesInfo> {
    let parsed = <MagmaEnumeratePhysicalDevicesInfo as TryFromBytes>::try_read_from_bytes(bytes)
        .map_err(|_| Error::InvalidArgs)?;
    if parsed.header.stype != MAGMA_STRUCTURE_TYPE_ENUMERATE_PHYSICAL_DEVICES_INFO {
        return Err(Error::InvalidArgs);
    }
    Ok(parsed)
}

pub(crate) fn validate_enumerate_info(
    info: Option<&MagmaEnumeratePhysicalDevicesInfo>,
) -> Result<()> {
    if let Some(info) = info {
        if info.header.stype != 0
            && info.header.stype != MAGMA_STRUCTURE_TYPE_ENUMERATE_PHYSICAL_DEVICES_INFO
        {
            return Err(Error::InvalidArgs);
        }
        if info.flags != 0 {
            return Err(Error::InvalidArgs);
        }
    }
    Ok(())
}

pub(crate) fn matches_enumerate_info(
    dev_info: &MagmaPhysicalDeviceInfo,
    info: Option<&MagmaEnumeratePhysicalDevicesInfo>,
) -> bool {
    if let Some(info) = info {
        // All currently supported Magma physical device backends are GPUs.
        if !info.device_types.is_empty() && !info.device_types.contains(MagmaDeviceType::Gpu) {
            return false;
        }
        if info.vendor_id != MagmaVendorId::Undefined && dev_info.vendor_id != info.vendor_id {
            return false;
        }
    }
    true
}

pub fn enumerate_devices(
    info: Option<&MagmaEnumeratePhysicalDevicesInfo>,
) -> Result<Vec<PhysicalDevice>> {
    validate_enumerate_info(info)?;
    if let Some(info) = info {
        if !info.device_types.is_empty() && !info.device_types.contains(MagmaDeviceType::Gpu) {
            return Ok(Vec::new());
        }
    }

    let mut devices = match std::env::var(VIRTGPU_KUMQUAT_ENABLED) {
        Ok(_) => kumquat_enumerate_devices()?,
        Err(_) => platform_enumerate_devices(info)?,
    };
    devices.retain(|d| matches_enumerate_info(d.info(), info));
    Ok(devices)
}

pub fn count_devices(info: Option<&MagmaEnumeratePhysicalDevicesInfo>) -> Result<usize> {
    validate_enumerate_info(info)?;
    if let Some(info) = info {
        if !info.device_types.is_empty() && !info.device_types.contains(MagmaDeviceType::Gpu) {
            return Ok(0);
        }
    }

    #[cfg(target_os = "fuchsia")]
    if std::env::var(VIRTGPU_KUMQUAT_ENABLED).is_err() {
        return platform_count_devices(info);
    }

    enumerate_devices(info).map(|devices| devices.len())
}

impl PhysicalDevice {
    pub fn new(
        physical_device: Arc<dyn BackendPhysicalDevice>,
        info: MagmaPhysicalDeviceInfo,
    ) -> PhysicalDevice {
        PhysicalDevice {
            physical_device,
            info,
        }
    }

    pub fn info(&self) -> &MagmaPhysicalDeviceInfo {
        &self.info
    }

    pub fn get_memory_heaps(&self) -> Result<Vec<MagmaHeap>> {
        self.physical_device.get_memory_heaps()
    }

    pub fn get_queue_family_properties(&self) -> Result<Vec<MagmaQueueFamilyProperties>> {
        self.physical_device.get_queue_family_properties()
    }

    pub fn get_address_space_properties(&self) -> Result<MagmaAddressSpaceProperties> {
        self.physical_device.get_address_space_properties()
    }

    pub fn get_timestamp_properties(&self) -> Result<MagmaTimestampProperties> {
        self.physical_device.get_timestamp_properties()
    }

    pub fn get_sync_properties(&self) -> Result<MagmaSyncProperties> {
        self.physical_device.get_sync_properties()
    }

    pub fn query_vendor(
        &self,
        query_id: u64,
        buffer: Option<&mut [u8]>,
    ) -> Result<MagmaVendorQueryResult> {
        self.physical_device.query_vendor(query_id, buffer)
    }

    pub fn export_vendor_queries(&self) -> Vec<(u64, MagmaVendorQueryValue)> {
        self.physical_device.export_vendor_queries()
    }

    pub fn create_device(&self) -> Result<Device> {
        let device = self.physical_device.clone().create_device(&self.info)?;
        Ok(Device { device })
    }
}

impl Device {
    pub fn get_memory_budget(&self, heap_idx: u32) -> Result<MagmaHeapBudget> {
        self.device.get_memory_budget(heap_idx)
    }

    pub fn create_address_space(&self) -> Result<AddressSpace> {
        let address_space = self.device.clone().create_address_space()?;
        Ok(AddressSpace::new(address_space))
    }

    pub fn create_queue(
        &self,
        address_space: &AddressSpace,
        info: &MagmaCreateQueueInfo,
    ) -> Result<Queue> {
        let queue = self
            .device
            .clone()
            .create_queue(address_space.inner(), info)?;
        Ok(Queue::new(queue))
    }

    pub fn create_buffer(&self, create_info: &MagmaCreateBufferInfo) -> Result<Buffer> {
        let buffer = self.device.clone().create_buffer(create_info)?;
        Ok(Buffer::new(buffer))
    }

    // FIXME: we probably want to import with a memory type
    pub fn import(&self, info: MagmaImportHandleInfo) -> Result<Buffer> {
        let buffer = self.device.clone().import(info)?;
        Ok(Buffer::new(buffer))
    }

    pub fn create_semaphore(&self, info: &MagmaCreateSemaphoreInfo) -> Result<Semaphore> {
        let semaphore = self.device.clone().create_semaphore(info)?;
        Ok(Semaphore::new(semaphore))
    }

    pub fn import_semaphore(&self, info: MagmaImportHandleInfo) -> Result<Semaphore> {
        let semaphore = self.device.clone().import_semaphore(info)?;
        Ok(Semaphore::new(semaphore))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::magma::defines::MagmaFuchsiaEnumerateInfo;
    use crate::magma::protocol::MagmaTaggedStructure;
    use zerocopy::IntoBytes;

    #[test]
    fn parse_and_validate_enumerate_info() {
        let info = MagmaEnumeratePhysicalDevicesInfo::new(
            0,
            0,
            MagmaDeviceType::Gpu,
            MagmaVendorId::Intel,
        );
        let parsed = parse_enumerate_info(info.as_bytes()).expect("valid info should parse");
        assert_eq!(parsed.device_types, MagmaDeviceType::Gpu);
        assert_eq!(parsed.vendor_id, MagmaVendorId::Intel);
        assert!(validate_enumerate_info(Some(&parsed)).is_ok());

        let mut bad_stype = info;
        bad_stype.header.stype = 0xdeadbeef;
        assert!(parse_enumerate_info(bad_stype.as_bytes()).is_err());

        let mut bad_flags = info;
        bad_flags.flags = 1;
        assert!(validate_enumerate_info(Some(&bad_flags)).is_err());

        // Invalid MagmaVendorId discriminant in raw bytes must be rejected without UB.
        let mut raw = info.as_bytes().to_vec();
        let vendor_offset = std::mem::offset_of!(MagmaEnumeratePhysicalDevicesInfo, vendor_id);
        raw[vendor_offset..vendor_offset + 2].copy_from_slice(&0xffffu16.to_ne_bytes());
        assert!(parse_enumerate_info(&raw).is_err());
    }

    #[test]
    fn matches_device_type_and_vendor_filters() {
        let dev_info = MagmaPhysicalDeviceInfo {
            vendor_id: MagmaVendorId::Intel,
            ..Default::default()
        };

        assert!(matches_enumerate_info(&dev_info, None));

        let intel_gpu = MagmaEnumeratePhysicalDevicesInfo::new(
            0,
            0,
            MagmaDeviceType::Gpu,
            MagmaVendorId::Intel,
        );
        assert!(matches_enumerate_info(&dev_info, Some(&intel_gpu)));

        let qcom_gpu = MagmaEnumeratePhysicalDevicesInfo::new(
            0,
            0,
            MagmaDeviceType::Gpu,
            MagmaVendorId::Qualcomm,
        );
        assert!(!matches_enumerate_info(&dev_info, Some(&qcom_gpu)));

        let npu_only = MagmaEnumeratePhysicalDevicesInfo::new(
            0,
            0,
            MagmaDeviceType::Npu,
            MagmaVendorId::Undefined,
        );
        assert!(!matches_enumerate_info(&dev_info, Some(&npu_only)));
    }

    #[test]
    fn fuchsia_p_next_chain_lookup() {
        let mut info = MagmaEnumeratePhysicalDevicesInfo::new(
            0,
            0,
            MagmaDeviceType::Gpu,
            MagmaVendorId::Undefined,
        );
        assert!(info.fuchsia_enumerate_info().is_none());

        let mut fuchsia_info = MagmaFuchsiaEnumerateInfo::new(0x1234, 0);
        unsafe {
            info.push_next(&mut fuchsia_info);
        }

        let found = info
            .fuchsia_enumerate_info()
            .expect("chained fuchsia info should be found");
        assert_eq!(found.directory_channel, 0x1234);
        assert_eq!(found.device_channel, 0);
    }
}
