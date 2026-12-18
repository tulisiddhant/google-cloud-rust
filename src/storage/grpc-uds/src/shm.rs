// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Shared-memory zero-copy data plane (Linux `memfd_create` + `SCM_RIGHTS` + `mmap`).
//!
//! Supports both:
//! - Legacy single-region `<socket>.shm` (`Registry` / `Region`) for `ReadObjectShm`.
//! - High-throughput multi-lane `ShmPool` (`PoolRegistry` / `LaneGuard`) allocated via
//!   `OP_ALLOC_SHM_POOL` on `<socket>.data`, where one sealed `memfd` (`MADV_HUGEPAGE`) is
//!   partitioned into disjoint multi-slot lanes (`num_lanes × slots_per_lane × slot_size`) so
//!   up to hundreds of concurrent readers operate with zero cross-lane synchronization and zero
//!   `mmap`/`munmap` on the hot path.

use std::collections::HashMap;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};
use tokio::io::AsyncReadExt;
use tokio::net::UnixListener;
use tokio::sync::Mutex;

/// Maximum number of concurrent shared-memory regions retained by the server.
const MAX_ACTIVE_REGIONS: usize = 256;

/// A shared-memory region mapped in both the sidecar and the client process.
pub struct Region {
    pub id: u64,
    pub size: usize,
    pub peer_uid: u32,
    pub peer_pid: i32,
    base: *mut u8,
    in_flight: AtomicBool,
    _fd: OwnedFd,
}

// SAFETY: `Region` owns a kernel-sealed `memfd` mapping (`base..base+size`) that remains valid
// for the lifetime of `Region` until `Drop` calls `munmap`. Concurrent writes are serialized via
// `RegionWriteGuard` (`in_flight` atomic lock) and separated from reads by Acquire/Release fences.
unsafe impl Send for Region {}
// SAFETY: Shared references to `Region` synchronize concurrent access via `in_flight` (`Acquire`/`Release`).
unsafe impl Sync for Region {}

/// RAII guard ensuring at most one concurrent writer operates on a `Region` at a time.
pub struct RegionWriteGuard(Arc<Region>);

impl RegionWriteGuard {
    /// Copies `data` into the shared-memory region at `offset` and issues a release fence
    /// so the written bytes are visible to the client process before the `ShmChunk` descriptor arrives.
    pub fn write_at(&self, offset: usize, data: &[u8]) -> Result<(), String> {
        self.0.write_at(offset, data)
    }
}

impl Drop for RegionWriteGuard {
    fn drop(&mut self) {
        self.0.in_flight.store(false, Ordering::Release);
    }
}

impl Region {
    /// Acquires exclusive write access to this region for an in-flight `ReadObjectShm` stream,
    /// preventing concurrent overlapping writes (data races) on the same region.
    pub fn try_lock_write(self: &Arc<Self>) -> Option<RegionWriteGuard> {
        if self
            .in_flight
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            Some(RegionWriteGuard(self.clone()))
        } else {
            None
        }
    }

    /// Copies `data` into the shared-memory region at `offset`.
    pub fn write_at(&self, offset: usize, data: &[u8]) -> Result<(), String> {
        if offset.saturating_add(data.len()) > self.size {
            return Err(format!(
                "shm region overflow: {}+{} > {}",
                offset,
                data.len(),
                self.size
            ));
        }
        // SAFETY: `offset + data.len() <= self.size` is verified above, `self.base` points to a
        // valid `MAP_SHARED` mapping of `self.size` bytes, and `data` is a separate heap/stack slice
        // that does not overlap with the `memfd` region.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.base.add(offset), data.len());
        }
        fence(Ordering::Release);
        Ok(())
    }

    /// Reads a slice copy from `[offset, offset + len)` (used in unit/integration tests).
    pub fn read_at(&self, offset: usize, len: usize) -> Result<Vec<u8>, String> {
        if offset.saturating_add(len) > self.size {
            return Err(format!(
                "shm read out of bounds: {}+{} > {}",
                offset, len, self.size
            ));
        }
        fence(Ordering::Acquire);
        let mut out = vec![0u8; len];
        // SAFETY: `offset + len <= self.size` is verified above, `self.base` points to a valid
        // `MAP_SHARED` mapping of `self.size` bytes, and `out` is a freshly allocated `Vec<u8>`.
        unsafe {
            std::ptr::copy_nonoverlapping(self.base.add(offset), out.as_mut_ptr(), len);
        }
        Ok(out)
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        // SAFETY: `self.base` and `self.size` were returned by a successful `libc::mmap` in
        // `Registry::create` and are unmapped exactly once when `Region` is dropped.
        unsafe {
            libc::munmap(self.base as *mut libc::c_void, self.size);
        }
    }
}

/// Registry of active client shared-memory regions.
pub struct Registry {
    regions: Mutex<HashMap<u64, Arc<Region>>>,
    next: AtomicU64,
}

impl Default for Registry {
    fn default() -> Self {
        Self::new()
    }
}

impl Registry {
    /// Creates an empty shared-memory region registry.
    pub fn new() -> Self {
        Self {
            regions: Mutex::new(HashMap::new()),
            next: AtomicU64::new(1),
        }
    }

    /// Looks up an active shared-memory region by ID.
    pub async fn get(&self, id: u64) -> Option<Arc<Region>> {
        self.regions.lock().await.get(&id).cloned()
    }

    /// Allocates and registers a new sealed `memfd` region of `size` bytes bound to `(peer_uid, peer_pid)`.
    #[cfg(target_os = "linux")]
    pub fn create(
        &self,
        size: usize,
        peer_uid: u32,
        peer_pid: i32,
    ) -> std::io::Result<Arc<Region>> {
        if size == 0 || size > isize::MAX as usize {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "invalid shm region size",
            ));
        }
        let name = std::ffi::CString::new("gcs-core-shm").unwrap();
        // SAFETY: `name.as_ptr()` is a valid NUL-terminated C string.
        let fd = unsafe {
            libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING)
        };
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: `fd` is a newly created valid file descriptor returned by `memfd_create`.
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        // SAFETY: `fd` is a valid open `memfd` and `size <= isize::MAX`.
        if unsafe { libc::ftruncate(fd.as_raw_fd(), size as libc::off_t) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: `fd` is a valid `memfd` truncated to `size` bytes; kernel chooses the mapping address.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        // Best-effort THP hint to reduce TLB misses across large SHM mappings.
        // SAFETY: `base` and `size` are a valid `mmap` mapping; `MADV_HUGEPAGE` is advisory.
        unsafe {
            let _ = libc::madvise(base, size, libc::MADV_HUGEPAGE);
        }
        // SAFETY: `fd` is a valid `memfd` created with `MFD_ALLOW_SEALING`.
        if unsafe {
            libc::fcntl(
                fd.as_raw_fd(),
                libc::F_ADD_SEALS,
                libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL,
            )
        } < 0
        {
            let err = std::io::Error::last_os_error();
            // SAFETY: `base` and `size` came from the successful `mmap` above.
            unsafe {
                libc::munmap(base, size);
            }
            return Err(err);
        }
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        Ok(Arc::new(Region {
            id,
            size,
            peer_uid,
            peer_pid,
            base: base as *mut u8,
            in_flight: AtomicBool::new(false),
            _fd: fd,
        }))
    }

    #[cfg(not(target_os = "linux"))]
    pub fn create(
        &self,
        _size: usize,
        _peer_uid: u32,
        _peer_pid: i32,
    ) -> std::io::Result<Arc<Region>> {
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "memfd_create is Linux-only",
        ))
    }

    /// Accepts connections on `path` (`<socket>.shm`), verifies `SO_PEERCRED`, creates a sealed
    /// `memfd` region per connection, sends `(fd, id: u64, size: u64)` via `SCM_RIGHTS`, and
    /// retains the region until the client closes the companion socket.
    pub async fn serve(
        self: Arc<Self>,
        path: String,
        size: usize,
        peer_uid_check: bool,
    ) -> std::io::Result<()> {
        if let Ok(meta) = std::fs::symlink_metadata(&path) {
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileTypeExt;
                if !meta.file_type().is_socket() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::AlreadyExists,
                        format!("refusing to remove non-socket file {path}"),
                    ));
                }
            }
            let _ = std::fs::remove_file(&path);
        }
        let listener = UnixListener::bind(&path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
        }
        // SAFETY: `getuid()` is always safe to call and cannot fail.
        let my_uid = unsafe { libc::getuid() };
        loop {
            let (stream, _) = listener.accept().await?;
            let (peer_uid, peer_pid) = match stream.peer_cred() {
                Ok(c) => {
                    if peer_uid_check && c.uid() != my_uid {
                        tracing::warn!(
                            "rejecting .shm connection from foreign uid {} != {}",
                            c.uid(),
                            my_uid
                        );
                        continue;
                    }
                    (c.uid(), c.pid().unwrap_or(0))
                }
                Err(e) => {
                    tracing::warn!("rejecting .shm connection without peer_cred: {e}");
                    continue;
                }
            };
            if self.regions.lock().await.len() >= MAX_ACTIVE_REGIONS {
                tracing::warn!("rejecting .shm connection: MAX_ACTIVE_REGIONS reached");
                continue;
            }
            let reg = match self.create(size, peer_uid, peer_pid) {
                Ok(r) => r,
                Err(e) => {
                    tracing::error!("memfd: {e}");
                    continue;
                }
            };
            let mut payload = [0u8; 16];
            payload[..8].copy_from_slice(&reg.id.to_le_bytes());
            payload[8..].copy_from_slice(&(reg.size as u64).to_le_bytes());
            if let Err(e) = send_fd(stream.as_raw_fd(), reg._fd.as_raw_fd(), &payload) {
                tracing::error!("sendmsg SCM_RIGHTS: {e}");
                continue;
            }
            self.regions.lock().await.insert(reg.id, reg.clone());
            let me = self.clone();
            let mut stream = stream;
            tokio::spawn(async move {
                let mut b = [0u8; 1];
                let _ = stream.read(&mut b).await;
                let id = reg.id;
                drop(reg);
                me.regions.lock().await.remove(&id);
            });
        }
    }
}

pub(crate) fn send_fd(sock: i32, fd: i32, payload: &[u8]) -> std::io::Result<()> {
    // SAFETY: `iov` references `payload` for the duration of `sendmsg`; `buf` is `u64`-aligned
    // and sized via `CMSG_SPACE` to hold one `i32` file descriptor in `SCM_RIGHTS`.
    unsafe {
        let mut iov = libc::iovec {
            iov_base: payload.as_ptr() as *mut libc::c_void,
            iov_len: payload.len(),
        };
        let space = libc::CMSG_SPACE(std::mem::size_of::<i32>() as u32) as usize;
        let mut buf = vec![0u64; space.div_ceil(std::mem::size_of::<u64>())];
        let mut msg: libc::msghdr = std::mem::zeroed();
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        msg.msg_control = buf.as_mut_ptr() as *mut libc::c_void;
        msg.msg_controllen = space as _;
        let cmsg = libc::CMSG_FIRSTHDR(&msg);
        (*cmsg).cmsg_level = libc::SOL_SOCKET;
        (*cmsg).cmsg_type = libc::SCM_RIGHTS;
        (*cmsg).cmsg_len = libc::CMSG_LEN(std::mem::size_of::<i32>() as u32) as _;
        std::ptr::copy_nonoverlapping(
            &fd as *const i32 as *const u8,
            libc::CMSG_DATA(cmsg),
            std::mem::size_of::<i32>(),
        );
        loop {
            let n = libc::sendmsg(sock, &msg, libc::MSG_NOSIGNAL);
            if n >= 0 {
                break;
            }
            let err = std::io::Error::last_os_error();
            if err.kind() != std::io::ErrorKind::Interrupted {
                return Err(err);
            }
        }
    }
    Ok(())
}

/// Maximum number of active multi-lane SHM pools per server.
const MAX_ACTIVE_POOLS: usize = 64;
/// Maximum size of a single SHM pool (4 GiB virtual address space, demand-paged).
const MAX_POOL_BYTES: usize = 4 * 1024 * 1024 * 1024;

/// A pre-mapped multi-lane shared-memory pool backed by a single sealed `memfd`.
///
/// The pool is divided into `num_lanes` disjoint lanes, each containing
/// `slots_per_lane` slots of `slot_size` bytes. Concurrent readers operate on
/// distinct lanes with zero cross-lane synchronization.
pub struct ShmPool {
    pub id: u64,
    pub num_lanes: usize,
    pub slots_per_lane: usize,
    pub slot_size: usize,
    pub total_size: usize,
    pub peer_uid: u32,
    pub peer_pid: i32,
    base: *mut u8,
    lane_locks: Vec<AtomicBool>,
    fd: OwnedFd,
}

// SAFETY: `ShmPool` owns a sealed `MAP_SHARED` `memfd` mapping valid until `Drop`.
// Each lane `[lane_base .. lane_base + slots_per_lane * slot_size)` is exclusively
// written by the holder of its per-lane `LaneGuard` (`lane_locks[lane]`).
unsafe impl Send for ShmPool {}
// SAFETY: Disjoint lanes are independently locked by `lane_locks[lane]`.
unsafe impl Sync for ShmPool {}

/// RAII exclusive writer guard for one lane in a [`ShmPool`].
pub struct LaneGuard {
    pool: Arc<ShmPool>,
    lane: usize,
}

impl LaneGuard {
    /// Returns the slot size in bytes for this pool.
    #[inline]
    pub fn slot_size(&self) -> usize {
        self.pool.slot_size
    }

    /// Returns the number of slots per lane in this pool.
    #[inline]
    pub fn slots_per_lane(&self) -> usize {
        self.pool.slots_per_lane
    }

    /// Copies `data` into `(self.lane, slot)` at `offset_in_slot`.
    /// Callers must call [`Self::publish`] (release fence) before signaling the peer.
    #[inline]
    pub fn write_slot(
        &self,
        slot: usize,
        offset_in_slot: usize,
        data: &[u8],
    ) -> Result<(), String> {
        if slot >= self.pool.slots_per_lane {
            return Err(format!("shm slot {slot} >= {}", self.pool.slots_per_lane));
        }
        let end = offset_in_slot
            .checked_add(data.len())
            .ok_or_else(|| "shm slot offset overflow".to_string())?;
        if end > self.pool.slot_size {
            return Err(format!(
                "shm slot overflow: {}+{} > {}",
                offset_in_slot,
                data.len(),
                self.pool.slot_size
            ));
        }
        let abs_off = (self.lane * self.pool.slots_per_lane + slot) * self.pool.slot_size
            + offset_in_slot;
        // SAFETY: `abs_off + data.len() <= self.pool.total_size` because `lane < num_lanes`,
        // `slot < slots_per_lane`, and `offset_in_slot + data.len() <= slot_size`. This
        // `LaneGuard` holds exclusive write ownership of `self.lane`.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.pool.base.add(abs_off), data.len());
        }
        Ok(())
    }

    /// Issues a release fence ensuring all writes into the slot are visible before notification.
    #[inline]
    pub fn publish(&self) {
        fence(Ordering::Release);
    }
}

impl Drop for LaneGuard {
    fn drop(&mut self) {
        self.pool.lane_locks[self.lane].store(false, Ordering::Release);
    }
}

impl ShmPool {
    /// Raw file descriptor of the backing `memfd` for `SCM_RIGHTS` passing.
    pub fn raw_fd(&self) -> i32 {
        self.fd.as_raw_fd()
    }

    /// Acquires exclusive write access to `lane`, returning `None` if out of range or busy.
    pub fn try_lock_lane(self: &Arc<Self>, lane: usize) -> Option<LaneGuard> {
        let lock = self.lane_locks.get(lane)?;
        if lock
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            Some(LaneGuard {
                pool: self.clone(),
                lane,
            })
        } else {
            None
        }
    }
}

impl Drop for ShmPool {
    fn drop(&mut self) {
        // SAFETY: `self.base` and `self.total_size` came from a successful `libc::mmap`.
        unsafe {
            libc::munmap(self.base as *mut libc::c_void, self.total_size);
        }
    }
}

/// Registry of active multi-lane shared-memory pools.
pub struct PoolRegistry {
    pools: std::sync::RwLock<HashMap<u64, Arc<ShmPool>>>,
    next: AtomicU64,
}

impl Default for PoolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl PoolRegistry {
    /// Creates an empty pool registry.
    pub fn new() -> Self {
        Self {
            pools: std::sync::RwLock::new(HashMap::new()),
            next: AtomicU64::new(1),
        }
    }

    /// Looks up a pool by ID using a read lock (fast path for hot reads).
    pub fn get(&self, id: u64) -> Option<Arc<ShmPool>> {
        self.pools.read().unwrap().get(&id).cloned()
    }

    /// Removes a pool by ID when its control connection closes.
    pub fn remove(&self, id: u64) {
        self.pools.write().unwrap().remove(&id);
    }

    /// Creates, seals, maps, and registers a new multi-lane `memfd` pool.
    #[cfg(target_os = "linux")]
    pub fn create(
        &self,
        num_lanes: usize,
        slots_per_lane: usize,
        slot_size: usize,
        peer_uid: u32,
        peer_pid: i32,
    ) -> std::io::Result<Arc<ShmPool>> {
        if num_lanes == 0 || slots_per_lane == 0 || slot_size == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "shm pool dimensions must be non-zero",
            ));
        }
        let total_size = num_lanes
            .checked_mul(slots_per_lane)
            .and_then(|n| n.checked_mul(slot_size))
            .ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "shm pool size overflow")
            })?;
        if total_size > MAX_POOL_BYTES || total_size > isize::MAX as usize {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("shm pool size {total_size} exceeds max {MAX_POOL_BYTES}"),
            ));
        }
        if self.pools.read().unwrap().len() >= MAX_ACTIVE_POOLS {
            return Err(std::io::Error::other("MAX_ACTIVE_POOLS reached"));
        }
        let name = std::ffi::CString::new("gcs-core-shmpool").unwrap();
        // SAFETY: `name.as_ptr()` is a valid NUL-terminated C string.
        let fd = unsafe {
            libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING)
        };
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: `fd` is a valid descriptor from `memfd_create`.
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        // SAFETY: `fd` is a valid `memfd` and `total_size <= isize::MAX`.
        if unsafe { libc::ftruncate(fd.as_raw_fd(), total_size as libc::off_t) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: `fd` is a valid `memfd` truncated to `total_size` bytes.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                total_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        // Best-effort THP hint to reduce TLB misses across large multi-lane SHM pools.
        // SAFETY: `base` and `total_size` are a valid `mmap` mapping; `MADV_HUGEPAGE` is advisory.
        unsafe {
            let _ = libc::madvise(base, total_size, libc::MADV_HUGEPAGE);
        }
        // SAFETY: `fd` is a valid `memfd` created with `MFD_ALLOW_SEALING`.
        if unsafe {
            libc::fcntl(
                fd.as_raw_fd(),
                libc::F_ADD_SEALS,
                libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL,
            )
        } < 0
        {
            let err = std::io::Error::last_os_error();
            // SAFETY: `base` and `total_size` came from `mmap` above.
            unsafe {
                libc::munmap(base, total_size);
            }
            return Err(err);
        }
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let mut lane_locks = Vec::with_capacity(num_lanes);
        for _ in 0..num_lanes {
            lane_locks.push(AtomicBool::new(false));
        }
        let pool = Arc::new(ShmPool {
            id,
            num_lanes,
            slots_per_lane,
            slot_size,
            total_size,
            peer_uid,
            peer_pid,
            base: base as *mut u8,
            lane_locks,
            fd,
        });
        self.pools.write().unwrap().insert(id, pool.clone());
        Ok(pool)
    }

    #[cfg(not(target_os = "linux"))]
    pub fn create(
        &self,
        _num_lanes: usize,
        _slots_per_lane: usize,
        _slot_size: usize,
        _peer_uid: u32,
        _peer_pid: i32,
    ) -> std::io::Result<Arc<ShmPool>> {
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "memfd_create is Linux-only",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn shm_pool_disjoint_lanes_and_bounds() {
        let reg = PoolRegistry::new();
        let pool = reg.create(4, 2, 4096, 1000, 1234).expect("create pool");
        assert_eq!(pool.total_size, 4 * 2 * 4096);
        assert!(reg.get(pool.id).is_some());

        let g0 = pool.try_lock_lane(0).expect("lock lane 0");
        assert!(pool.try_lock_lane(0).is_none(), "double lock must fail");
        let g1 = pool.try_lock_lane(1).expect("lock lane 1");
        assert!(pool.try_lock_lane(4).is_none(), "out of range lane");

        g0.write_slot(0, 0, b"hello-lane-0").unwrap();
        g0.write_slot(1, 10, b"slot-1").unwrap();
        g0.publish();
        assert!(g0.write_slot(2, 0, b"bad").is_err());
        assert!(g0.write_slot(0, 4090, b"overflow-bytes").is_err());

        g1.write_slot(0, 0, b"hello-lane-1").unwrap();
        g1.publish();

        drop(g0);
        assert!(pool.try_lock_lane(0).is_some(), "lane 0 unlocked on drop");
        drop(g1);
        reg.remove(pool.id);
        assert!(reg.get(pool.id).is_none());
    }
}
