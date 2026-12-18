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

//! High-throughput binary data plane over Unix Domain Sockets (`<socket>.data`).
//!
//! Eliminates HTTP/2 16 KiB frame splitting, protobuf payload encoding, and
//! epoll wakeup storms for bulk object reads while reusing `GcsCoreService`'s
//! pooled `Storage` clients, `ObjectDescriptor` handles, `SO_PEERCRED` checks,
//! and per-caller OAuth2 credential sessions.
//!
//! Supports two modes on the same pooled Unix connections:
//! - **Tier 2 (Raw UDS streaming, Linux + macOS):** Coalesced `writev` (`IoSlice`)
//!   streaming directly from `google-cloud-storage` `Bytes` chunks into the UDS
//!   socket with zero intermediate userspace copies.
//! - **Tier 3 (Pre-mapped SHM lane pool, Linux):** One sealed `memfd` allocated
//!   once per client (`OP_ALLOC_SHM_POOL` + `SCM_RIGHTS`), partitioned into
//!   disjoint multi-slot lanes with pipelined 8-byte UDS slot notifications and
//!   1-byte ACKs (zero kernel payload copies, zero `mmap`/`munmap` on the hot path).

use crate::pb;
use crate::service::{
    GcsCoreService, bucket_name, meta_from_highlights, meta_from_object, read_range, to_status,
};
use crate::shm::{LaneGuard, send_fd};
use crate::{Shared, now_ms};
use bytes::{Buf, Bytes};
use google_cloud_storage::model_ext::ReadRange;
use google_cloud_storage::read_object::ReadObjectResponse;
use prost::Message;
use std::io::IoSlice;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;
use tonic::Status;

// Client -> Server opcodes (deliberately disjoint from CTRL_ACK=0x01 and CTRL_CANCEL=0xFF).
const CTRL_ACK: u8 = 0x01;
const CTRL_CANCEL: u8 = 0xFF;

const OP_READ_RANGE_RAW: u8 = 0x21;
const OP_READ_OBJECT_RAW: u8 = 0x22;
const OP_READ_RANGE_SHM: u8 = 0x23;
const OP_READ_OBJECT_SHM: u8 = 0x24;
const OP_ALLOC_SHM_POOL: u8 = 0x30;

// Server -> Client frame types (uniform 8-byte header: [type: u8, aux: u8, reserved: u16, len: u32]).
const FRAME_RAW_DATA: u8 = 1;
const FRAME_RAW_DATA_EOF: u8 = 2;
const FRAME_EOF: u8 = 3;
const FRAME_META: u8 = 4;
const FRAME_ERR: u8 = 5;
const FRAME_SHM_DATA: u8 = 6;
const FRAME_SHM_DATA_EOF: u8 = 7;
const FRAME_CANCEL_ACK: u8 = 8;

const MAX_REQ_PAYLOAD: usize = 64 * 1024;
const MAX_IOV_SLICES: usize = 64;

#[inline]
fn encode_frame_hdr(frame_type: u8, aux: u8, len: u32) -> [u8; 8] {
    let mut hdr = [0u8; 8];
    hdr[0] = frame_type;
    hdr[1] = aux;
    hdr[4..8].copy_from_slice(&len.to_le_bytes());
    hdr
}

async fn send_err(stream: &mut UnixStream, st: &Status) -> std::io::Result<()> {
    let msg = st.message().as_bytes();
    let msg = &msg[..msg.len().min(60 * 1024)];
    let hdr = encode_frame_hdr(FRAME_ERR, st.code() as u8, msg.len() as u32);
    let bufs = [IoSlice::new(&hdr), IoSlice::new(msg)];
    write_all_vectored(stream, &bufs).await
}

async fn send_meta(stream: &mut UnixStream, meta: &pb::ObjectMeta) -> std::io::Result<()> {
    let encoded = meta.encode_to_vec();
    let hdr = encode_frame_hdr(FRAME_META, 0, encoded.len() as u32);
    let bufs = [IoSlice::new(&hdr), IoSlice::new(&encoded)];
    write_all_vectored(stream, &bufs).await
}

/// Writes all slices in `bufs` to `stream` using scatter-gather `writev`.
async fn write_all_vectored(stream: &mut UnixStream, bufs: &[IoSlice<'_>]) -> std::io::Result<()> {
    let mut idx = 0;
    let mut off = 0usize;
    while idx < bufs.len() {
        // Skip empty slices.
        if off >= bufs[idx].len() {
            idx += 1;
            off = 0;
            continue;
        }
        let mut iovs = [IoSlice::new(&[]); MAX_IOV_SLICES];
        let mut count = 0;
        iovs[0] = IoSlice::new(&bufs[idx][off..]);
        count += 1;
        let mut j = idx + 1;
        while j < bufs.len() && count < MAX_IOV_SLICES {
            if !bufs[j].is_empty() {
                iovs[count] = bufs[j];
                count += 1;
            }
            j += 1;
        }
        let mut n = stream.write_vectored(&iovs[..count]).await?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "write_vectored returned 0",
            ));
        }
        while n > 0 && idx < bufs.len() {
            let rem = bufs[idx].len() - off;
            if n >= rem {
                n -= rem;
                idx += 1;
                off = 0;
            } else {
                off += n;
                n = 0;
            }
        }
    }
    Ok(())
}

/// Writes a single `FRAME_RAW_DATA` or `FRAME_RAW_DATA_EOF` header followed by all `parts`
/// using `writev` with zero intermediate payload copies.
async fn write_raw_chunk(
    stream: &mut UnixStream,
    frame_type: u8,
    total_len: usize,
    parts: &[Bytes],
) -> std::io::Result<()> {
    let hdr = encode_frame_hdr(frame_type, 0, total_len as u32);
    // Fast path when all slices fit in one stack array.
    if parts.len() + 1 <= MAX_IOV_SLICES {
        let mut iovs = [IoSlice::new(&[]); MAX_IOV_SLICES];
        iovs[0] = IoSlice::new(&hdr);
        for (i, p) in parts.iter().enumerate() {
            iovs[i + 1] = IoSlice::new(p);
        }
        return write_all_vectored(stream, &iovs[..parts.len() + 1]).await;
    }
    let mut iovs = Vec::with_capacity(parts.len() + 1);
    iovs.push(IoSlice::new(&hdr));
    for p in parts {
        iovs.push(IoSlice::new(p));
    }
    write_all_vectored(stream, &iovs).await
}

/// Streams a `ReadObjectResponse` over raw UDS using coalesced `writev` batches.
async fn pump_raw(
    stream: &mut UnixStream,
    mut resp: ReadObjectResponse,
    batch_bytes: usize,
) -> std::io::Result<()> {
    let target = batch_bytes.max(64 * 1024);
    let mut parts: Vec<Bytes> = Vec::with_capacity(64);
    let mut buffered = 0usize;
    loop {
        match resp.next().await {
            Some(Ok(b)) => {
                if b.is_empty() {
                    continue;
                }
                buffered += b.len();
                parts.push(b);
                if buffered >= target {
                    write_raw_chunk(stream, FRAME_RAW_DATA, buffered, &parts).await?;
                    parts.clear();
                    buffered = 0;
                }
            }
            Some(Err(e)) => {
                if buffered > 0 {
                    write_raw_chunk(stream, FRAME_RAW_DATA, buffered, &parts).await?;
                    parts.clear();
                }
                send_err(stream, &to_status(e)).await?;
                return Ok(());
            }
            None => {
                if buffered > 0 {
                    write_raw_chunk(stream, FRAME_RAW_DATA_EOF, buffered, &parts).await?;
                } else {
                    let hdr = encode_frame_hdr(FRAME_EOF, 0, 0);
                    stream.write_all(&hdr).await?;
                }
                return Ok(());
            }
        }
    }
}

/// Streams a `ReadObjectResponse` into a pre-mapped `ShmPool` lane with pipelined
/// multi-slot credit flow control and responsive client cancellation (`CTRL_CANCEL`).
///
/// On every terminal path (`FRAME_SHM_DATA_EOF`, `FRAME_EOF`, `FRAME_ERR`, `FRAME_CANCEL_ACK`),
/// `guard` is published and dropped strictly BEFORE writing the terminal frame to `stream`,
/// establishing a happens-before edge so a client reusing `lane_id` on another pooled socket
/// after observing EOF never races with `LaneGuard::drop`.
async fn pump_shm(
    stream: &mut UnixStream,
    mut resp: ReadObjectResponse,
    guard: LaneGuard,
) -> std::io::Result<()> {
    let slots = guard.slots_per_lane();
    let slot_size = guard.slot_size();
    let mut free_slots = slots;
    let mut cur_slot = 0usize;
    let mut written = 0usize;
    let mut pending: Bytes = Bytes::new();
    let mut ctrl_buf = [0u8; 32];

    loop {
        // Ensure we have a free slot before writing into `cur_slot`.
        while free_slots == 0 {
            let n = stream.read(&mut ctrl_buf).await?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "client closed shm lane",
                ));
            }
            for &b in &ctrl_buf[..n] {
                if b == CTRL_ACK {
                    free_slots += 1;
                } else if b == CTRL_CANCEL {
                    drop(resp);
                    drop(guard);
                    let hdr = encode_frame_hdr(FRAME_CANCEL_ACK, 0, 0);
                    stream.write_all(&hdr).await?;
                    return Ok(());
                }
            }
        }

        // First drain any leftover `pending` slice from an oversized GCS chunk.
        if !pending.is_empty() {
            let take = pending.len().min(slot_size - written);
            if let Err(e) = guard.write_slot(cur_slot, written, &pending[..take]) {
                drop(guard);
                send_err(stream, &Status::internal(e)).await?;
                return Ok(());
            }
            pending.advance(take);
            written += take;
            if written == slot_size {
                guard.publish();
                let hdr = encode_frame_hdr(FRAME_SHM_DATA, cur_slot as u8, written as u32);
                stream.write_all(&hdr).await?;
                free_slots -= 1;
                cur_slot = (cur_slot + 1) % slots;
                written = 0;
            }
            continue;
        }

        // Fetch next chunk from GCS while also watching for early client ACKs / CANCEL.
        tokio::select! {
            biased;
            ctrl = stream.read(&mut ctrl_buf) => {
                let n = ctrl?;
                if n == 0 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "client closed shm lane",
                    ));
                }
                for &b in &ctrl_buf[..n] {
                    if b == CTRL_ACK {
                        free_slots += 1;
                    } else if b == CTRL_CANCEL {
                        drop(resp);
                        drop(guard);
                        let hdr = encode_frame_hdr(FRAME_CANCEL_ACK, 0, 0);
                        stream.write_all(&hdr).await?;
                        return Ok(());
                    }
                }
            }
            item = resp.next() => {
                match item {
                    Some(Ok(b)) => {
                        if b.is_empty() {
                            continue;
                        }
                        let take = b.len().min(slot_size - written);
                        if let Err(e) = guard.write_slot(cur_slot, written, &b[..take]) {
                            drop(guard);
                            send_err(stream, &Status::internal(e)).await?;
                            return Ok(());
                        }
                        written += take;
                        if take < b.len() {
                            pending = b.slice(take..);
                        }
                        if written == slot_size {
                            guard.publish();
                            let hdr = encode_frame_hdr(FRAME_SHM_DATA, cur_slot as u8, written as u32);
                            stream.write_all(&hdr).await?;
                            free_slots -= 1;
                            cur_slot = (cur_slot + 1) % slots;
                            written = 0;
                        }
                    }
                    Some(Err(e)) => {
                        if written > 0 {
                            guard.publish();
                            drop(guard);
                            let hdr = encode_frame_hdr(FRAME_SHM_DATA, cur_slot as u8, written as u32);
                            stream.write_all(&hdr).await?;
                        } else {
                            drop(guard);
                        }
                        send_err(stream, &to_status(e)).await?;
                        return Ok(());
                    }
                    None => {
                        if written > 0 {
                            guard.publish();
                            drop(guard);
                            let hdr = encode_frame_hdr(FRAME_SHM_DATA_EOF, cur_slot as u8, written as u32);
                            stream.write_all(&hdr).await?;
                        } else {
                            drop(guard);
                            let hdr = encode_frame_hdr(FRAME_EOF, 0, 0);
                            stream.write_all(&hdr).await?;
                        }
                        return Ok(());
                    }
                }
            }
        }
    }
}

struct ReadObjParams {
    offset: i64,
    length: i64,
    generation: i64,
    if_gen_match: Option<i64>,
    transport: i32,
    batch_bytes: usize,
    bucket: String,
    object: String,
    session: String,
    pool_id: u64,
    lane_id: u32,
}

fn parse_read_obj(buf: &[u8], with_shm: bool) -> Result<ReadObjParams, Status> {
    let fixed = if with_shm { 56 } else { 44 };
    if buf.len() < fixed {
        return Err(Status::invalid_argument("short ReadObject header"));
    }
    let offset = i64::from_le_bytes(buf[0..8].try_into().unwrap());
    let length = i64::from_le_bytes(buf[8..16].try_into().unwrap());
    let generation = i64::from_le_bytes(buf[16..24].try_into().unwrap());
    let raw_igm = i64::from_le_bytes(buf[24..32].try_into().unwrap());
    let if_gen_match = if raw_igm == i64::MIN {
        None
    } else {
        Some(raw_igm)
    };
    let transport = buf[32] as i32;
    let bucket_len = u16::from_le_bytes(buf[34..36].try_into().unwrap()) as usize;
    let object_len = u16::from_le_bytes(buf[36..38].try_into().unwrap()) as usize;
    let session_len = u16::from_le_bytes(buf[38..40].try_into().unwrap()) as usize;
    let batch_bytes = u32::from_le_bytes(buf[40..44].try_into().unwrap()) as usize;
    let (pool_id, lane_id) = if with_shm {
        (
            u64::from_le_bytes(buf[44..52].try_into().unwrap()),
            u32::from_le_bytes(buf[52..56].try_into().unwrap()),
        )
    } else {
        (0, 0)
    };
    let need = fixed + bucket_len + object_len + session_len;
    if buf.len() < need {
        return Err(Status::invalid_argument("truncated ReadObject strings"));
    }
    let mut cur = fixed;
    let bucket = std::str::from_utf8(&buf[cur..cur + bucket_len])
        .map_err(|_| Status::invalid_argument("invalid bucket utf8"))?
        .to_string();
    cur += bucket_len;
    let object = std::str::from_utf8(&buf[cur..cur + object_len])
        .map_err(|_| Status::invalid_argument("invalid object utf8"))?
        .to_string();
    cur += object_len;
    let session = std::str::from_utf8(&buf[cur..cur + session_len])
        .map_err(|_| Status::invalid_argument("invalid session utf8"))?
        .to_string();
    Ok(ReadObjParams {
        offset,
        length,
        generation,
        if_gen_match,
        transport,
        batch_bytes,
        bucket,
        object,
        session,
        pool_id,
        lane_id,
    })
}

async fn open_read_object(
    svc: &GcsCoreService,
    p: &ReadObjParams,
    uid: u32,
    pid: i32,
) -> Result<(pb::ObjectMeta, ReadObjectResponse), Status> {
    let (storage, _) = svc.pick_session(Some(&p.session), uid, pid).await?;
    let range = read_range(p.offset, p.length);
    let bucket = bucket_name(&p.bucket);
    if svc.use_grpc(p.transport) {
        let mut open = storage.open_object(bucket, p.object.clone());
        if p.generation > 0 {
            open = open.set_generation(p.generation);
        }
        if let Some(g) = p.if_gen_match.filter(|&g| g >= 0) {
            open = open.set_if_generation_match(g);
        }
        let (desc, resp) = open
            .send_and_read(range.unwrap_or_else(|| ReadRange::offset(0)))
            .await
            .map_err(to_status)?;
        let meta = meta_from_object(&desc.object());
        Ok((meta, resp))
    } else {
        let mut rd = storage.read_object(bucket, p.object.clone());
        if let Some(range) = range {
            rd = rd.set_read_range(range);
        }
        if p.generation > 0 {
            rd = rd.set_generation(p.generation);
        }
        if let Some(g) = p.if_gen_match.filter(|&g| g >= 0) {
            rd = rd.set_if_generation_match(g);
        }
        let resp = rd.send().await.map_err(to_status)?;
        let meta = meta_from_highlights(&resp.object());
        Ok((meta, resp))
    }
}

fn lock_shm_lane(
    svc: &GcsCoreService,
    pool_id: u64,
    lane_id: u32,
    uid: u32,
    pid: i32,
) -> Result<LaneGuard, Status> {
    let pool = svc
        .shm_pools()
        .get(pool_id)
        .ok_or_else(|| Status::not_found("unknown shm pool"))?;
    if uid != u32::MAX && (pool.peer_uid != uid || (pool.peer_pid > 0 && pool.peer_pid != pid)) {
        return Err(Status::permission_denied(
            "shm pool is bound to another process",
        ));
    }
    pool.try_lock_lane(lane_id as usize)
        .ok_or_else(|| Status::failed_precondition("shm lane invalid or busy"))
}

async fn handle_conn(
    mut stream: UnixStream,
    svc: GcsCoreService,
    uid: u32,
    pid: i32,
) -> std::io::Result<()> {
    let mut req_buf = Vec::with_capacity(256);
    loop {
        // Read first byte; skip any trailing CTRL_ACK (0x01) from a prior completed SHM read,
        // and reply immediately to any late CTRL_CANCEL (0xFF).
        let mut first = [0u8; 1];
        let op = loop {
            match stream.read_exact(&mut first).await {
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(()),
                Err(e) => return Err(e),
            }
            if first[0] == CTRL_ACK {
                continue;
            }
            if first[0] == CTRL_CANCEL {
                let hdr = encode_frame_hdr(FRAME_CANCEL_ACK, 0, 0);
                stream.write_all(&hdr).await?;
                continue;
            }
            break first[0];
        };

        let mut rest_hdr = [0u8; 5];
        stream.read_exact(&mut rest_hdr).await?;
        let payload_len = u32::from_le_bytes(rest_hdr[1..5].try_into().unwrap()) as usize;
        if payload_len > MAX_REQ_PAYLOAD {
            send_err(
                &mut stream,
                &Status::invalid_argument("request payload too large"),
            )
            .await?;
            return Ok(());
        }
        req_buf.resize(payload_len, 0);
        if payload_len > 0 {
            stream.read_exact(&mut req_buf).await?;
        }
        svc.shared().touch();

        match op {
            OP_ALLOC_SHM_POOL => {
                if payload_len < 12 {
                    let mut reply = [0u8; 24];
                    reply[0..4].copy_from_slice(&1u32.to_le_bytes());
                    let _ = stream.write_all(&reply).await;
                    return Ok(());
                }
                let num_lanes = u32::from_le_bytes(req_buf[0..4].try_into().unwrap()) as usize;
                let slots_per_lane = u32::from_le_bytes(req_buf[4..8].try_into().unwrap()) as usize;
                let slot_size = u32::from_le_bytes(req_buf[8..12].try_into().unwrap()) as usize;
                let pools = svc.shm_pools();
                match pools.create(num_lanes, slots_per_lane, slot_size, uid, pid) {
                    Ok(pool) => {
                        let mut reply = [0u8; 24];
                        reply[0..4].copy_from_slice(&0u32.to_le_bytes());
                        reply[4..12].copy_from_slice(&pool.id.to_le_bytes());
                        reply[12..20].copy_from_slice(&(pool.total_size as u64).to_le_bytes());
                        reply[20..24].copy_from_slice(&(pool.slot_size as u32).to_le_bytes());
                        #[cfg(unix)]
                        {
                            use std::os::unix::io::AsRawFd;
                            if let Err(e) = send_fd(stream.as_raw_fd(), pool.raw_fd(), &reply) {
                                pools.remove(pool.id);
                                return Err(e);
                            }
                        }
                        // Hold this control connection open until the client closes it (or crashes).
                        let mut b = [0u8; 1];
                        let _ = stream.read(&mut b).await;
                        let id = pool.id;
                        drop(pool);
                        pools.remove(id);
                        return Ok(());
                    }
                    Err(e) => {
                        tracing::warn!("shm pool alloc failed: {e}");
                        let mut reply = [0u8; 24];
                        reply[0..4].copy_from_slice(&1u32.to_le_bytes());
                        let _ = stream.write_all(&reply).await;
                        return Ok(());
                    }
                }
            }
            OP_READ_RANGE_RAW => {
                if payload_len < 28 {
                    send_err(&mut stream, &Status::invalid_argument("short ReadRange")).await?;
                    continue;
                }
                let handle = u64::from_le_bytes(req_buf[0..8].try_into().unwrap());
                let offset = i64::from_le_bytes(req_buf[8..16].try_into().unwrap());
                let length = i64::from_le_bytes(req_buf[16..24].try_into().unwrap());
                let batch = u32::from_le_bytes(req_buf[24..28].try_into().unwrap());
                let desc = match svc.get_handle(handle, uid, pid) {
                    Ok(d) => d,
                    Err(st) => {
                        send_err(&mut stream, &st).await?;
                        continue;
                    }
                };
                let range = read_range(offset, length).unwrap_or_else(|| ReadRange::offset(0));
                let resp = desc.read_range(range).await;
                let batch_bytes = svc.chunk(batch);
                pump_raw(&mut stream, resp, batch_bytes).await?;
            }
            OP_READ_OBJECT_RAW => {
                let p = match parse_read_obj(&req_buf, false) {
                    Ok(p) => p,
                    Err(st) => {
                        send_err(&mut stream, &st).await?;
                        continue;
                    }
                };
                match open_read_object(&svc, &p, uid, pid).await {
                    Ok((meta, resp)) => {
                        send_meta(&mut stream, &meta).await?;
                        let batch_bytes = svc.chunk(p.batch_bytes as u32);
                        pump_raw(&mut stream, resp, batch_bytes).await?;
                    }
                    Err(st) => {
                        send_err(&mut stream, &st).await?;
                    }
                }
            }
            OP_READ_RANGE_SHM => {
                if payload_len < 36 {
                    send_err(&mut stream, &Status::invalid_argument("short ReadRangeShm"))
                        .await?;
                    continue;
                }
                let handle = u64::from_le_bytes(req_buf[0..8].try_into().unwrap());
                let offset = i64::from_le_bytes(req_buf[8..16].try_into().unwrap());
                let length = i64::from_le_bytes(req_buf[16..24].try_into().unwrap());
                let pool_id = u64::from_le_bytes(req_buf[24..32].try_into().unwrap());
                let lane_id = u32::from_le_bytes(req_buf[32..36].try_into().unwrap());
                let desc = match svc.get_handle(handle, uid, pid) {
                    Ok(d) => d,
                    Err(st) => {
                        send_err(&mut stream, &st).await?;
                        continue;
                    }
                };
                let guard = match lock_shm_lane(&svc, pool_id, lane_id, uid, pid) {
                    Ok(g) => g,
                    Err(st) => {
                        send_err(&mut stream, &st).await?;
                        continue;
                    }
                };
                let range = read_range(offset, length).unwrap_or_else(|| ReadRange::offset(0));
                let resp = desc.read_range(range).await;
                pump_shm(&mut stream, resp, guard).await?;
            }
            OP_READ_OBJECT_SHM => {
                let p = match parse_read_obj(&req_buf, true) {
                    Ok(p) => p,
                    Err(st) => {
                        send_err(&mut stream, &st).await?;
                        continue;
                    }
                };
                let guard = match lock_shm_lane(&svc, p.pool_id, p.lane_id, uid, pid) {
                    Ok(g) => g,
                    Err(st) => {
                        send_err(&mut stream, &st).await?;
                        continue;
                    }
                };
                match open_read_object(&svc, &p, uid, pid).await {
                    Ok((meta, resp)) => {
                        send_meta(&mut stream, &meta).await?;
                        pump_shm(&mut stream, resp, guard).await?;
                    }
                    Err(st) => {
                        drop(guard);
                        send_err(&mut stream, &st).await?;
                    }
                }
            }
            _ => {
                send_err(&mut stream, &Status::unimplemented("unknown dataplane op")).await?;
                return Ok(());
            }
        }
    }
}

struct ActiveConnGuard(Arc<Shared>);

impl Drop for ActiveConnGuard {
    fn drop(&mut self) {
        self.0.active_conns.fetch_sub(1, Ordering::Relaxed);
        self.0.last_rpc.store(now_ms(), Ordering::Relaxed);
    }
}

/// Serves the high-throughput binary data plane on an already-bound `<socket>.data` listener.
pub async fn serve_with_listener(
    listener: tokio::net::UnixListener,
    svc: GcsCoreService,
    shared: Arc<Shared>,
    peer_uid_check: bool,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    // SAFETY: `getuid()` is always safe to call and cannot fail.
    let my_uid = unsafe { libc::getuid() };
    loop {
        let (stream, _) = listener.accept().await?;
        let (peer_uid, peer_pid) = match stream.peer_cred() {
            Ok(c) => {
                if peer_uid_check && c.uid() != my_uid {
                    tracing::warn!(
                        "rejecting .data connection from foreign uid {} != {}",
                        c.uid(),
                        my_uid
                    );
                    continue;
                }
                (c.uid(), c.pid().unwrap_or(0))
            }
            Err(e) => {
                if peer_uid_check {
                    tracing::warn!("rejecting .data connection without peer_cred: {e}");
                    continue;
                }
                (u32::MAX, 0)
            }
        };
        #[cfg(unix)]
        // SAFETY: valid open socket fd and `c_int` buffer size.
        unsafe {
            use std::os::unix::io::AsRawFd;
            let fd = stream.as_raw_fd();
            let sz: libc::c_int = 4 * 1024 * 1024;
            let _ = libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_SNDBUF,
                &sz as *const _ as *const libc::c_void,
                std::mem::size_of_val(&sz) as libc::socklen_t,
            );
            let _ = libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_RCVBUF,
                &sz as *const _ as *const libc::c_void,
                std::mem::size_of_val(&sz) as libc::socklen_t,
            );
        }
        shared.active_conns.fetch_add(1, Ordering::Relaxed);
        shared.last_rpc.store(now_ms(), Ordering::Relaxed);
        let guard = ActiveConnGuard(shared.clone());
        let svc_c = svc.clone();
        tokio::spawn(async move {
            let _guard = guard;
            if let Err(e) = handle_conn(stream, svc_c, peer_uid, peer_pid).await
                && e.kind() != std::io::ErrorKind::BrokenPipe
                && e.kind() != std::io::ErrorKind::ConnectionReset
                && e.kind() != std::io::ErrorKind::UnexpectedEof
            {
                tracing::debug!("dataplane conn ended: {e}");
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_read_obj_roundtrip_and_bounds() {
        let mut buf = vec![0u8; 56];
        buf[0..8].copy_from_slice(&123i64.to_le_bytes());
        buf[8..16].copy_from_slice(&456i64.to_le_bytes());
        buf[16..24].copy_from_slice(&7i64.to_le_bytes());
        buf[24..32].copy_from_slice(&i64::MIN.to_le_bytes());
        buf[32] = 1; // JSON
        buf[34..36].copy_from_slice(&3u16.to_le_bytes());
        buf[36..38].copy_from_slice(&4u16.to_le_bytes());
        buf[38..40].copy_from_slice(&0u16.to_le_bytes());
        buf[40..44].copy_from_slice(&1048576u32.to_le_bytes());
        buf[44..52].copy_from_slice(&99u64.to_le_bytes());
        buf[52..56].copy_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(b"bktname");

        let p = parse_read_obj(&buf, true).expect("parse with shm");
        assert_eq!(p.offset, 123);
        assert_eq!(p.length, 456);
        assert_eq!(p.generation, 7);
        assert_eq!(p.if_gen_match, None);
        assert_eq!(p.transport, 1);
        assert_eq!(p.bucket, "bkt");
        assert_eq!(p.object, "name");
        assert_eq!(p.pool_id, 99);
        assert_eq!(p.lane_id, 5);

        assert!(parse_read_obj(&buf[..10], false).is_err());
        assert!(parse_read_obj(&buf[..58], true).is_err());
    }
}
