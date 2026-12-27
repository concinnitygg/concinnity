//! Writes into the shared geometry buffers waiting for the next copy submit:
//! their bytes staged in a [`StagingUploads`] ring, and the region copies that
//! will read them. The backend records and submits the copies.

use alloc::vec::{Drain, Vec};

use crate::render::backend::error::{RenderError, RenderResult};
use crate::render::buffers::staging_uploads::{StageError, StagingUploads};
use crate::render::buffers::upload_ring::UploadBuffer;
use crate::render::scene_state::{GeometryBuffer, GeometryWriter};

/// One region copy out of the staging ring.
pub struct StagedCopy<B> {
    /// The shared buffer the copy writes.
    pub target: GeometryBuffer,
    /// The ring buffer the bytes were placed in, which a later growth may have
    /// replaced.
    pub src: B,
    /// The bytes' offset in `src`.
    pub src_offset: u64,
    /// Where they land in `target`.
    pub dst_offset: u64,
    /// How many bytes to copy.
    pub size: u64,
}

/// The queued copies and the ring their bytes sit in. A clone of `B` keeps the
/// buffer alive, so a queued copy outlives a ring that grew after it.
pub struct GeometryQueue<B> {
    staging: StagingUploads<B>,
    queued: Vec<StagedCopy<B>>,
}

impl<B: UploadBuffer + Clone> GeometryQueue<B> {
    /// An empty queue with no ring yet, whose submits stay in flight
    /// `frames_in_flight + 1` ticks.
    pub fn new(frames_in_flight: usize) -> Self {
        Self {
            staging: StagingUploads::new(frames_in_flight),
            queued: Vec::new(),
        }
    }

    /// The ring and the frame tick its batches retire against.
    pub fn staging(&self) -> &StagingUploads<B> {
        &self.staging
    }

    /// The copies queued since the last submit, in the order they were written.
    pub fn queued(&self) -> &[StagedCopy<B>] {
        &self.queued
    }

    /// Advance the frame tick and release the ring space it retired. Called
    /// after the frame-slot fence wait, which is what proves a submit `depth`
    /// ticks old has retired.
    pub fn begin_frame(&mut self) {
        self.staging.begin_frame();
    }

    /// Size the ring for a stream that may write up to `bytes` in one frame, so
    /// its first burst does not pay for an allocation mid-frame. Never shrinks
    /// it. `create` makes a staging buffer of a given capacity.
    ///
    /// # Errors
    ///
    /// Returns the error from `create` when it fails.
    pub fn reserve(
        &mut self,
        bytes: u64,
        create: impl FnOnce(u64) -> RenderResult<B>,
    ) -> RenderResult<()> {
        self.staging.reserve(bytes, create)
    }

    /// A writer that queues each write, with `create` making a staging buffer
    /// of a given capacity when the ring needs one.
    pub fn writer<'a>(
        &'a mut self,
        create: impl Fn(u64) -> RenderResult<B> + 'a,
    ) -> impl GeometryWriter + 'a {
        QueueWriter {
            queue: self,
            create,
        }
    }

    /// Empty the queue once its copies are submitted, handing them back. The
    /// ring holds their bytes until the submit has retired.
    pub fn submitted(&mut self) -> Drain<'_, StagedCopy<B>> {
        self.staging.seal();
        self.queued.drain(..)
    }

    /// Drop the ring and every queued write.
    pub fn clear(&mut self) {
        self.staging.clear();
        self.queued.clear();
    }
}

struct QueueWriter<'a, B, F> {
    queue: &'a mut GeometryQueue<B>,
    create: F,
}

impl<B, F> GeometryWriter for QueueWriter<'_, B, F>
where
    B: UploadBuffer + Clone,
    F: Fn(u64) -> RenderResult<B>,
{
    fn write(&mut self, buffer: GeometryBuffer, offset: usize, bytes: &[u8]) -> RenderResult<()> {
        let staged = self
            .queue
            .staging
            .stage(bytes, &self.create)
            .map_err(|e| match e {
                StageError::Create(e) => e,
                StageError::Refused => {
                    RenderError::Other("geometry staging: grown ring refused a write".into())
                }
            })?;
        if let Some(staged) = staged {
            self.queue.queued.push(StagedCopy {
                target: buffer,
                src: staged.buffer.clone(),
                src_offset: staged.src_offset,
                dst_offset: offset as u64,
                size: bytes.len() as u64,
            });
        }
        Ok(())
    }

    fn reserve(&mut self, bytes: u64) {
        if let Err(e) = self.queue.reserve(bytes, &self.create) {
            tracing::warn!("mesh streaming: geometry staging reserve failed: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::buffers::staging::{STAGING_ALIGN, STAGING_MIN_CAPACITY};
    use concinnity_core::math::SaturatingFrom;

    // A staging buffer named by its capacity.
    #[derive(Clone, Debug, PartialEq)]
    struct Buffer(u64);

    impl UploadBuffer for Buffer {
        fn write(&self, offset: u64, bytes: &[u8]) {
            assert!(offset + bytes.len() as u64 <= self.0);
        }
    }

    #[expect(
        clippy::unnecessary_wraps,
        reason = "stands in for the GPU buffer allocator, which can fail"
    )]
    fn make(capacity: u64) -> RenderResult<Buffer> {
        Ok(Buffer(capacity))
    }

    #[test]
    fn writes_queue_in_order_and_keep_the_ring_they_were_staged_in() {
        let mut queue = GeometryQueue::new(2);
        let large = alloc::vec![0u8; usize::saturating_from(STAGING_MIN_CAPACITY + 1)];
        let mut writer = queue.writer(make);
        writer.write(GeometryBuffer::Vertex, 64, &[1; 10]).unwrap();
        writer.write(GeometryBuffer::Vertex, 0, &[]).unwrap();
        writer.write(GeometryBuffer::Index, 8, &[2; 4]).unwrap();
        writer.write(GeometryBuffer::Vertex, 128, &large).unwrap();
        drop(writer);
        let grown = queue.staging().capacity();
        let found: Vec<_> = queue
            .submitted()
            .map(|c| (c.target, c.src.0, c.src_offset, c.dst_offset, c.size))
            .collect();
        let first = STAGING_MIN_CAPACITY;
        assert_eq!(
            found,
            [
                (GeometryBuffer::Vertex, first, 0, 64, 10),
                (GeometryBuffer::Index, first, STAGING_ALIGN, 8, 4),
                (GeometryBuffer::Vertex, grown, 0, 128, first + 1),
            ]
        );
        assert!(queue.queued().is_empty());
    }

    #[test]
    fn a_failed_staging_buffer_queues_nothing() {
        let mut queue: GeometryQueue<Buffer> = GeometryQueue::new(2);
        let mut writer = queue.writer(|_| Err(RenderError::Other("oom".into())));
        writer.reserve(16);
        assert!(writer.write(GeometryBuffer::Index, 0, &[0; 4]).is_err());
        drop(writer);
        assert!(queue.queued().is_empty());
        assert_eq!(queue.staging().capacity(), 0);
    }
}
