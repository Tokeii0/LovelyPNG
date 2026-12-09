use crate::types::{ChunkId, ChunkType, CoreError, IhdrInfo, PngChunk, PngDocument, PNG_SIGNATURE};

/// Computes the standard IEEE 802.3 CRC-32 over a chunk's 4-byte type and payload bytes.
pub fn compute_crc(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(chunk_type);
    hasher.update(data);
    hasher.finalize()
}

impl PngDocument {
    /// Parses a byte buffer into a byte-exact `PngDocument`.
    ///
    /// This parser is intentionally fault-tolerant for forensics and chunk-editing workflows:
    /// - Invalid PNG signatures are preserved with `signature_valid = false`.
    /// - Bad chunk CRCs are preserved with `crc_valid = false`.
    /// - Missing `IEND` chunks do not fail parsing.
    /// - Bytes remaining after `IEND`, or a truncated trailing chunk, are preserved verbatim in
    ///   `trailing_data` so `to_bytes()` reproduces the original input byte-for-byte.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        if bytes.is_empty() {
            return Err(CoreError::EmptyInput);
        }
        if bytes.len() < 8 {
            return Err(CoreError::TooShort {
                expected: 8,
                actual: bytes.len(),
            });
        }

        let mut signature = [0u8; 8];
        signature.copy_from_slice(&bytes[0..8]);
        let signature_valid = signature == PNG_SIGNATURE;

        let mut doc = Self {
            signature,
            signature_valid,
            chunks: Vec::new(),
            trailing_data: Vec::new(),
            next_chunk_id: 1,
        };

        let mut offset = 8usize;
        while offset < bytes.len() {
            if bytes.len() - offset < 12 {
                // Truncated header/CRC at end of file; keep verbatim in trailing_data.
                doc.trailing_data.extend_from_slice(&bytes[offset..]);
                break;
            }

            let data_len = u32::from_be_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]) as usize;

            let total_chunk_len = match data_len.checked_add(12) {
                Some(v) => v,
                None => {
                    doc.trailing_data.extend_from_slice(&bytes[offset..]);
                    break;
                }
            };

            let chunk_end = match offset.checked_add(total_chunk_len) {
                Some(end) if end <= bytes.len() => end,
                _ => {
                    // Truncated chunk payload or CRC; preserve verbatim so round-trip is byte-exact.
                    doc.trailing_data.extend_from_slice(&bytes[offset..]);
                    break;
                }
            };

            let type_bytes = [
                bytes[offset + 4],
                bytes[offset + 5],
                bytes[offset + 6],
                bytes[offset + 7],
            ];
            let chunk_type = ChunkType(type_bytes);
            let data_start = offset + 8;
            let data_end = data_start + data_len;
            let data = bytes[data_start..data_end].to_vec();

            let crc = u32::from_be_bytes([
                bytes[data_end],
                bytes[data_end + 1],
                bytes[data_end + 2],
                bytes[data_end + 3],
            ]);
            let expected_crc = compute_crc(&type_bytes, &data);
            let crc_valid = crc == expected_crc;

            let id = doc.alloc_chunk_id();
            doc.chunks.push(PngChunk {
                id,
                chunk_type,
                data,
                crc,
                crc_valid,
                original_offset: offset,
            });

            offset = chunk_end;

            if chunk_type.0.eq_ignore_ascii_case(b"IEND") {
                if offset < bytes.len() {
                    doc.trailing_data.extend_from_slice(&bytes[offset..]);
                }
                break;
            }
        }

        Ok(doc)
    }

    /// Serializes the document back into PNG bytes, preserving exact stored signature,
    /// chunk order, chunk payloads, stored CRCs (including invalid ones), and trailing bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.total_byte_size());
        out.extend_from_slice(&self.signature);
        for chunk in &self.chunks {
            let len = chunk.data.len() as u32;
            out.extend_from_slice(&len.to_be_bytes());
            out.extend_from_slice(&chunk.chunk_type.0);
            out.extend_from_slice(&chunk.data);
            out.extend_from_slice(&chunk.crc.to_be_bytes());
        }
        out.extend_from_slice(&self.trailing_data);
        out
    }

    /// Creates a new `PngChunk` with a fresh `ChunkId` and valid CRC, without inserting it yet.
    pub fn make_chunk(&mut self, chunk_type: ChunkType, data: Vec<u8>) -> PngChunk {
        let id = self.alloc_chunk_id();
        let crc = compute_crc(&chunk_type.0, &data);
        PngChunk {
            id,
            chunk_type,
            data,
            crc,
            crc_valid: true,
            original_offset: 0,
        }
    }

    /// Restores the standard 8-byte PNG file signature.
    pub fn fix_signature(&mut self) {
        self.signature = PNG_SIGNATURE;
        self.signature_valid = true;
    }

    /// Recalculates and stores the valid CRC-32 for a single chunk.
    pub fn recalc_chunk_crc(&mut self, id: ChunkId) -> Result<u32, CoreError> {
        let chunk = self
            .chunk_by_id_mut(id)
            .ok_or(CoreError::ChunkNotFound(id))?;
        let crc = compute_crc(&chunk.chunk_type.0, &chunk.data);
        chunk.crc = crc;
        chunk.crc_valid = true;
        Ok(crc)
    }

    /// Recalculates CRCs for every chunk in the document.
    /// Returns the number of chunks whose CRC or validity status was repaired.
    pub fn recalc_all_crcs(&mut self) -> usize {
        let mut fixed = 0usize;
        for chunk in &mut self.chunks {
            let expected = compute_crc(&chunk.chunk_type.0, &chunk.data);
            if chunk.crc != expected || !chunk.crc_valid {
                chunk.crc = expected;
                chunk.crc_valid = true;
                fixed += 1;
            }
        }
        fixed
    }

    /// Inserts a new chunk with a valid computed CRC at `index` (`0..=self.chunks.len()`).
    pub fn insert_chunk(
        &mut self,
        index: usize,
        chunk_type: ChunkType,
        data: Vec<u8>,
    ) -> Result<ChunkId, CoreError> {
        if index > self.chunks.len() {
            return Err(CoreError::IndexOutOfBounds {
                index,
                len: self.chunks.len(),
            });
        }
        let chunk = self.make_chunk(chunk_type, data);
        let id = chunk.id;
        self.chunks.insert(index, chunk);
        Ok(id)
    }

    /// Removes and returns the chunk with the given `ChunkId`.
    pub fn remove_chunk(&mut self, id: ChunkId) -> Result<PngChunk, CoreError> {
        let idx = self
            .chunk_index_by_id(id)
            .ok_or(CoreError::ChunkNotFound(id))?;
        Ok(self.chunks.remove(idx))
    }

    /// Duplicates the chunk with `id` and inserts the copy immediately after it.
    pub fn duplicate_chunk(&mut self, id: ChunkId) -> Result<ChunkId, CoreError> {
        let idx = self
            .chunk_index_by_id(id)
            .ok_or(CoreError::ChunkNotFound(id))?;
        let src = self.chunks[idx].clone();
        let new_id = self.alloc_chunk_id();
        let copy = PngChunk {
            id: new_id,
            chunk_type: src.chunk_type,
            data: src.data,
            crc: src.crc,
            crc_valid: src.crc_valid,
            original_offset: src.original_offset,
        };
        self.chunks.insert(idx + 1, copy);
        Ok(new_id)
    }

    /// Moves a chunk from `from_index` to `to_index` within `self.chunks`.
    pub fn move_chunk(&mut self, from_index: usize, to_index: usize) -> Result<(), CoreError> {
        let len = self.chunks.len();
        if from_index >= len {
            return Err(CoreError::IndexOutOfBounds {
                index: from_index,
                len,
            });
        }
        if to_index >= len {
            return Err(CoreError::IndexOutOfBounds {
                index: to_index,
                len,
            });
        }
        if from_index == to_index {
            return Ok(());
        }
        let chunk = self.chunks.remove(from_index);
        self.chunks.insert(to_index, chunk);
        Ok(())
    }

    /// Replaces the payload of `id`. If `recalc_crc` is true, updates `crc` to match;
    /// otherwise keeps the existing `crc` and refreshes `crc_valid`.
    pub fn replace_chunk_data(
        &mut self,
        id: ChunkId,
        new_data: Vec<u8>,
        recalc_crc: bool,
    ) -> Result<(), CoreError> {
        let chunk = self
            .chunk_by_id_mut(id)
            .ok_or(CoreError::ChunkNotFound(id))?;
        chunk.data = new_data;
        let expected = compute_crc(&chunk.chunk_type.0, &chunk.data);
        if recalc_crc {
            chunk.crc = expected;
            chunk.crc_valid = true;
        } else {
            chunk.crc_valid = chunk.crc == expected;
        }
        Ok(())
    }

    /// Patches a single byte in chunk `id`'s payload at `byte_offset`.
    /// When `recalc_crc` is false, this intentionally leaves the old CRC untouched so
    /// users can experiment with CRC errors and repair.
    pub fn patch_chunk_byte(
        &mut self,
        id: ChunkId,
        byte_offset: usize,
        new_value: u8,
        recalc_crc: bool,
    ) -> Result<(), CoreError> {
        let chunk = self
            .chunk_by_id_mut(id)
            .ok_or(CoreError::ChunkNotFound(id))?;
        if byte_offset >= chunk.data.len() {
            return Err(CoreError::IndexOutOfBounds {
                index: byte_offset,
                len: chunk.data.len(),
            });
        }
        chunk.data[byte_offset] = new_value;
        let expected = compute_crc(&chunk.chunk_type.0, &chunk.data);
        if recalc_crc {
            chunk.crc = expected;
            chunk.crc_valid = true;
        } else {
            chunk.crc_valid = chunk.crc == expected;
        }
        Ok(())
    }

    /// Manually sets a chunk's stored CRC (useful for corruption labs) and returns `crc_valid`.
    pub fn set_chunk_crc(&mut self, id: ChunkId, new_crc: u32) -> Result<bool, CoreError> {
        let chunk = self
            .chunk_by_id_mut(id)
            .ok_or(CoreError::ChunkNotFound(id))?;
        chunk.crc = new_crc;
        let expected = compute_crc(&chunk.chunk_type.0, &chunk.data);
        chunk.crc_valid = new_crc == expected;
        Ok(chunk.crc_valid)
    }

    /// Merges all `IDAT` chunks into a single `IDAT` chunk positioned at the first `IDAT`.
    /// Returns `Ok(Some(new_id))` if at least one `IDAT` existed, or `Ok(None)` otherwise.
    pub fn merge_idat_chunks(&mut self) -> Result<Option<ChunkId>, CoreError> {
        let first_idx = match self
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::IDAT)
        {
            Some(idx) => idx,
            None => return Ok(None),
        };

        let total_len: usize = self
            .chunks
            .iter()
            .filter(|c| c.chunk_type == ChunkType::IDAT)
            .map(|c| c.data.len())
            .sum();
        let mut combined = Vec::with_capacity(total_len);
        for chunk in &self.chunks {
            if chunk.chunk_type == ChunkType::IDAT {
                combined.extend_from_slice(&chunk.data);
            }
        }

        self.chunks.retain(|c| c.chunk_type != ChunkType::IDAT);
        let merged = self.make_chunk(ChunkType::IDAT, combined);
        let id = merged.id;
        let insert_at = first_idx.min(self.chunks.len());
        self.chunks.insert(insert_at, merged);
        Ok(Some(id))
    }

    /// Concatenates all `IDAT` data and re-splits it into consecutive `IDAT` chunks of at most
    /// `max_size` bytes each (minimum 1 byte per chunk).
    pub fn split_idat_chunks(&mut self, max_size: usize) -> Result<Vec<ChunkId>, CoreError> {
        if max_size == 0 {
            return Err(CoreError::InvalidChunkData(
                "max_size for split_idat_chunks must be > 0".to_string(),
            ));
        }

        let first_idx = match self
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::IDAT)
        {
            Some(idx) => idx,
            None => return Err(CoreError::MissingIdat),
        };

        let mut combined = Vec::new();
        for chunk in &self.chunks {
            if chunk.chunk_type == ChunkType::IDAT {
                combined.extend_from_slice(&chunk.data);
            }
        }

        self.chunks.retain(|c| c.chunk_type != ChunkType::IDAT);
        let insert_at = first_idx.min(self.chunks.len());

        let mut new_ids = Vec::new();
        if combined.is_empty() {
            let chunk = self.make_chunk(ChunkType::IDAT, Vec::new());
            new_ids.push(chunk.id);
            self.chunks.insert(insert_at, chunk);
        } else {
            let mut new_chunks = Vec::with_capacity(combined.len().div_ceil(max_size));
            for slice in combined.chunks(max_size) {
                let chunk = self.make_chunk(ChunkType::IDAT, slice.to_vec());
                new_ids.push(chunk.id);
                new_chunks.push(chunk);
            }
            for (offset, chunk) in new_chunks.into_iter().enumerate() {
                self.chunks.insert(insert_at + offset, chunk);
            }
        }

        Ok(new_ids)
    }

    /// Removes and returns any hidden bytes stored after `IEND`.
    pub fn strip_trailing_data(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.trailing_data)
    }

    /// Exports a single chunk as raw PNG wire bytes (`[len:4][type:4][data][crc:4]`).
    pub fn export_chunk_bytes(&self, id: ChunkId) -> Result<Vec<u8>, CoreError> {
        let chunk = self.chunk_by_id(id).ok_or(CoreError::ChunkNotFound(id))?;
        let mut out = Vec::with_capacity(chunk.total_disk_len());
        out.extend_from_slice(&(chunk.data.len() as u32).to_be_bytes());
        out.extend_from_slice(&chunk.chunk_type.0);
        out.extend_from_slice(&chunk.data);
        out.extend_from_slice(&chunk.crc.to_be_bytes());
        Ok(out)
    }

    /// Imports a single raw chunk buffer (`[len:4][type:4][data][crc:4]`) at `insert_index`.
    pub fn import_chunk_bytes(
        &mut self,
        raw: &[u8],
        insert_index: usize,
    ) -> Result<ChunkId, CoreError> {
        if insert_index > self.chunks.len() {
            return Err(CoreError::IndexOutOfBounds {
                index: insert_index,
                len: self.chunks.len(),
            });
        }
        if raw.len() < 12 {
            return Err(CoreError::TooShort {
                expected: 12,
                actual: raw.len(),
            });
        }
        let data_len = u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        let expected_len = data_len
            .checked_add(12)
            .ok_or_else(|| CoreError::InvalidChunkData("Chunk length overflow".to_string()))?;
        if raw.len() != expected_len {
            return Err(CoreError::InvalidChunkData(format!(
                "Chunk byte buffer length {} does not match header length {} (+12)",
                raw.len(),
                data_len
            )));
        }
        let type_bytes = [raw[4], raw[5], raw[6], raw[7]];
        let chunk_type = ChunkType(type_bytes);
        let data = raw[8..8 + data_len].to_vec();
        let crc = u32::from_be_bytes([
            raw[8 + data_len],
            raw[9 + data_len],
            raw[10 + data_len],
            raw[11 + data_len],
        ]);
        let crc_valid = crc == compute_crc(&type_bytes, &data);

        let id = self.alloc_chunk_id();
        self.chunks.insert(
            insert_index,
            PngChunk {
                id,
                chunk_type,
                data,
                crc,
                crc_valid,
                original_offset: 0,
            },
        );
        Ok(id)
    }

    /// Parses the first `IHDR` chunk in the document, if present and valid.
    pub fn parse_ihdr(&self) -> Option<IhdrInfo> {
        let ihdr = self.first_chunk(ChunkType::IHDR)?;
        IhdrInfo::from_bytes(&ihdr.data).ok()
    }

    /// Total serialized byte size of the PNG document.
    pub fn total_byte_size(&self) -> usize {
        8usize
            + self
                .chunks
                .iter()
                .map(PngChunk::total_disk_len)
                .sum::<usize>()
            + self.trailing_data.len()
    }

    /// Returns the current serialized byte offset of each chunk in `self.chunks`.
    pub fn current_chunk_offsets(&self) -> Vec<usize> {
        let mut offsets = Vec::with_capacity(self.chunks.len());
        let mut offset = 8usize;
        for chunk in &self.chunks {
            offsets.push(offset);
            offset += chunk.total_disk_len();
        }
        offsets
    }
}
