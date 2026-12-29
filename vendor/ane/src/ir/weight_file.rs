use std::collections::HashMap;

use crate::ir::WeightBlob;

const ALIGNMENT: usize = 64;
const SENTINEL: u32 = 0xDEAD_BEEF;
const VERSION: u32 = 2;

pub struct WeightFile {
    bytes: Vec<u8>,
    count: u32,
    records: HashMap<WeightBlob, u64>,
}

impl Default for WeightFile {
    fn default() -> Self {
        let mut bytes = vec![0; ALIGNMENT];
        bytes[4..8].copy_from_slice(&VERSION.to_le_bytes());
        Self {
            bytes,
            count: 0,
            records: HashMap::new(),
        }
    }
}

impl WeightFile {
    pub fn add(&mut self, blob: &WeightBlob) -> u64 {
        if let Some(record) = self.records.get(blob) {
            return *record;
        }
        let record = self.bytes.len();
        let data = record + ALIGNMENT;
        let mut header = [0; ALIGNMENT];
        header[0..4].copy_from_slice(&SENTINEL.to_le_bytes());
        header[4..8].copy_from_slice(&(blob.data_type() as u32).to_le_bytes());
        header[8..16].copy_from_slice(&(blob.bytes().len() as u64).to_le_bytes());
        header[16..24].copy_from_slice(&(data as u64).to_le_bytes());
        self.bytes.extend_from_slice(&header);
        self.bytes.extend_from_slice(blob.bytes());
        self.bytes
            .resize(self.bytes.len().next_multiple_of(ALIGNMENT), 0);
        self.count += 1;
        self.bytes[0..4].copy_from_slice(&self.count.to_le_bytes());
        self.records.insert(blob.clone(), record as u64);
        record as u64
    }

    pub fn into_bytes(self) -> Vec<u8> {
        if self.count == 0 {
            Vec::new()
        } else {
            self.bytes
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WeightDataType;
    use std::hash::{BuildHasher, RandomState};

    #[test]
    fn matching_samples_do_not_alias_distinct_payloads() {
        let blob =
            |bytes: Vec<u8>| WeightBlob::from_bytes(bytes, 4096, WeightDataType::UInt8).unwrap();
        let mut bytes = vec![0; 4096];
        let first = blob(bytes.clone());
        bytes[128] = 1;
        let second = blob(bytes.clone());
        let state = RandomState::new();
        assert_eq!(state.hash_one(&first), state.hash_one(&second));
        let mut file = WeightFile::default();
        assert_eq!(file.add(&first), 64);
        assert_eq!(file.add(&second), 4224);
        assert_eq!(file.add(&blob(bytes)), 4224);
        assert_eq!(file.add(&first), 64);
        let data = file.into_bytes();
        assert_eq!(&data[..4], &2u32.to_le_bytes());
        assert_eq!(data[64 + 64 + 128], 0);
        assert_eq!(data[4224 + 64 + 128], 1);
    }
}
