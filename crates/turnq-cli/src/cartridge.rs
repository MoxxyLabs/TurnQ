//! Patch cartridges: a release that replaces chosen routed experts of a base
//! model. It ships as a tar archive with a manifest and the new bytes, and it
//! is mounted by running a copy of the base file with those bytes written in.

use serde::Deserialize;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const MANIFEST_NAME: &str = "esft_quant_patch.json";
const DATA_NAME: &str = "esft_quant_patch.bin";
const TAR_BLOCK: u64 = 512;
const MAX_MANIFEST_BYTES: u64 = 64 * 1024 * 1024;
const MAX_TAR_ENTRIES: usize = 4096;

#[derive(Deserialize)]
struct Manifest {
    base_core_sha256: String,
    records: Vec<Record>,
}

#[derive(Deserialize)]
struct Record {
    file_pos: u64,
    nbytes: u64,
}

pub(crate) struct Patch {
    archive: PathBuf,
    manifest: Manifest,
    data_offset: u64,
}

impl Patch {
    /// Reads the patch inside `archive`. `None` when the archive holds no patch.
    pub(crate) fn open(archive: &Path) -> Result<Option<Self>, String> {
        let unreadable =
            |error: io::Error| format!("Cannot read cartridge {} ({error}).", archive.display());
        let mut file = File::open(archive).map_err(unreadable)?;
        let mut manifest = None;
        let mut data = None;
        let mut offset = 0u64;
        for _ in 0..MAX_TAR_ENTRIES {
            let mut header = [0u8; TAR_BLOCK as usize];
            file.seek(SeekFrom::Start(offset)).map_err(unreadable)?;
            if file.read_exact(&mut header).is_err() || header.iter().all(|byte| *byte == 0) {
                break;
            }
            if &header[257..262] != b"ustar" {
                if offset == 0 {
                    return Ok(None);
                }
                return Err(format!("Cartridge {} is damaged.", archive.display()));
            }
            let Some(size) = tar_size(&header[124..136]) else {
                return Err(format!("Cartridge {} is damaged.", archive.display()));
            };
            let body = offset + TAR_BLOCK;
            let name = tar_text(&header[..100]);
            let is_file = matches!(header[156], 0 | b'0');
            match name.rsplit('/').next() {
                Some(MANIFEST_NAME) if is_file && size <= MAX_MANIFEST_BYTES => {
                    let mut raw = vec![0u8; size as usize];
                    file.read_exact(&mut raw).map_err(unreadable)?;
                    manifest = Some(serde_json::from_slice::<Manifest>(&raw).map_err(|error| {
                        format!(
                            "Cartridge {} has an invalid manifest ({error}).",
                            archive.display()
                        )
                    })?);
                }
                Some(DATA_NAME) if is_file => data = Some((body, size)),
                _ => {}
            }
            let Some(next) = size
                .div_ceil(TAR_BLOCK)
                .checked_mul(TAR_BLOCK)
                .and_then(|padded| body.checked_add(padded))
            else {
                return Err(format!("Cartridge {} is damaged.", archive.display()));
            };
            offset = next;
        }
        let (Some(manifest), Some((data_offset, data_len))) = (manifest, data) else {
            return Ok(None);
        };
        let total = manifest
            .records
            .iter()
            .try_fold(0u64, |sum, record| sum.checked_add(record.nbytes));
        if total != Some(data_len) {
            return Err(format!(
                "Cartridge {} is damaged: its manifest and its data disagree on size.",
                archive.display()
            ));
        }
        Ok(Some(Self {
            archive: archive.to_path_buf(),
            manifest,
            data_offset,
        }))
    }

    /// SHA-256 of the only base file this patch fits.
    pub(crate) fn base_sha256(&self) -> &str {
        &self.manifest.base_core_sha256
    }

    /// Writes `out` as a copy of `base` with the patch applied. The copy shares
    /// its unchanged blocks with `base` where the file system can do that.
    pub(crate) fn apply(&self, base: &Path, out: &Path) -> Result<(), String> {
        let base_len = fs::metadata(base)
            .map_err(|error| format!("Cannot read {} ({error}).", base.display()))?
            .len();
        if self.manifest.records.iter().any(|record| {
            record
                .file_pos
                .checked_add(record.nbytes)
                .is_none_or(|end| end > base_len)
        }) {
            return Err(format!(
                "The cartridge does not fit {}: it writes past the end of the file.",
                base.display()
            ));
        }
        let partial = out.with_extension("gguf.partial");
        let result = self.write_patched(base, &partial);
        if result.is_err() {
            let _ = fs::remove_file(&partial);
            return result;
        }
        crate::paths::replace_file(&partial, out)
            .map_err(|error| format!("Cannot write {} ({error}).", out.display()))
    }

    fn write_patched(&self, base: &Path, partial: &Path) -> Result<(), String> {
        let failed = |error: io::Error| format!("Cannot write {} ({error}).", partial.display());
        fs::copy(base, partial).map_err(failed)?;
        let mut data = BufReader::with_capacity(
            1 << 20,
            File::open(&self.archive).map_err(|error| {
                format!(
                    "Cannot read cartridge {} ({error}).",
                    self.archive.display()
                )
            })?,
        );
        data.seek(SeekFrom::Start(self.data_offset))
            .map_err(failed)?;
        let mut target = BufWriter::with_capacity(
            1 << 20,
            fs::OpenOptions::new()
                .write(true)
                .open(partial)
                .map_err(failed)?,
        );
        for record in &self.manifest.records {
            target
                .seek(SeekFrom::Start(record.file_pos))
                .map_err(failed)?;
            let copied =
                io::copy(&mut (&mut data).take(record.nbytes), &mut target).map_err(failed)?;
            if copied != record.nbytes {
                return Err(format!(
                    "Cartridge {} ends before its data does.",
                    self.archive.display()
                ));
            }
        }
        target
            .into_inner()
            .map_err(|error| failed(error.into_error()))?
            .sync_all()
            .map_err(failed)
    }
}

fn tar_text(field: &[u8]) -> String {
    let end = field
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(field.len());
    String::from_utf8_lossy(&field[..end]).into_owned()
}

/// A tar size field: octal text, or a binary number when its first bit is set.
fn tar_size(field: &[u8]) -> Option<u64> {
    if field[0] & 0x80 != 0 {
        return field[1..].iter().try_fold(0u64, |size, byte| {
            size.checked_mul(256)?.checked_add(u64::from(*byte))
        });
    }
    let text = tar_text(field);
    let text = text.trim();
    if text.is_empty() {
        return Some(0);
    }
    u64::from_str_radix(text, 8).ok()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn tar_entry(name: &str, content: &[u8]) -> Vec<u8> {
        let mut header = [0u8; TAR_BLOCK as usize];
        header[..name.len()].copy_from_slice(name.as_bytes());
        let size = format!("{:011o}\0", content.len());
        header[124..136].copy_from_slice(size.as_bytes());
        header[156] = b'0';
        header[257..262].copy_from_slice(b"ustar");
        let mut entry = header.to_vec();
        entry.extend_from_slice(content);
        entry.resize(
            entry.len().div_ceil(TAR_BLOCK as usize) * TAR_BLOCK as usize,
            0,
        );
        entry
    }

    /// A patch archive that writes `writes` into the file with `base_sha256`.
    pub(crate) fn patch_archive(base_sha256: &str, writes: &[(u64, &[u8])]) -> Vec<u8> {
        let records: Vec<_> = writes
            .iter()
            .map(|(pos, bytes)| serde_json::json!({"file_pos": pos, "nbytes": bytes.len()}))
            .collect();
        let manifest = serde_json::json!({
            "base_core_sha256": base_sha256,
            "n_spliced_experts": writes.len(),
            "records": records,
        });
        let data: Vec<u8> = writes
            .iter()
            .flat_map(|(_, bytes)| bytes.to_vec())
            .collect();
        let mut tar = tar_entry("patch/train_summary.json", b"{}");
        tar.extend(tar_entry("patch/esft_quant_patch.bin", &data));
        tar.extend(tar_entry(
            "patch/esft_quant_patch.json",
            manifest.to_string().as_bytes(),
        ));
        tar.extend([0u8; 2 * TAR_BLOCK as usize]);
        tar
    }

    fn temp_dir(name: &str) -> PathBuf {
        let mut rand = [0u8; 8];
        getrandom::fill(&mut rand).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "turnq-cartridge-{name}-{:016x}",
            u64::from_ne_bytes(rand)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_patch_replaces_only_its_records_in_a_copy_of_the_base() {
        let dir = temp_dir("apply");
        let base = dir.join("core.gguf");
        let original: Vec<u8> = (0..4096u32).map(|n| (n % 251) as u8).collect();
        fs::write(&base, &original).unwrap();
        let archive = dir.join("cartridge.tar");
        fs::write(
            &archive,
            patch_archive("ABC123", &[(10, b"first"), (4000, b"second-record")]),
        )
        .unwrap();

        let patch = Patch::open(&archive).unwrap().expect("a patch archive");
        assert_eq!(patch.base_sha256(), "ABC123");
        let out = dir.join("core.cartridge.gguf");
        patch.apply(&base, &out).unwrap();

        let mut expected = original.clone();
        expected[10..15].copy_from_slice(b"first");
        expected[4000..4013].copy_from_slice(b"second-record");
        assert_eq!(fs::read(&out).unwrap(), expected);
        assert_eq!(fs::read(&base).unwrap(), original);
        assert!(!dir.join("core.cartridge.gguf.partial").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_patches_that_do_not_fit_and_archives_without_a_patch() {
        let dir = temp_dir("reject");
        let base = dir.join("core.gguf");
        fs::write(&base, [7u8; 64]).unwrap();
        let out = dir.join("out.gguf");

        let past_end = dir.join("past-end.tar");
        fs::write(&past_end, patch_archive("x", &[(60, b"too long")])).unwrap();
        let error = Patch::open(&past_end)
            .unwrap()
            .unwrap()
            .apply(&base, &out)
            .unwrap_err();
        assert!(error.contains("past the end"), "{error}");
        assert!(!out.exists());

        let mut short = patch_archive("x", &[(0, b"12345678")]);
        let manifest = short
            .windows(MANIFEST_NAME.len())
            .position(|window| window == MANIFEST_NAME.as_bytes())
            .unwrap();
        // The manifest now asks for more bytes than the data member holds.
        let text =
            String::from_utf8_lossy(&short[manifest..]).replace("\"nbytes\":8", "\"nbytes\":9");
        short.truncate(manifest);
        short.extend_from_slice(text.as_bytes());
        let damaged = dir.join("damaged.tar");
        fs::write(&damaged, short).unwrap();
        assert!(Patch::open(&damaged).is_err());

        let other = dir.join("other.tar");
        fs::write(&other, tar_entry("notes.txt", b"hello")).unwrap();
        assert!(Patch::open(&other).unwrap().is_none());
        let not_tar = dir.join("adapter.safetensors");
        fs::write(&not_tar, vec![b'z'; 2048]).unwrap();
        assert!(Patch::open(&not_tar).unwrap().is_none());

        let _ = fs::remove_dir_all(&dir);
    }
}
