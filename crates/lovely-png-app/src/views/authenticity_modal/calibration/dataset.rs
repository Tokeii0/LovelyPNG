//! Local feedback, separate from the forensic report and application settings.
//! Only content fingerprints, user labels, preset scores and opt-ins are saved.
use std::collections::BTreeMap;
use std::fs;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::onnx_ai::{self, InferenceOptions};
use lovely_png_core::{RgbaImageBuffer, Sha256Hasher};
use serde::{Deserialize, Serialize};

pub(super) const REFERENCE: u8 = 75;
pub(super) type Scores = BTreeMap<String, f32>;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub(super) enum Label {
    Photo,
    Screenshot,
    Generated,
    Edited,
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Sample {
    pub label: Label,
    pub scores: Scores,
}

#[derive(Default, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Dataset {
    pub samples: BTreeMap<String, Sample>,
    pub enabled: BTreeMap<String, u8>,
}

pub(super) fn fingerprint(pixels: &RgbaImageBuffer) -> String {
    let mut hash = Sha256Hasher::new();
    hash.update(&pixels.width.to_le_bytes());
    hash.update(&pixels.height.to_le_bytes());
    hash.update(&pixels.pixels);
    hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

pub(super) fn profile(id: &str, options: InferenceOptions) -> String {
    format!("{id}|{}|{}", options.tta, options.backend.label())
}

fn dataset_path() -> PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .filter(|v| !v.is_empty())
        .map(|base| {
            PathBuf::from(base)
                .join("LovelyPNG")
                .join("calibration-v1.json")
        })
        .unwrap_or_else(|| {
            crate::updater::settings_file_path().with_file_name("calibration-v1.json")
        })
}

// Keep only the enabled thresholds on the frequent explanation rendering path.
type ThresholdIndex = (PathBuf, BTreeMap<String, u8>);
static ACTIVE: Mutex<Option<ThresholdIndex>> = Mutex::new(None);

pub(super) fn threshold(id: &str, options: InferenceOptions) -> Option<f32> {
    if !onnx_ai::BUILTIN_PRESETS
        .iter()
        .any(|&p| onnx_ai::preset_meta(p).id == id)
    {
        return None;
    }
    let path = dataset_path();
    let mut index = ACTIVE.lock().ok()?;
    if index.as_ref().is_none_or(|(file, _)| file != &path) {
        let book = Dataset::read(&path).unwrap_or_default();
        *index = Some((path, book.enabled));
    }
    index
        .as_ref()?
        .1
        .get(&profile(id, options))
        .map(|&t| t as f32 / 100.)
}

impl Dataset {
    pub fn load() -> Result<Self, String> {
        let path = dataset_path();
        let book = Self::read(&path)?;
        if let Ok(mut index) = ACTIVE.lock() {
            *index = Some((path, book.enabled.clone()));
        }
        Ok(book)
    }

    fn read(path: &Path) -> Result<Self, String> {
        let bytes = match fs::read(path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e.to_string()),
        };
        let mut book: Self = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        if book.samples.iter().any(|(k, s)| {
            k.len() != 64
                || !k
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                || s.scores.values().any(|v| !(0.0..=1.0).contains(v))
        }) || book.enabled.values().any(|n| !(50..=99).contains(n))
        {
            return Err("Invalid calibration record".into());
        }
        // A cutoff restored from disk must still be supported by its labels.
        // A partial restore or changed scoring rule should leave screening off.
        let mut enabled = std::mem::take(&mut book.enabled);
        enabled.retain(|key, value| {
            let checked = book.evaluation(key);
            checked.validated && checked.cutoff == *value
        });
        book.enabled = enabled;
        Ok(book)
    }

    fn write(&self, path: &Path) -> Result<(), String> {
        let bytes = serde_json::to_vec(self).map_err(|e| e.to_string())?;
        if let Some(folder) = path.parent() {
            fs::create_dir_all(folder).map_err(|e| e.to_string())?;
        }
        let temp = path.with_extension(format!("tmp-{}", std::process::id()));
        let write = || -> std::io::Result<()> {
            let mut file = fs::File::create(&temp)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
            drop(file);
            fs::rename(&temp, path)
        };
        write().map_err(|e| {
            let _ = fs::remove_file(temp);
            e.to_string()
        })
    }

    pub fn save(&self, previous: &Self) -> Result<(), String> {
        let path = dataset_path();
        // Lock a stable sibling, not the JSON inode replaced by the atomic rename.
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let guard = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path.with_extension("lock"))
            .map_err(|e| e.to_string())?;
        guard.try_lock().map_err(|e| format!("Cannot lock feedback for writing: {e}"))?;
        if Self::read(&path)? != *previous {
            return Err("Feedback changed in another window".into());
        }
        self.write(&path)?;
        if let Ok(mut index) = ACTIVE.lock() {
            *index = Some((path, self.enabled.clone()));
        }
        Ok(())
    }

    pub fn record(&mut self, digest: &str, label: Label, scores: Scores) {
        let sample = self
            .samples
            .entry(digest.to_owned())
            .or_insert_with(|| Sample {
                label,
                scores: Scores::new(),
            });
        if sample.label != label {
            for key in sample.scores.keys() {
                self.enabled.remove(key);
            }
            sample.label = label;
        }
        for (key, value) in scores {
            if sample.scores.get(&key) != Some(&value) {
                self.enabled.remove(&key);
                sample.scores.insert(key, value);
            }
        }
    }

    pub fn forget(&mut self, digest: &str) {
        if let Some(sample) = self.samples.remove(digest) {
            for key in sample.scores.keys() {
                self.enabled.remove(key);
            }
        }
    }

    pub fn evaluation(&self, key: &str) -> Evaluation {
        let rows = self.samples.values().filter_map(|sample| {
            if sample.label == Label::Edited {
                return None;
            }
            sample.scores.get(key).map(|&score| (sample.label, score))
        });
        evaluate(rows)
    }
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Rates {
    // Number of threshold crossings and total count for each known class.
    pub photo: (usize, usize),
    pub screenshot: (usize, usize),
    pub generated: (usize, usize),
}

impl Rates {
    fn tally(&mut self, label: Label, high: bool) {
        let entry = match label {
            Label::Photo => &mut self.photo,
            Label::Screenshot => &mut self.screenshot,
            Label::Generated => &mut self.generated,
            Label::Edited => return,
        };
        entry.0 += usize::from(high);
        entry.1 += 1;
    }

    pub fn len(self) -> usize {
        self.photo.1 + self.screenshot.1 + self.generated.1
    }

    fn preserves(self, base: Self) -> bool {
        self.photo.0 <= base.photo.0
            && self.screenshot.0 <= base.screenshot.0
            && self.generated.0 >= base.generated.0
    }
}

pub(super) struct Evaluation {
    pub baseline: Rates,
    pub preview: Rates,
    pub cutoff: u8,
    pub held_out: usize,
    pub validated: bool,
}

fn measure(rows: &[(Label, f32)], cutoff: u8) -> Rates {
    let mut rates = Rates::default();
    for &(label, score) in rows {
        rates.tally(label, score >= cutoff as f32 / 100.);
    }
    rates
}

// SHA-256 key order makes the split deterministic and independent of scores
// and insertion order. Hold back around 20% of each class.
fn evaluate(rows: impl Iterator<Item = (Label, f32)>) -> Evaluation {
    let rows = rows.collect::<Vec<_>>();
    let baseline = measure(&rows, REFERENCE);
    let mut outcome = Evaluation {
        baseline,
        preview: baseline,
        cutoff: REFERENCE,
        held_out: 0,
        validated: false,
    };
    if baseline.generated.1 < 5 || baseline.photo.1 + baseline.screenshot.1 < 5 {
        return outcome;
    }
    let mut remaining = [
        baseline.photo.1.div_ceil(5),
        baseline.screenshot.1.div_ceil(5),
        baseline.generated.1.div_ceil(5),
    ];
    // Avoid removing an entire rare class from the training set.
    remaining[0] = remaining[0].min(baseline.photo.1.saturating_sub(1));
    remaining[1] = remaining[1].min(baseline.screenshot.1.saturating_sub(1));
    let (test, train): (Vec<_>, Vec<_>) = rows.iter().copied().partition(|(label, _)| {
        let n = match label {
            Label::Photo => &mut remaining[0],
            Label::Screenshot => &mut remaining[1],
            Label::Generated => &mut remaining[2],
            Label::Edited => return false,
        };
        if *n == 0 {
            false
        } else {
            *n -= 1;
            true
        }
    });
    outcome.held_out = test.len();
    let start = measure(&train, REFERENCE);
    let errors = |r: Rates| r.photo.0 + r.screenshot.0 + (r.generated.1 - r.generated.0);
    let cutoff = (50u8..=99)
        .filter_map(|t| {
            let rates = measure(&train, t);
            rates
                .preserves(start)
                .then_some((errors(rates), t.abs_diff(REFERENCE), t))
        })
        .min()
        .map(|(_, _, t)| t)
        .unwrap_or(REFERENCE);
    outcome.cutoff = cutoff;
    outcome.preview = measure(&rows, cutoff);
    outcome.validated =
        cutoff != REFERENCE && measure(&test, cutoff).preserves(measure(&test, REFERENCE));
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;
    use Label::*;

    #[test]
    fn labels_and_scores_are_scoped_and_deduplicated() {
        let a = fingerprint(&RgbaImageBuffer::new_transparent(4, 3));
        let b = fingerprint(&RgbaImageBuffer::new_transparent(3, 4));
        assert_ne!(a, b);
        let one = profile("frontier", InferenceOptions::default());
        let two = profile(
            "frontier",
            InferenceOptions {
                tta: true,
                ..Default::default()
            },
        );
        assert_ne!(one, two);
        let mut data = Dataset::default();
        data.record(&a, Photo, Scores::from([(one.clone(), 0.85)]));
        data.record(&a, Photo, Scores::from([(two.clone(), 0.2)]));
        assert_eq!(data.samples.len(), 1);
        assert_eq!(data.evaluation(&one).baseline.photo, (1, 1));
        assert_eq!(data.evaluation(&two).baseline.photo, (0, 1));
        data.enabled.insert(one.clone(), 86);
        data.record(&a, Edited, Scores::default());
        assert_eq!(data.evaluation(&one).baseline.len(), 0);
        assert!(data.enabled.is_empty());
        data.record(&a, Generated, Scores::default());
        assert_eq!(data.evaluation(&one).baseline.generated, (1, 1));
        data.enabled.insert(two.clone(), 60);
        data.forget(&a);
        assert!(data.samples.is_empty() && data.enabled.is_empty());
    }

    #[test]
    fn preview_requires_both_classes_and_independent_validation() {
        assert!(!evaluate([(Generated, 0.8), (Screenshot, 0.8)].into_iter()).validated);
        let mut rows = vec![(Generated, 0.97); 10];
        rows.extend([(Screenshot, 0.88); 5]);
        rows.extend([(Photo, 0.3); 5]);
        let suggestion = evaluate(rows.iter().copied());
        assert_eq!(suggestion.cutoff, 89);
        assert!(suggestion.validated);
        assert_eq!(suggestion.held_out, 4);
        assert_eq!(suggestion.baseline.screenshot, (5, 5));
        assert_eq!(suggestion.preview.screenshot, (0, 5));
        rows[0].1 = 0.80;
        let bad = evaluate(rows.into_iter());
        assert_eq!(bad.cutoff, 89);
        assert!(!bad.validated);
        assert_eq!(bad.preview.generated, (9, 10));
    }

    #[test]
    fn file_round_trip_has_no_image_path_and_fails_closed_on_corruption() {
        let path =
            std::env::temp_dir().join(format!("lp-feedback-test-{}.json", std::process::id()));
        let mut book = Dataset::default();
        book.record(
            &"7".repeat(64),
            Photo,
            Scores::from([("model".into(), 0.81)]),
        );
        book.write(&path).unwrap();
        assert!(Dataset::read(&path).unwrap() == book);
        for n in 0..10 {
            let (label, score) = if n < 5 {
                (Photo, 0.88)
            } else {
                (Generated, 0.98)
            };
            book.record(
                &format!("{n:064x}"),
                label,
                Scores::from([("model".into(), score)]),
            );
        }
        book.enabled.insert("model".into(), 89);
        book.write(&path).unwrap();
        assert!(Dataset::read(&path).unwrap() == book);
        let payload = fs::read_to_string(&path).unwrap();
        assert!(!payload.contains("path") && !payload.contains("pixels"));
        book.enabled.insert("model".into(), 80);
        book.write(&path).unwrap();
        assert!(Dataset::read(&path).unwrap().enabled.is_empty());
        fs::write(&path, b"bad JSON").unwrap();
        assert!(Dataset::read(&path).is_err());
        fs::remove_file(path).unwrap();
    }
}
