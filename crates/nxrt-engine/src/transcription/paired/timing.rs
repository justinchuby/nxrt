//! CTC Viterbi traceback followed by a joint monotone boundary search.
use super::*;
use std::ops::Range;

#[derive(Debug, PartialEq)]
pub struct TimedUnit {
    pub text: String,
    /// Half-open interval from the beginning of this clip.
    pub milliseconds: Range<usize>,
    /// Exact sample interval at the declared frontend rate, before millisecond rounding.
    pub samples: Range<usize>,
}
impl SpeechModel {
    /// Word times, or tokenizer-piece times for Chinese and Japanese. If there
    /// are too few frames, the transcript remains available independently.
    pub fn timestamps(&self, c: &SpeechCursor<'_>) -> Result<Vec<TimedUnit>> {
        let text = self.text(c)?;
        let pieces = c.no_space.unwrap_or_else(|| {
            let mut letters = 0;
            let mut cjk = 0;
            for ch in text.chars().filter(|x| x.is_alphabetic()) {
                letters += 1;
                if matches!(ch as u32,0x3040..=0x30ff|0x3400..=0x9fff|0x20000..=0x323af) {
                    cjk += 1;
                }
            }
            2 * cjk > letters
        });
        let words = if pieces {
            let mut words = Vec::new();
            let mut pending = Vec::new();
            for &id in &c.tokens {
                pending.push(id);
                let word = self.tokenizer.decode(&pending)?;
                if !word.contains('\u{fffd}') {
                    words.push(word);
                    pending.clear();
                }
            }
            words
        } else {
            text.split_whitespace().map(str::to_owned).collect()
        };
        let a = &self.profile.alignment;
        let mut labels = vec![];
        let mut units = vec![];
        for word in words {
            let first = labels.len();
            let ids = self.alignment.encode_with_options(
                &word.to_lowercase(),
                nxrt_model_io::TokenizationOptions {
                    add_special: false,
                    parse_special: false,
                },
            )?;
            labels.extend(ids.into_iter().filter(|&x| x != a.blank));
            if labels.len() > first {
                units.push((word, first..labels.len()));
            }
        }
        if labels.is_empty() {
            return Ok(vec![]);
        }
        let spans = align(
            &labels,
            &c.audio.ctc.to_vec_f32_lossy()?,
            a.blank,
            self.profile.subsampling_factor,
        )
        .context("too few acoustic frames or invalid CTC path for this transcript")?;
        let anchors = units
            .iter()
            .flat_map(|(_, r)| {
                [
                    spans[r.start].start,
                    spans[r.end - 1].end.min(c.audio.frames),
                ]
            })
            .collect::<Vec<_>>();
        let times = refine(a, &anchors, &c.audio.boundaries.to_vec_f32_lossy()?).unwrap_or(anchors);
        ensure!(
            times.windows(2).all(|t| t[0] <= t[1])
                && times
                    .chunks_exact(2)
                    .all(|t| t[0] < t[1] && t[1] <= c.audio.frames),
            "alignment extends beyond the valid audio frames"
        );
        let f = &self.profile.frontend;
        let ms = |frame: usize| {
            (frame as u64 * f.hop_length as u64 * 1000 / u64::from(f.sampling_rate)) as usize
        };
        Ok(units
            .into_iter()
            .zip(times.chunks_exact(2))
            .map(|((text, _), t)| TimedUnit {
                text,
                milliseconds: ms(t[0])..ms(t[1]),
                samples: t[0] * f.hop_length..t[1] * f.hop_length,
            })
            .collect())
    }
}

fn align(labels: &[u32], scores: &[f32], blank: u32, stride: usize) -> Option<Vec<Range<usize>>> {
    let width = blank as usize + 1;
    let frames = scores.len() / width;
    let required = labels.len() + labels.windows(2).filter(|p| p[0] == p[1]).count();
    let parts = if required > frames { 2 } else { 1 };
    if labels.is_empty() || required > frames * parts || labels.iter().any(|&x| x >= blank) {
        return None;
    }
    let n = 2 * labels.len() + 1;
    let mut prior = vec![f32::NEG_INFINITY; n];
    prior[0] = 0.;
    let mut back = vec![0u8; n * frames * parts];
    // Each path visits every frame. Log-softmax would subtract the same
    // frame constant from every path, so compare sums of logits directly.
    for t in 0..frames * parts {
        let mut row = prior.clone();
        for s in 0..n {
            let id = if s % 2 == 0 { blank } else { labels[s / 2] };
            let mut p = s;
            if s > 0 && prior[s - 1] > prior[p] {
                p = s - 1;
            }
            if s >= 3 && s % 2 == 1 && id != labels[s / 2 - 1] && prior[s - 2] > prior[p] {
                p = s - 2;
            }
            row[s] = prior[p] + scores[t / parts * width + id as usize];
            back[t * n + s] = (s - p) as u8;
        }
        prior = row;
    }
    let mut s = if prior[n - 1] > prior[n - 2] {
        n - 1
    } else {
        n - 2
    };
    if !prior[s].is_finite() {
        return None;
    }
    let mut spans = vec![0..0; labels.len()];
    for t in (0..frames * parts).rev() {
        if s % 2 == 1 {
            spans[s / 2] = t * stride / parts..spans[s / 2].end.max((t + 1) * stride / parts);
        }
        s -= back[t * n + s] as usize;
    }
    Some(spans)
}
fn refine(config: &Alignment, anchors: &[usize], logits: &[f32]) -> Option<Vec<usize>> {
    let n = logits.len() / 2;
    if n == 0 || anchors.len() / 2 > n / config.min_duration_frames {
        return None;
    }
    let mut prev = vec![0f32; n + 1];
    let mut links = vec![];
    for (i, &anchor) in anchors.iter().enumerate() {
        let side = i % 2;
        let gap = side * config.min_duration_frames;
        let mut row = vec![f32::NEG_INFINITY; n + 1];
        let mut from = vec![0u16; n + 1];
        let mut best = 0;
        for j in gap..=n {
            let k = j - gap;
            if prev[k] >= prev[best] {
                best = k
            }
            let dist = j.abs_diff(anchor);
            if dist > config.window_frames {
                continue;
            }
            let x = logits[2 * j.min(n - 1) + side];
            row[j] =
                prev[best] + x.min(0.) - (-x.abs()).exp().ln_1p() - config.penalty * dist as f32;
            from[j] = best.try_into().ok()?;
        }
        links.push(from);
        prev = row;
    }
    let mut p = (0..=n).max_by(|&a, &b| prev[a].total_cmp(&prev[b]))?;
    if !prev[p].is_finite() {
        return None;
    }
    let mut times = anchors.to_vec();
    for i in (0..times.len()).rev() {
        times[i] = p;
        p = links[i][p] as usize;
    }
    Some(times)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_labels_need_a_blank() {
        assert_eq!(
            align(&[0, 0], &[9., 0., 0., 9., 9., 0.], 1, 8),
            Some(vec![0..8, 16..24])
        );
        assert_eq!(align(&[0, 0], &[9., 0.], 1, 8), None);
        assert_eq!(align(&[0, 1], &[1., 1., 0.], 2, 8), Some(vec![0..4, 4..8]));
    }
    #[test]
    fn boundaries_respect_minimum_duration() {
        let a = Alignment {
            component: "encoder".into(),
            tokenizer: String::new(),
            blank: 1,
            classes: 2,
            window_frames: 4,
            penalty: 0.1,
            min_duration_frames: 2,
        };
        let t = refine(&a, &[0, 1, 1, 2], &[0.; 10]).unwrap();
        assert!(t[0] + 2 <= t[1] && t[1] <= t[2] && t[2] + 2 <= t[3]);
        assert!(refine(&a, &[0, 1, 1, 2], &[0.; 6]).is_none());
    }
}
