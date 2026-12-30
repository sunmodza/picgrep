//! Pure safe Rust Byte-Level BPE tokenizer compatible with OpenAI CLIP (`vocab.json` + `merges.txt`).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use crate::error::RunnerError;

/// Standard OpenAI CLIP special token IDs and maximum context length.
pub const CLIP_SOT_TOKEN_ID: i64 = 49406;
pub const CLIP_EOT_TOKEN_ID: i64 = 49407;
pub const CLIP_CONTEXT_LENGTH: usize = 77;

/// OpenAI CLIP Byte-Level BPE Tokenizer.
#[derive(Debug, Clone)]
pub struct ClipBpeTokenizer {
    byte_encoder: [char; 256],
    encoder: HashMap<String, i64>,
    bpe_ranks: HashMap<(String, String), usize>,
    sot_id: i64,
    eot_id: i64,
}

impl ClipBpeTokenizer {
    /// Loads `vocab.json` and `merges.txt` from disk.
    pub fn from_files(vocab_path: &Path, merges_path: &Path) -> Result<Self, RunnerError> {
        let vocab_str = fs::read_to_string(vocab_path).map_err(|e| {
            RunnerError::Onnx(format!(
                "failed to read CLIP vocab `{}`: {e}",
                vocab_path.display()
            ))
        })?;
        let merges_str = fs::read_to_string(merges_path).map_err(|e| {
            RunnerError::Onnx(format!(
                "failed to read CLIP merges `{}`: {e}",
                merges_path.display()
            ))
        })?;
        Self::from_str_pair(&vocab_str, &merges_str)
    }

    /// Constructs a tokenizer from raw `vocab.json` and `merges.txt` contents.
    pub fn from_str_pair(vocab_json: &str, merges_txt: &str) -> Result<Self, RunnerError> {
        let encoder: HashMap<String, i64> = serde_json::from_str(vocab_json)
            .map_err(|e| RunnerError::Onnx(format!("invalid CLIP vocab.json: {e}")))?;

        let mut bpe_ranks = HashMap::new();
        for (rank, line) in merges_txt
            .lines()
            .skip(1)
            .filter(|l| !l.trim().is_empty())
            .enumerate()
        {
            let mut parts = line.split_whitespace();
            if let (Some(a), Some(b)) = (parts.next(), parts.next()) {
                bpe_ranks.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let sot_id = *encoder.get("<|startoftext|>").unwrap_or(&CLIP_SOT_TOKEN_ID);
        let eot_id = *encoder.get("<|endoftext|>").unwrap_or(&CLIP_EOT_TOKEN_ID);

        Ok(Self {
            byte_encoder: build_byte_encoder(),
            encoder,
            bpe_ranks,
            sot_id,
            eot_id,
        })
    }

    /// Encodes a prompt into `(input_ids, attention_mask)` of length `CLIP_CONTEXT_LENGTH` (77).
    pub fn encode(&self, text: &str) -> (Vec<i64>, Vec<i64>) {
        let cleaned = clean_whitespace(text).to_lowercase();
        let mut ids = Vec::with_capacity(CLIP_CONTEXT_LENGTH);
        ids.push(self.sot_id);

        for token in split_clip_words(&cleaned) {
            let encoded_word: String = token
                .as_bytes()
                .iter()
                .map(|&b| self.byte_encoder[usize::from(b)])
                .collect();
            for piece in self.bpe(&encoded_word) {
                if let Some(&id) = self.encoder.get(&piece) {
                    ids.push(id);
                }
            }
        }

        if ids.len() >= CLIP_CONTEXT_LENGTH {
            ids.truncate(CLIP_CONTEXT_LENGTH - 1);
        }
        ids.push(self.eot_id);

        let valid_len = ids.len();
        let mut mask = vec![1i64; valid_len];
        while ids.len() < CLIP_CONTEXT_LENGTH {
            // OpenAI CLIP pads with EOT (or 0 in some exports; Xenova CLIP uses EOT=49407 + mask=0)
            ids.push(self.eot_id);
            mask.push(0);
        }
        (ids, mask)
    }

    fn bpe(&self, token: &str) -> Vec<String> {
        let chars: Vec<char> = token.chars().collect();
        if chars.is_empty() {
            return Vec::new();
        }
        let mut word: Vec<String> = if chars.len() == 1 {
            vec![format!("{}</w>", chars[0])]
        } else {
            let mut v: Vec<String> = chars[..chars.len() - 1]
                .iter()
                .map(|c| c.to_string())
                .collect();
            v.push(format!("{}</w>", chars[chars.len() - 1]));
            v
        };

        loop {
            let pairs = get_pairs(&word);
            if pairs.is_empty() {
                break;
            }
            let best = pairs
                .iter()
                .filter_map(|pair| self.bpe_ranks.get(pair).map(|&rank| (rank, pair)))
                .min_by_key(|(rank, _)| *rank);

            let Some((_, (first, second))) = best else {
                break;
            };
            let first = first.clone();
            let second = second.clone();

            let mut new_word = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                    new_word.push(format!("{first}{second}"));
                    i += 2;
                } else {
                    new_word.push(word[i].clone());
                    i += 1;
                }
            }
            word = new_word;
            if word.len() == 1 {
                break;
            }
        }
        word
    }
}

fn get_pairs(word: &[String]) -> HashSet<(String, String)> {
    let mut pairs = HashSet::new();
    for win in word.windows(2) {
        pairs.insert((win[0].clone(), win[1].clone()));
    }
    pairs
}

fn clean_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Splits lowercased text using OpenAI CLIP's word rules:
/// English contractions (`'s|'t|'re|'ve|'m|'ll|'d`), alphabetic runs, single digits, or punctuation runs.
fn split_clip_words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut i = 0;

    while i < n {
        if chars[i].is_whitespace() {
            i += 1;
            continue;
        }
        // Contractions starting with `'`
        if chars[i] == '\'' && i + 1 < n {
            let rest: String = chars[i..n.min(i + 3)].iter().collect();
            if rest.starts_with("'re") || rest.starts_with("'ve") || rest.starts_with("'ll") {
                out.push(rest[..3].to_string());
                i += 3;
                continue;
            }
            if rest.starts_with("'s")
                || rest.starts_with("'t")
                || rest.starts_with("'m")
                || rest.starts_with("'d")
            {
                out.push(rest[..2].to_string());
                i += 2;
                continue;
            }
        }
        if chars[i].is_alphabetic() {
            let start = i;
            while i < n && chars[i].is_alphabetic() {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
        } else if chars[i].is_numeric() {
            out.push(chars[i].to_string());
            i += 1;
        } else {
            let start = i;
            while i < n
                && !chars[i].is_whitespace()
                && !chars[i].is_alphabetic()
                && !chars[i].is_numeric()
            {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
        }
    }
    out
}

/// Exact OpenAI GPT-2 / CLIP byte-to-unicode mapping table.
fn build_byte_encoder() -> [char; 256] {
    let mut bs: Vec<u16> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(u16::from(b));
    }
    for b in 0xA1u16..=0xACu16 {
        bs.push(b);
    }
    for b in 0xAEu16..=0xFFu16 {
        bs.push(b);
    }
    let mut cs = bs.clone();
    let mut extra = 0u16;
    for b in 0u16..=255u16 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + extra);
            extra += 1;
        }
    }
    let mut table = ['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs) {
        table[usize::from(b)] = char::from_u32(u32::from(c)).unwrap_or('\u{FFFD}');
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_bpe_encodes_sot_eot_merges_and_padding() {
        let vocab = r#"{
            "a</w>": 10,
            "cat</w>": 20,
            "c": 1,
            "a": 2,
            "t</w>": 3,
            "ca": 4,
            "<|startoftext|>": 49406,
            "<|endoftext|>": 49407
        }"#;
        let merges = "#version: 0.2\nc a\nca t</w>\n";
        let tok = ClipBpeTokenizer::from_str_pair(vocab, merges).unwrap();
        let (ids, mask) = tok.encode("A Cat!");
        assert_eq!(ids.len(), CLIP_CONTEXT_LENGTH);
        assert_eq!(mask.len(), CLIP_CONTEXT_LENGTH);
        assert_eq!(ids[0], 49406);
        assert_eq!(ids[1], 10); // a</w>
        assert_eq!(ids[2], 20); // cat</w>
        assert_eq!(ids[3], 49407); // EOT
        assert_eq!(mask[0..4], [1, 1, 1, 1]);
        assert_eq!(mask[4], 0);
    }
}
