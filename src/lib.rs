//! Shared tokenization helpers for the pagpass preprocessing binaries.
//!
//! Both `pagpass-preprocess` (raw passwords -> dedup/split -> packed tokens) and
//! `pagpass-tokenize` (existing ready.txt -> packed tokens) map text into the
//! same fixed-width `uint8` rows the trainer memory-maps, using the same vocab,
//! the same zlib-compatible CRC-32 split, and the same `.meta.json` format.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Vocabulary + special ids needed to tokenize into a packed uint8 row.
#[derive(Debug)]
pub struct TokenCtx {
    pub vocab: HashMap<Vec<u8>, u8>,
    pub bos: u8,
    pub sep: u8,
    pub eos: u8,
    pub pad: u8,
    pub unk: u8,
    pub input_size: usize,
    pub val_threshold: u32,
}

pub fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.to_string())
}

pub fn build_token_ctx(vocab_path: &Path, input_size: usize, val_rate: f64) -> io::Result<TokenCtx> {
    let vocab = parse_vocab(vocab_path)?;
    let get = |key: &[u8]| -> io::Result<u8> {
        vocab.get(key).copied().ok_or_else(|| {
            invalid(&format!(
                "vocab missing token {}",
                String::from_utf8_lossy(key)
            ))
        })
    };
    Ok(TokenCtx {
        bos: get(b"<BOS>")?,
        sep: get(b"<SEP>")?,
        eos: get(b"<EOS>")?,
        pad: get(b"<PAD>")?,
        unk: get(b"<UNK>")?,
        input_size,
        val_threshold: (val_rate * 1_000_000.0) as u32,
        vocab,
    })
}

/// Minimal parser for the flat {"token": id, ...} vocab.json (std only).
pub fn parse_vocab(path: &Path) -> io::Result<HashMap<Vec<u8>, u8>> {
    let data = fs::read(path)?;
    let mut map = HashMap::new();
    let n = data.len();
    let mut i = 0usize;

    while i < n && data[i] != b'{' {
        i += 1;
    }
    if i < n {
        i += 1;
    }

    loop {
        while i < n && matches!(data[i], b' ' | b'\n' | b'\r' | b'\t' | b',') {
            i += 1;
        }
        if i >= n || data[i] == b'}' {
            break;
        }
        if data[i] != b'"' {
            return Err(invalid("expected string key in vocab json"));
        }
        i += 1;

        let mut key = Vec::new();
        while i < n && data[i] != b'"' {
            if data[i] == b'\\' && i + 1 < n {
                i += 1;
                match data[i] {
                    b'"' => key.push(b'"'),
                    b'\\' => key.push(b'\\'),
                    b'/' => key.push(b'/'),
                    b'n' => key.push(b'\n'),
                    b't' => key.push(b'\t'),
                    b'r' => key.push(b'\r'),
                    b'b' => key.push(8),
                    b'f' => key.push(12),
                    b'u' => {
                        let mut value: u32 = 0;
                        for _ in 0..4 {
                            i += 1;
                            if i >= n {
                                return Err(invalid("truncated \\u escape in vocab json"));
                            }
                            value = value * 16 + hex_val(data[i])?;
                        }
                        key.push(value as u8);
                    }
                    other => key.push(other),
                }
                i += 1;
            } else {
                key.push(data[i]);
                i += 1;
            }
        }
        i += 1;

        while i < n && matches!(data[i], b' ' | b'\n' | b'\r' | b'\t') {
            i += 1;
        }
        if i < n && data[i] == b':' {
            i += 1;
        }
        while i < n && matches!(data[i], b' ' | b'\n' | b'\r' | b'\t') {
            i += 1;
        }

        let start = i;
        while i < n && (data[i] == b'-' || data[i].is_ascii_digit()) {
            i += 1;
        }
        let num: i64 = std::str::from_utf8(&data[start..i])
            .ok()
            .and_then(|text| text.parse().ok())
            .ok_or_else(|| invalid("bad integer in vocab json"))?;
        if !(0..=255).contains(&num) {
            return Err(invalid("vocab token id out of uint8 range"));
        }
        map.insert(key, num as u8);
    }

    if map.is_empty() {
        return Err(invalid("vocab json parsed as empty"));
    }
    Ok(map)
}

fn hex_val(byte: u8) -> io::Result<u32> {
    match byte {
        b'0'..=b'9' => Ok((byte - b'0') as u32),
        b'a'..=b'f' => Ok((byte - b'a' + 10) as u32),
        b'A'..=b'F' => Ok((byte - b'A' + 10) as u32),
        _ => Err(invalid("bad hex digit in vocab json")),
    }
}

/// Standard IEEE CRC-32, byte-compatible with Python's zlib.crc32.
pub fn crc32(data: &[u8]) -> u32 {
    let table = crc_table();
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in data {
        let index = ((crc ^ byte as u32) & 0xFF) as usize;
        crc = (crc >> 8) ^ table[index];
    }
    !crc
}

fn crc_table() -> &'static [u32; 256] {
    static TABLE: OnceLock<[u32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0u32; 256];
        let mut i = 0usize;
        while i < 256 {
            let mut crc = i as u32;
            let mut bit = 0;
            while bit < 8 {
                crc = if crc & 1 != 0 {
                    0xEDB8_8320 ^ (crc >> 1)
                } else {
                    crc >> 1
                };
                bit += 1;
            }
            table[i] = crc;
            i += 1;
        }
        table
    })
}

pub fn char_kind(byte: u8) -> u8 {
    if byte.is_ascii_alphabetic() {
        b'L'
    } else if byte.is_ascii_digit() {
        b'N'
    } else {
        b'S'
    }
}

/// Tokenize a raw password (deriving its char-class pattern) into a packed row.
/// Matches the ready-line layout: BOS, pattern tokens, SEP, char tokens, EOS.
pub fn token_row_from_password(password: &[u8], ctx: &TokenCtx) -> Vec<u8> {
    let mut ids: Vec<u8> = Vec::with_capacity(ctx.input_size + 4);
    ids.push(ctx.bos);

    let mut idx = 0;
    while idx < password.len() {
        let kind = char_kind(password[idx]);
        let start = idx;
        idx += 1;
        while idx < password.len() && char_kind(password[idx]) == kind {
            idx += 1;
        }
        let mut token = Vec::with_capacity(3);
        token.push(kind);
        token.extend_from_slice((idx - start).to_string().as_bytes());
        ids.push(*ctx.vocab.get(&token).unwrap_or(&ctx.unk));
    }

    ids.push(ctx.sep);
    for &byte in password {
        ids.push(*ctx.vocab.get(&vec![byte]).unwrap_or(&ctx.unk));
    }
    ids.push(ctx.eos);

    finalize_row(ids, ctx)
}

/// Tokenize an already-built ready line ("N3 L4 <SEP> a b c") into a packed row.
/// Mirrors StreamingCharTokenizer.encode_bytes exactly (split on single spaces,
/// unknown tokens -> UNK), so it is byte-identical to the Python pre-tokenizer.
pub fn token_row_from_ready(ready_line: &[u8], ctx: &TokenCtx) -> Vec<u8> {
    let trimmed = trim_ready(ready_line);
    let mut ids: Vec<u8> = Vec::with_capacity(ctx.input_size + 4);
    ids.push(ctx.bos);
    if !trimmed.is_empty() {
        for token in trimmed.split(|&byte| byte == b' ') {
            ids.push(*ctx.vocab.get(token).unwrap_or(&ctx.unk));
        }
    }
    ids.push(ctx.eos);
    finalize_row(ids, ctx)
}

fn finalize_row(mut ids: Vec<u8>, ctx: &TokenCtx) -> Vec<u8> {
    if ids.len() > ctx.input_size {
        ids.truncate(ctx.input_size);
        let last = ids.len() - 1;
        ids[last] = ctx.eos;
    }
    while ids.len() < ctx.input_size {
        ids.push(ctx.pad);
    }
    ids
}

/// Strip the same bytes Python's `bytes.strip(b" \r\n")` removes from both ends.
pub fn trim_ready(line: &[u8]) -> &[u8] {
    let is_ws = |b: u8| b == b' ' || b == b'\r' || b == b'\n';
    let mut start = 0;
    let mut end = line.len();
    while start < end && is_ws(line[start]) {
        start += 1;
    }
    while end > start && is_ws(line[end - 1]) {
        end -= 1;
    }
    &line[start..end]
}

pub fn writer(path: &Path) -> io::Result<BufWriter<File>> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    Ok(BufWriter::with_capacity(1024 * 1024, File::create(path)?))
}

pub fn basename(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_default()
}

/// Swap a known suffix for a new one (e.g. ".train.bin" -> ".val.bin").
pub fn replace_suffix(path: &Path, new_suffix: &str) -> PathBuf {
    let text = path.to_string_lossy();
    for suffix in [".train.bin", ".bin"] {
        if let Some(stem) = text.strip_suffix(suffix) {
            return PathBuf::from(format!("{stem}{new_suffix}"));
        }
    }
    PathBuf::from(format!("{text}{new_suffix}"))
}

pub fn write_meta(
    meta_path: &Path,
    input_size: usize,
    pad: u8,
    vocab_size: usize,
    val_rate: f64,
    n_train: u64,
    n_val: u64,
    train_bin: &str,
    val_bin: Option<&str>,
) -> io::Result<()> {
    let val_field = match val_bin {
        Some(name) => format!("\"{name}\""),
        None => "null".to_string(),
    };
    let json = format!(
        "{{\n  \"input_size\": {input_size},\n  \"dtype\": \"uint8\",\n  \"pad_token_id\": {pad},\n  \"vocab_size\": {vocab_size},\n  \"validation_rate\": {val_rate},\n  \"n_train\": {n_train},\n  \"n_val\": {n_val},\n  \"train_bin\": \"{train_bin}\",\n  \"val_bin\": {val_field}\n}}\n"
    );
    let mut file = writer(meta_path)?;
    file.write_all(json.as_bytes())?;
    file.flush()
}
