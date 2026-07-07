use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use pagpass_tokenize::{
    basename, build_token_ctx, char_kind, crc32, replace_suffix, token_row_from_password,
    write_meta, writer, TokenCtx,
};

const DEFAULT_DATASET: &str = "hashmob";
const DEFAULT_RATIO: f64 = 0.8;
const DEFAULT_FANOUT: usize = 256;
const DEFAULT_MAX_BUCKET_MB: u64 = 256;
const DEFAULT_SEED: u64 = 0x70a6_9a55_4750_5455;
const DEFAULT_INPUT_SIZE: usize = 27;
const DEFAULT_VAL_RATE: f64 = 0.0;

#[derive(Debug)]
struct Config {
    dataset_name: String,
    input: Option<PathBuf>,
    cleaned: Option<PathBuf>,
    train: Option<PathBuf>,
    test: Option<PathBuf>,
    ready: Option<PathBuf>,
    temp_dir: Option<PathBuf>,
    ratio: f64,
    fanout: usize,
    max_bucket_bytes: u64,
    seed: u64,
    keep_temp: bool,
    // Optional fused pre-tokenization: emit packed uint8 token rows in the same
    // pass that produces the ready text, so the trainer can memory-map them.
    tokens: Option<PathBuf>,
    tokens_val: Option<PathBuf>,
    tokens_meta: Option<PathBuf>,
    vocab: Option<PathBuf>,
    input_size: usize,
    val_rate: f64,
    no_ready_text: bool,
    token_ctx: Option<TokenCtx>,
}

#[derive(Default)]
struct Stats {
    raw_lines: u64,
    valid_with_duplicates: u64,
    unique_total: u64,
    train_total: u64,
    test_total: u64,
    token_train: u64,
    token_val: u64,
}

struct Outputs {
    cleaned: BufWriter<File>,
    train: BufWriter<File>,
    test: BufWriter<File>,
    ready: Option<BufWriter<File>>,
    tokens_train: Option<BufWriter<File>>,
    tokens_val: Option<BufWriter<File>>,
}

fn main() -> io::Result<()> {
    let mut cfg = parse_args()?;
    if let Some(vocab_path) = cfg.vocab.clone() {
        cfg.token_ctx = Some(build_token_ctx(&vocab_path, cfg.input_size, cfg.val_rate)?);
    }
    let paths = Paths::from_config(&cfg);

    fs::create_dir_all(paths.cleaned.parent().unwrap_or_else(|| Path::new(".")))?;
    fs::create_dir_all(paths.temp_root.as_path())?;

    println!("Preprocess begin.");
    println!("Input: {}", paths.input.display());
    println!("Temporary buckets: {}", paths.temp_root.display());
    if let Some(tokens) = &cfg.tokens {
        println!("Packed tokens: {}", tokens.display());
    }

    let mut stats = Stats::default();
    let root_buckets = partition_input(
        &paths.input,
        &paths.temp_root,
        cfg.fanout,
        cfg.seed,
        &mut stats,
    )?;

    let mut out = Outputs {
        cleaned: writer(&paths.cleaned)?,
        train: writer(&paths.train)?,
        test: writer(&paths.test)?,
        ready: if cfg.no_ready_text {
            None
        } else {
            Some(writer(&paths.ready)?)
        },
        tokens_train: match &cfg.tokens {
            Some(path) => Some(writer(path)?),
            None => None,
        },
        tokens_val: match &cfg.tokens_val {
            Some(path) => Some(writer(path)?),
            None => None,
        },
    };

    for bucket in root_buckets {
        process_bucket(&bucket, &cfg, &mut out, &mut stats)?;
    }

    out.cleaned.flush()?;
    out.train.flush()?;
    out.test.flush()?;
    if let Some(ready) = out.ready.as_mut() {
        ready.flush()?;
    }
    if let Some(tokens) = out.tokens_train.as_mut() {
        tokens.flush()?;
    }
    if let Some(tokens) = out.tokens_val.as_mut() {
        tokens.flush()?;
    }

    if cfg.tokens.is_some() {
        write_tokens_meta(&cfg, &stats)?;
    }

    if !cfg.keep_temp {
        fs::remove_dir_all(&paths.temp_root)?;
    }

    println!("Raw lines={}", stats.raw_lines);
    println!("Valid rows before dedupe={}", stats.valid_with_duplicates);
    println!("Unique retained={}", stats.unique_total);
    if stats.raw_lines > 0 {
        println!(
            "Retain rate={:.6}",
            stats.unique_total as f64 / stats.raw_lines as f64
        );
    }
    println!("Train rows={}", stats.train_total);
    println!("Test rows={}", stats.test_total);
    if cfg.tokens.is_some() {
        println!("Packed train rows={}", stats.token_train);
        println!("Packed val rows={}", stats.token_val);
    }
    println!("Preprocess done.");
    Ok(())
}

#[derive(Debug)]
struct Paths {
    input: PathBuf,
    cleaned: PathBuf,
    train: PathBuf,
    test: PathBuf,
    ready: PathBuf,
    temp_root: PathBuf,
}

impl Paths {
    fn from_config(cfg: &Config) -> Self {
        let base = PathBuf::from("dataset");
        let stem = cfg.dataset_name.as_str();
        let millis = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);

        Self {
            input: cfg
                .input
                .clone()
                .unwrap_or_else(|| base.join(format!("{stem}.txt"))),
            cleaned: cfg
                .cleaned
                .clone()
                .unwrap_or_else(|| base.join(format!("{stem}-cleaned.txt"))),
            train: cfg
                .train
                .clone()
                .unwrap_or_else(|| base.join(format!("{stem}-cleaned-Train.txt"))),
            test: cfg
                .test
                .clone()
                .unwrap_or_else(|| base.join(format!("{stem}-cleaned-Test.txt"))),
            ready: cfg
                .ready
                .clone()
                .unwrap_or_else(|| base.join(format!("{stem}-cleaned-Train-ready.txt"))),
            temp_root: cfg
                .temp_dir
                .clone()
                .unwrap_or_else(|| base.join(format!(".{stem}-preprocess-{millis}"))),
        }
    }
}

fn parse_args() -> io::Result<Config> {
    let mut cfg = Config {
        dataset_name: DEFAULT_DATASET.to_string(),
        input: None,
        cleaned: None,
        train: None,
        test: None,
        ready: None,
        temp_dir: None,
        ratio: DEFAULT_RATIO,
        fanout: DEFAULT_FANOUT,
        max_bucket_bytes: DEFAULT_MAX_BUCKET_MB * 1024 * 1024,
        seed: DEFAULT_SEED,
        keep_temp: false,
        tokens: None,
        tokens_val: None,
        tokens_meta: None,
        vocab: None,
        input_size: DEFAULT_INPUT_SIZE,
        val_rate: DEFAULT_VAL_RATE,
        no_ready_text: false,
        token_ctx: None,
    };

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--dataset-name" => cfg.dataset_name = take_value(&mut args, &arg)?,
            "--input" => cfg.input = Some(PathBuf::from(take_value(&mut args, &arg)?)),
            "--cleaned" => cfg.cleaned = Some(PathBuf::from(take_value(&mut args, &arg)?)),
            "--train" => cfg.train = Some(PathBuf::from(take_value(&mut args, &arg)?)),
            "--test" => cfg.test = Some(PathBuf::from(take_value(&mut args, &arg)?)),
            "--ready" => cfg.ready = Some(PathBuf::from(take_value(&mut args, &arg)?)),
            "--temp-dir" => cfg.temp_dir = Some(PathBuf::from(take_value(&mut args, &arg)?)),
            "--ratio" => {
                cfg.ratio = take_value(&mut args, &arg)?
                    .parse()
                    .map_err(invalid_input)?;
            }
            "--fanout" => {
                cfg.fanout = take_value(&mut args, &arg)?
                    .parse()
                    .map_err(invalid_input)?;
            }
            "--max-bucket-mb" => {
                let mb: u64 = take_value(&mut args, &arg)?
                    .parse()
                    .map_err(invalid_input)?;
                cfg.max_bucket_bytes = mb * 1024 * 1024;
            }
            "--seed" => {
                cfg.seed = take_value(&mut args, &arg)?
                    .parse()
                    .map_err(invalid_input)?
            }
            "--keep-temp" => cfg.keep_temp = true,
            "--tokens" => cfg.tokens = Some(PathBuf::from(take_value(&mut args, &arg)?)),
            "--tokens-val" => cfg.tokens_val = Some(PathBuf::from(take_value(&mut args, &arg)?)),
            "--tokens-meta" => cfg.tokens_meta = Some(PathBuf::from(take_value(&mut args, &arg)?)),
            "--vocab" => cfg.vocab = Some(PathBuf::from(take_value(&mut args, &arg)?)),
            "--input-size" => {
                cfg.input_size = take_value(&mut args, &arg)?.parse().map_err(invalid_input)?;
            }
            "--val-rate" => {
                cfg.val_rate = take_value(&mut args, &arg)?.parse().map_err(invalid_input)?;
            }
            "--no-ready-text" => cfg.no_ready_text = true,
            "-h" | "--help" => {
                print_help();
                std::process::exit(0);
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("unknown argument: {arg}"),
                ));
            }
        }
    }

    if !(0.0..=1.0).contains(&cfg.ratio) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--ratio must be between 0.0 and 1.0",
        ));
    }
    if cfg.fanout < 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--fanout must be at least 2",
        ));
    }
    if cfg.max_bucket_bytes == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--max-bucket-mb must be greater than 0",
        ));
    }
    if cfg.tokens.is_some() && cfg.vocab.is_none() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--tokens requires --vocab",
        ));
    }
    if cfg.tokens.is_none() && (cfg.tokens_val.is_some() || cfg.no_ready_text) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--tokens-val / --no-ready-text require --tokens",
        ));
    }
    if !(0.0..=1.0).contains(&cfg.val_rate) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--val-rate must be between 0.0 and 1.0",
        ));
    }
    if cfg.input_size < 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--input-size must be at least 2",
        ));
    }
    // Auto-name the validation shard when a split is requested without one.
    if cfg.tokens.is_some() && cfg.val_rate > 0.0 && cfg.tokens_val.is_none() {
        if let Some(tokens) = &cfg.tokens {
            cfg.tokens_val = Some(replace_suffix(tokens, ".val.bin"));
        }
    }

    Ok(cfg)
}

fn take_value(args: &mut impl Iterator<Item = String>, flag: &str) -> io::Result<String> {
    args.next().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("missing value for {flag}"),
        )
    })
}

fn invalid_input<E: std::fmt::Display>(err: E) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, err.to_string())
}

fn print_help() {
    println!(
        "Usage: pagpass-preprocess [OPTIONS]\n\
\n\
Options:\n\
  --dataset-name NAME       Dataset stem under ./dataset (default: hashmob)\n\
  --input PATH              Raw password file\n\
  --cleaned PATH            Cleaned output path\n\
  --train PATH              Training output path\n\
  --test PATH               Test output path\n\
  --ready PATH              Pattern/password training output path\n\
  --temp-dir PATH           Directory for temporary bucket files\n\
  --ratio FLOAT             Train split ratio (default: 0.8)\n\
  --fanout N                Bucket fanout per partition level (default: 256)\n\
  --max-bucket-mb N         Max bucket size to dedupe in RAM (default: 256)\n\
  --seed N                  Deterministic split seed\n\
  --keep-temp               Keep temporary bucket files\n\
  --tokens PATH             Also emit packed uint8 token rows (train) to PATH\n\
  --vocab PATH              vocab.json (required with --tokens)\n\
  --tokens-val PATH         Packed uint8 validation rows (default: derived)\n\
  --val-rate FLOAT          Fraction of train rows held out for validation\n\
  --input-size N            Packed row width / max tokens (default: 27)\n\
  --tokens-meta PATH        Where to write the .meta.json (default: derived)\n\
  --no-ready-text           Skip the ready text file (emit only tokens)\n"
    );
}

fn partition_input(
    input_path: &Path,
    temp_root: &Path,
    fanout: usize,
    seed: u64,
    stats: &mut Stats,
) -> io::Result<Vec<PathBuf>> {
    let level_dir = temp_root.join("level-0");
    fs::create_dir_all(&level_dir)?;
    let mut writers = Vec::with_capacity(fanout);
    let mut paths = Vec::with_capacity(fanout);

    for idx in 0..fanout {
        let path = level_dir.join(format!("{idx:05}.bucket"));
        writers.push(writer(&path)?);
        paths.push(path);
    }

    let input = File::open(input_path)?;
    let mut reader = BufReader::with_capacity(1024 * 1024, input);
    let mut line = Vec::with_capacity(128);

    loop {
        line.clear();
        let read = reader.read_until(b'\n', &mut line)?;
        if read == 0 {
            break;
        }
        stats.raw_lines += 1;
        strip_newline(&mut line);
        if !is_valid_password(&line) {
            continue;
        }
        stats.valid_with_duplicates += 1;
        let bucket = bucket_index(&line, seed, 0, fanout);
        writers[bucket].write_all(&line)?;
        writers[bucket].write_all(b"\n")?;
    }

    for writer in &mut writers {
        writer.flush()?;
    }

    Ok(paths)
}

fn process_bucket(
    path: &Path,
    cfg: &Config,
    out: &mut Outputs,
    stats: &mut Stats,
) -> io::Result<()> {
    if fs::metadata(path)?.len() > cfg.max_bucket_bytes {
        return process_large_bucket(path, cfg, out, stats);
    }

    let mut seen: HashSet<Vec<u8>> = HashSet::new();
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(1024 * 1024, file);
    let mut line = Vec::with_capacity(128);

    loop {
        line.clear();
        let read = reader.read_until(b'\n', &mut line)?;
        if read == 0 {
            break;
        }
        strip_newline(&mut line);
        if seen.insert(line.clone()) {
            emit_password(&line, cfg, out, stats)?;
        }
    }

    if !cfg.keep_temp {
        fs::remove_file(path)?;
    }
    Ok(())
}

fn process_large_bucket(
    path: &Path,
    cfg: &Config,
    out: &mut Outputs,
    stats: &mut Stats,
) -> io::Result<()> {
    let bucket_name = path
        .file_stem()
        .and_then(|name| name.to_str())
        .unwrap_or("bucket");
    let run_dir = path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(format!("runs-{bucket_name}"));
    fs::create_dir_all(&run_dir)?;

    let mut runs = Vec::new();
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(1024 * 1024, file);
    let mut line = Vec::with_capacity(128);
    let mut chunk: Vec<Vec<u8>> = Vec::new();
    let mut estimated_bytes = 0u64;

    loop {
        line.clear();
        let read = reader.read_until(b'\n', &mut line)?;
        if read == 0 {
            break;
        }
        strip_newline(&mut line);
        estimated_bytes += line.len() as u64 + 32;
        chunk.push(line.clone());

        if estimated_bytes >= cfg.max_bucket_bytes {
            runs.push(write_sorted_run(&run_dir, runs.len(), &mut chunk)?);
            estimated_bytes = 0;
        }
    }

    if !chunk.is_empty() {
        runs.push(write_sorted_run(&run_dir, runs.len(), &mut chunk)?);
    }

    if !cfg.keep_temp {
        fs::remove_file(path)?;
    }

    let runs = compact_runs(runs, &run_dir, cfg.keep_temp)?;
    merge_runs_to_outputs(&runs, out, cfg, stats)?;

    if !cfg.keep_temp {
        for run in runs {
            let _ = fs::remove_file(run);
        }
        let _ = fs::remove_dir_all(run_dir);
    }

    Ok(())
}

fn write_sorted_run(run_dir: &Path, index: usize, chunk: &mut Vec<Vec<u8>>) -> io::Result<PathBuf> {
    chunk.sort_unstable();
    chunk.dedup();

    let path = run_dir.join(format!("run-{index:06}.txt"));
    let mut out = writer(&path)?;
    for password in chunk.iter() {
        out.write_all(password)?;
        out.write_all(b"\n")?;
    }
    out.flush()?;
    chunk.clear();
    Ok(path)
}

fn compact_runs(
    mut runs: Vec<PathBuf>,
    run_dir: &Path,
    keep_temp: bool,
) -> io::Result<Vec<PathBuf>> {
    const MAX_MERGE_FANIN: usize = 128;

    let mut pass = 0usize;
    while runs.len() > MAX_MERGE_FANIN {
        let mut next_runs = Vec::new();
        for group in runs.chunks(MAX_MERGE_FANIN) {
            let output = run_dir.join(format!("merge-{pass:03}-{:06}.txt", next_runs.len()));
            merge_runs_to_file(group, &output)?;
            next_runs.push(output);
        }
        if !keep_temp {
            for run in runs {
                let _ = fs::remove_file(run);
            }
        }
        runs = next_runs;
        pass += 1;
    }

    Ok(runs)
}

fn merge_runs_to_file(runs: &[PathBuf], output: &Path) -> io::Result<()> {
    let mut out = writer(output)?;
    merge_sorted_runs(runs, |password| {
        out.write_all(password)?;
        out.write_all(b"\n")
    })?;
    out.flush()?;
    Ok(())
}

fn merge_runs_to_outputs(
    runs: &[PathBuf],
    out: &mut Outputs,
    cfg: &Config,
    stats: &mut Stats,
) -> io::Result<()> {
    merge_sorted_runs(runs, |password| emit_password(password, cfg, out, stats))
}

fn merge_sorted_runs<F>(runs: &[PathBuf], mut emit: F) -> io::Result<()>
where
    F: FnMut(&[u8]) -> io::Result<()>,
{
    let mut readers = Vec::with_capacity(runs.len());
    for run in runs {
        readers.push(BufReader::with_capacity(1024 * 1024, File::open(run)?));
    }

    let mut heap: BinaryHeap<Reverse<(Vec<u8>, usize)>> = BinaryHeap::new();
    for idx in 0..readers.len() {
        if let Some(line) = read_password_line(&mut readers[idx])? {
            heap.push(Reverse((line, idx)));
        }
    }

    let mut last: Option<Vec<u8>> = None;
    while let Some(Reverse((password, idx))) = heap.pop() {
        if last.as_deref() != Some(password.as_slice()) {
            emit(&password)?;
            last = Some(password);
        }

        if let Some(next) = read_password_line(&mut readers[idx])? {
            heap.push(Reverse((next, idx)));
        }
    }

    Ok(())
}

fn read_password_line(reader: &mut BufReader<File>) -> io::Result<Option<Vec<u8>>> {
    let mut line = Vec::with_capacity(128);
    let read = reader.read_until(b'\n', &mut line)?;
    if read == 0 {
        return Ok(None);
    }
    strip_newline(&mut line);
    Ok(Some(line))
}

fn emit_password(
    password: &[u8],
    cfg: &Config,
    out: &mut Outputs,
    stats: &mut Stats,
) -> io::Result<()> {
    stats.unique_total += 1;

    out.cleaned.write_all(password)?;
    out.cleaned.write_all(b"\n")?;

    let draw = unit_interval_hash(password, cfg.seed ^ 0xa5a5_0123_89ab_cdef);
    if draw < cfg.ratio {
        stats.train_total += 1;
        out.train.write_all(password)?;
        out.train.write_all(b"\n")?;

        // The ready-line bytes (with newline) are what both the text loader and
        // the Python pre-tokenizer hash for the train/val split, so build them
        // once and reuse for the write, the split decision, and nothing else.
        if cfg.token_ctx.is_some() || !cfg.no_ready_text {
            let ready = build_ready_line(password);
            if let Some(ready_out) = out.ready.as_mut() {
                ready_out.write_all(&ready)?;
            }
            if let Some(ctx) = &cfg.token_ctx {
                let row = token_row_from_password(password, ctx);
                let is_val = out.tokens_val.is_some()
                    && ctx.val_threshold > 0
                    && (crc32(&ready) % 1_000_000) < ctx.val_threshold;
                if is_val {
                    if let Some(tokens) = out.tokens_val.as_mut() {
                        tokens.write_all(&row)?;
                        stats.token_val += 1;
                    }
                } else if let Some(tokens) = out.tokens_train.as_mut() {
                    tokens.write_all(&row)?;
                    stats.token_train += 1;
                }
            }
        }
    } else {
        stats.test_total += 1;
        out.test.write_all(password)?;
        out.test.write_all(b"\n")?;
    }

    Ok(())
}

/// Build the exact "pattern <SEP> chars\n" ready line for a password.
fn build_ready_line(password: &[u8]) -> Vec<u8> {
    let mut line = Vec::with_capacity(password.len() * 3 + 16);
    let mut first_pattern = true;
    let mut idx = 0;

    while idx < password.len() {
        let kind = char_kind(password[idx]);
        let start = idx;
        idx += 1;
        while idx < password.len() && char_kind(password[idx]) == kind {
            idx += 1;
        }

        if !first_pattern {
            line.push(b' ');
        }
        first_pattern = false;
        line.push(kind);
        line.extend_from_slice((idx - start).to_string().as_bytes());
    }

    line.extend_from_slice(b" <SEP> ");
    for (i, byte) in password.iter().enumerate() {
        if i > 0 {
            line.push(b' ');
        }
        line.push(*byte);
    }
    line.push(b'\n');
    line
}

fn strip_newline(line: &mut Vec<u8>) {
    if line.last() == Some(&b'\n') {
        line.pop();
    }
    if line.last() == Some(&b'\r') {
        line.pop();
    }
}

fn is_valid_password(password: &[u8]) -> bool {
    (4..=12).contains(&password.len()) && password.iter().all(|&b| (33..=126).contains(&b))
}

fn bucket_index(password: &[u8], seed: u64, depth: u32, fanout: usize) -> usize {
    (stable_hash(
        password,
        seed ^ ((depth as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
    ) as usize)
        % fanout
}

fn unit_interval_hash(password: &[u8], seed: u64) -> f64 {
    let value = stable_hash(password, seed) >> 11;
    value as f64 / ((1u64 << 53) as f64)
}

fn stable_hash(bytes: &[u8], seed: u64) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64 ^ seed;
    for &byte in bytes {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    avalanche(hash)
}

fn avalanche(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn write_tokens_meta(cfg: &Config, stats: &Stats) -> io::Result<()> {
    let tokens = match &cfg.tokens {
        Some(path) => path,
        None => return Ok(()),
    };
    let ctx = cfg.token_ctx.as_ref();
    let meta_path = cfg
        .tokens_meta
        .clone()
        .unwrap_or_else(|| replace_suffix(tokens, ".meta.json"));
    let val_name = cfg
        .tokens_val
        .as_ref()
        .filter(|_| stats.token_val > 0)
        .map(|path| basename(path));
    write_meta(
        &meta_path,
        cfg.input_size,
        ctx.map(|c| c.pad).unwrap_or(0),
        ctx.map(|c| c.vocab.len()).unwrap_or(0),
        cfg.val_rate,
        stats.token_train,
        stats.token_val,
        &basename(tokens),
        val_name.as_deref(),
    )
}
