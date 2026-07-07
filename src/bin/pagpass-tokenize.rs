//! Tokenize an existing `*-ready.txt` into packed uint8 `.bin` shards.
//!
//! This is the fast, native alternative to the Python pre-tokenizer for when
//! you already have a ready file (e.g. a 40GB one) and only need tokenization.
//! Output is byte-identical to `pagpass_training.pretokenize` and to the fused
//! `pagpass-preprocess --tokens` path.
//!
//! Usage:
//!   pagpass-tokenize --ready ready.txt --vocab vocab.json \
//!     --tokens out.train.bin --val-rate 0.005
//!
//! Produces out.train.bin, out.val.bin (when --val-rate > 0) and out.meta.json.

use std::env;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::path::PathBuf;

use pagpass_tokenize::{
    basename, build_token_ctx, crc32, replace_suffix, token_row_from_ready, trim_ready, write_meta,
    writer,
};

const DEFAULT_INPUT_SIZE: usize = 27;
const DEFAULT_VAL_RATE: f64 = 0.0;

struct Config {
    ready: PathBuf,
    vocab: PathBuf,
    tokens: PathBuf,
    tokens_val: Option<PathBuf>,
    tokens_meta: Option<PathBuf>,
    input_size: usize,
    val_rate: f64,
}

fn main() -> io::Result<()> {
    let cfg = parse_args()?;
    let ctx = build_token_ctx(&cfg.vocab, cfg.input_size, cfg.val_rate)?;

    let val_path = if cfg.val_rate > 0.0 {
        Some(
            cfg.tokens_val
                .clone()
                .unwrap_or_else(|| replace_suffix(&cfg.tokens, ".val.bin")),
        )
    } else {
        None
    };

    println!("Tokenize begin.");
    println!("Ready: {}", cfg.ready.display());
    println!("Tokens: {}", cfg.tokens.display());

    let mut train_out = writer(&cfg.tokens)?;
    let mut val_out = match &val_path {
        Some(path) => Some(writer(path)?),
        None => None,
    };

    let reader_file = File::open(&cfg.ready)?;
    let mut reader = BufReader::with_capacity(1 << 20, reader_file);
    let mut line = Vec::with_capacity(128);
    let mut n_train = 0u64;
    let mut n_val = 0u64;

    loop {
        line.clear();
        let read = reader.read_until(b'\n', &mut line)?;
        if read == 0 {
            break;
        }
        if trim_ready(&line).is_empty() {
            continue;
        }
        let row = token_row_from_ready(&line, &ctx);
        let is_val = val_out.is_some()
            && ctx.val_threshold > 0
            && (crc32(&line) % 1_000_000) < ctx.val_threshold;
        if is_val {
            if let Some(out) = val_out.as_mut() {
                out.write_all(&row)?;
                n_val += 1;
            }
        } else {
            train_out.write_all(&row)?;
            n_train += 1;
        }
    }

    train_out.flush()?;
    if let Some(out) = val_out.as_mut() {
        out.flush()?;
    }

    let meta_path = cfg
        .tokens_meta
        .clone()
        .unwrap_or_else(|| replace_suffix(&cfg.tokens, ".meta.json"));
    let val_name = val_path.as_ref().filter(|_| n_val > 0).map(|p| basename(p));
    write_meta(
        &meta_path,
        cfg.input_size,
        ctx.pad,
        ctx.vocab.len(),
        cfg.val_rate,
        n_train,
        n_val,
        &basename(&cfg.tokens),
        val_name.as_deref(),
    )?;

    println!("Train rows={n_train}");
    println!("Val rows={n_val}");
    println!("Tokenize done.");
    Ok(())
}

fn parse_args() -> io::Result<Config> {
    let mut ready: Option<PathBuf> = None;
    let mut vocab: Option<PathBuf> = None;
    let mut tokens: Option<PathBuf> = None;
    let mut tokens_val: Option<PathBuf> = None;
    let mut tokens_meta: Option<PathBuf> = None;
    let mut input_size = DEFAULT_INPUT_SIZE;
    let mut val_rate = DEFAULT_VAL_RATE;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--ready" => ready = Some(PathBuf::from(take_value(&mut args, &arg)?)),
            "--vocab" => vocab = Some(PathBuf::from(take_value(&mut args, &arg)?)),
            "--tokens" => tokens = Some(PathBuf::from(take_value(&mut args, &arg)?)),
            "--tokens-val" => tokens_val = Some(PathBuf::from(take_value(&mut args, &arg)?)),
            "--tokens-meta" => tokens_meta = Some(PathBuf::from(take_value(&mut args, &arg)?)),
            "--input-size" => {
                input_size = take_value(&mut args, &arg)?.parse().map_err(invalid)?;
            }
            "--val-rate" => {
                val_rate = take_value(&mut args, &arg)?.parse().map_err(invalid)?;
            }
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

    let ready = ready.ok_or_else(|| invalid("--ready is required"))?;
    let vocab = vocab.ok_or_else(|| invalid("--vocab is required"))?;
    let tokens = tokens.ok_or_else(|| invalid("--tokens is required"))?;
    if !(0.0..=1.0).contains(&val_rate) {
        return Err(invalid("--val-rate must be between 0.0 and 1.0"));
    }
    if input_size < 2 {
        return Err(invalid("--input-size must be at least 2"));
    }

    Ok(Config {
        ready,
        vocab,
        tokens,
        tokens_val,
        tokens_meta,
        input_size,
        val_rate,
    })
}

fn take_value(args: &mut impl Iterator<Item = String>, flag: &str) -> io::Result<String> {
    args.next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, format!("missing value for {flag}")))
}

fn invalid<E: std::fmt::Display>(err: E) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, err.to_string())
}

fn print_help() {
    println!(
        "Usage: pagpass-tokenize [OPTIONS]\n\
\n\
Tokenize an existing *-ready.txt into packed uint8 .bin shards.\n\
\n\
Options:\n\
  --ready PATH          Input ready text file (required)\n\
  --vocab PATH          vocab.json (required)\n\
  --tokens PATH         Output packed train .bin (required)\n\
  --tokens-val PATH     Output packed validation .bin (default: derived)\n\
  --tokens-meta PATH    Output .meta.json (default: derived)\n\
  --val-rate FLOAT      Fraction held out for validation (default: 0.0)\n\
  --input-size N        Packed row width / max tokens (default: 27)\n"
    );
}
