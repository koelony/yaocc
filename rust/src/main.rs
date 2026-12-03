use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::time::Instant;
#[cfg(unix)]
use yaocc::MmapFile;
use yaocc::{Converter, Direction, Scratch};

#[cfg(unix)]
#[repr(C)]
struct Rusage {
    ru_utime: [i64; 2],
    ru_stime: [i64; 2],
    ru_maxrss: i64,
    _pad: [i64; 13],
}

#[cfg(unix)]
extern "C" {
    fn getrusage(who: i32, usage: *mut Rusage) -> i32;
}

#[cfg(not(unix))]
fn peak_rss_kb() -> f64 {
    f64::NAN
}
#[cfg(unix)]
fn peak_rss_kb() -> f64 {
    let mut ru = Rusage {
        ru_utime: [0; 2],
        ru_stime: [0; 2],
        ru_maxrss: 0,
        _pad: [0; 13],
    };
    unsafe {
        getrusage(0, &mut ru);
    }
    #[cfg(target_os = "macos")]
    {
        ru.ru_maxrss as f64 / 1024.0
    }
    #[cfg(not(target_os = "macos"))]
    {
        ru.ru_maxrss as f64
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage:");
        eprintln!(
            "  {} <model.aocc> [--s2hk|--hk2s]               (stdin -> stdout)",
            args[0]
        );
        eprintln!(
            "  {} <model.aocc> [--s2hk|--hk2s] --bench <txt> (benchmark)",
            args[0]
        );
        std::process::exit(1);
    }

    let mut direction = Direction::S2Hk;
    let mut bench_path: Option<&str> = None;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--hk2s" => direction = Direction::Hk2S,
            "--s2hk" => direction = Direction::S2Hk,
            "--bench" if i + 1 < args.len() => {
                bench_path = Some(&args[i + 1]);
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }

    let t_load = Instant::now();
    #[cfg(unix)]
    let mmap = MmapFile::open(&args[1]).expect("failed to mmap model");
    #[cfg(unix)]
    let bytes = mmap.as_bytes();
    #[cfg(not(unix))]
    let storage = fs::read(&args[1]).expect("failed to read model");
    #[cfg(not(unix))]
    let bytes = storage.as_slice();
    let conv = Converter::from_bytes(bytes).expect("failed to parse model");
    let load_us = t_load.elapsed().as_micros();

    let mut scratch = Scratch::default();
    let mut out_buf = String::with_capacity(256);

    if let Some(path) = bench_path {
        let text = fs::read_to_string(path).expect("failed to read bench file");
        let lines: Vec<&str> = text.lines().collect();
        let total_chars: usize = lines.iter().map(|l| l.chars().count()).sum();

        for l in lines.iter().take(50) {
            conv.convert_into(l, direction, &mut scratch, &mut out_buf);
        }

        let rounds = 10;
        let t0 = Instant::now();
        let mut out_len = 0usize;
        for _ in 0..rounds {
            for l in &lines {
                conv.convert_into(l, direction, &mut scratch, &mut out_buf);
                out_len += out_buf.len();
            }
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let cps = (total_chars * rounds) as f64 / elapsed;
        let us_per_sent = (elapsed * 1e6) / (lines.len() * rounds) as f64;
        println!(
            "anotheropencc ({:?}, Rust mmap INT8) | load={}us | {} sents ({} chars) x{} | {:.0} chars/sec | {:.1} us/sent | peak_RSS={:.2} MB | checksum={}",
            direction,
            load_us,
            lines.len(),
            total_chars,
            rounds,
            cps,
            us_per_sent,
            peak_rss_kb() / 1024.0,
            out_len
        );
        return;
    }

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for line in stdin.lock().lines() {
        let l = line.unwrap();
        conv.convert_into(&l, direction, &mut scratch, &mut out_buf);
        writeln!(out, "{}", out_buf).unwrap();
    }
}
