use std::io::{self, BufRead, Write};
use std::time::{Duration, Instant};

use chaturaji_core::board::{file_of, rank_of, sq, Board, Move};
use chaturaji_core::rules::Rules;
use chaturaji_engine::mcts::{Mcts, MctsConfig};
use chaturaji_engine::nnue_network::NnueNetwork;
use chaturaji_engine::policy::PolicyNet;

fn move_to_uci(mv: Move) -> String {
    let ff = (b'a' + file_of(mv.from)) as char;
    let fr = (b'1' + rank_of(mv.from)) as char;
    let tf = (b'a' + file_of(mv.to)) as char;
    let tr = (b'1' + rank_of(mv.to)) as char;
    format!("{ff}{fr}{tf}{tr}")
}

fn parse_sq(bytes: &[u8]) -> Option<u8> {
    if bytes.len() < 2 {
        return None;
    }
    let f = bytes[0].checked_sub(b'a')?;
    let r = bytes[1].checked_sub(b'1')?;
    if f > 7 || r > 7 {
        return None;
    }
    Some(sq(f, r))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let weights_path = args
        .get(1)
        .map(|s| s.as_str())
        .expect("Usage: chaturaji_engine_worker <weights.json>");

    let json = std::fs::read_to_string(weights_path)
        .expect("Failed to read chaturaji-engine NNUE weights");
    let net: NnueNetwork =
        serde_json::from_str(&json).expect("Failed to parse chaturaji-engine NNUE weights");
    let policy = PolicyNet::default();
    let eval = |b: &Board| net.forward(b);

    let mut board = Board::default();
    let mut mcts = Mcts::new();

    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }

        match parts[0] {
            "NEW" => {
                board = Board::default();
                mcts.reset();
                writeln!(stdout, "OK").unwrap();
                stdout.flush().unwrap();
            }
            "MOVE" => {
                let uci = parts.get(1).copied().unwrap_or("");
                if uci == "resign" {
                    mcts.reset();
                    board = Rules::resign(&board);
                    writeln!(stdout, "OK").unwrap();
                } else {
                    let b = uci.as_bytes();
                    if b.len() >= 4 {
                        if let (Some(from), Some(to)) = (parse_sq(&b[0..2]), parse_sq(&b[2..4])) {
                            let legal = Rules::legal_moves(&board);
                            if let Some(&mv) = legal.iter().find(|m| m.from == from && m.to == to) {
                                mcts.advance(&board, mv);
                                board = Rules::apply_with_effects(&board, mv);
                                writeln!(stdout, "OK").unwrap();
                            } else {
                                writeln!(stdout, "ERR illegal_move {uci}").unwrap();
                            }
                        } else {
                            writeln!(stdout, "ERR bad_sq {uci}").unwrap();
                        }
                    } else {
                        writeln!(stdout, "ERR bad_move {uci}").unwrap();
                    }
                }
                stdout.flush().unwrap();
            }
            "GO" => {
                let time_ms: u64 = parts.get(1).and_then(|s| s.parse().ok()).unwrap_or(150);
                if Rules::is_game_over(&board) {
                    writeln!(stdout, "BEST resign 0 0").unwrap();
                    stdout.flush().unwrap();
                    continue;
                }
                let t0 = Instant::now();
                let budget = Duration::from_millis(time_ms);
                let mut total_iters: u32 = 0;
                let mut last_best: Option<Move> = None;
                let batch_cfg = MctsConfig {
                    iterations: 32,
                    reuse: true,
                    ..MctsConfig::default()
                };
                loop {
                    if let Some(res) = mcts.search(&eval, &policy, &board, &batch_cfg) {
                        last_best = Some(res.best);
                        total_iters += batch_cfg.iterations;
                    } else {
                        break;
                    }
                    if t0.elapsed() >= budget {
                        break;
                    }
                }
                let elapsed_ms = t0.elapsed().as_millis();
                match last_best {
                    Some(mv) => writeln!(
                        stdout,
                        "BEST {} {} {}",
                        move_to_uci(mv),
                        total_iters,
                        elapsed_ms
                    )
                    .unwrap(),
                    None => writeln!(stdout, "BEST resign 0 {}", elapsed_ms).unwrap(),
                }
                stdout.flush().unwrap();
            }
            "QUIT" => break,
            _ => {}
        }
    }
}
