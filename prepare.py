"""Prepara un dataset testuale (da pochi KB a molti GB) per il training su GPU.

Cosa fa:
1. Allena un tokenizer Byte-Level BPE (in Rust, velocissimo) su un campione del testo.
2. Legge i file di input in streaming (a blocchi da 4 MB) così usa pochissima RAM.
3. Scrive i token ID come interi `uint16` direttamente su disco in `train.bin` e `val.bin`,
   pronti per essere letti via `np.memmap` durante il training.

Esempio:
    uv run prepare.py --input data.txt --out-dir dataset --vocab-size 512
    uv run prepare.py --input /percorso/cartella_libri --out-dir dataset --vocab-size 8192
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

CHUNK_BYTES = 4 * 1024 * 1024  # 4 MB per blocco di lettura in streaming


def collect_input_files(paths: list[str]) -> list[Path]:
    """Raccoglie tutti i file di testo dai percorsi o cartelle passati in input."""
    files: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            files.extend(sorted(p.rglob("*.txt")))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"Percorso non trovato: {raw}")
    if not files:
        raise ValueError("Nessun file .txt trovato negli input specificati.")
    return files


def iter_text_chunks(files: list[Path], max_bytes: int | None = None):
    """Generatore che legge i file a blocchi (spezzando sui newline) a RAM costante."""
    read_total = 0
    for path in files:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            while True:
                chunk = f.read(CHUNK_BYTES)
                if not chunk:
                    break
                # Completa la riga corrente per non tagliare parole a metà
                rest = f.readline()
                if rest:
                    chunk += rest
                yield chunk
                read_total += len(chunk.encode("utf-8"))
                if max_bytes is not None and read_total >= max_bytes:
                    return


def train_bpe_tokenizer(
    files: list[Path], vocab_size: int, sample_mb: int
) -> Tokenizer:
    """Allena un tokenizer Byte-Level BPE (zero token sconosciuti su qualsiasi UTF-8)."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    max_bytes = sample_mb * 1024 * 1024 if sample_mb > 0 else None
    tokenizer.train_from_iterator(iter_text_chunks(files, max_bytes=max_bytes), trainer=trainer)
    return tokenizer


def encode_parallel(tokenizer: Tokenizer, text: str) -> np.ndarray:
    """Codifica un blocco di testo in parallelo su tutti i core CPU (Rust rayon)."""
    lines = text.splitlines(keepends=True)
    if not lines:
        return np.empty(0, dtype=np.uint16)
    encodings = tokenizer.encode_batch(lines)
    total = sum(len(e.ids) for e in encodings)
    arr = np.empty(total, dtype=np.uint16)
    pos = 0
    for e in encodings:
        n = len(e.ids)
        arr[pos : pos + n] = e.ids
        pos += n
    return arr


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepara dataset binario BPE per Mini-GPT.")
    parser.add_argument(
        "--input",
        nargs="+",
        default=["data.txt"],
        help="Uno o più file .txt oppure cartelle contenenti file .txt",
    )
    parser.add_argument("--out-dir", default="dataset", help="Cartella di output per .bin e tokenizer")
    parser.add_argument("--vocab-size", type=int, default=4096, help="Dimensione vocabolario BPE (max 65535)")
    parser.add_argument(
        "--tokenizer-sample-mb",
        type=int,
        default=64,
        help="MB massimi di testo usati per allenare il tokenizer BPE (0 = tutto)",
    )
    parser.add_argument("--tokenizer", default=None, help="Riutilizza un tokenizer.json già esistente")
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Quota di testo per validation (es. 0.05)")
    args = parser.parse_args()

    if args.vocab_size > 65535:
        raise ValueError("vocab-size deve essere <= 65535 per salvare i token in uint16.")

    files = collect_input_files(args.input)
    total_bytes = sum(os.path.getsize(f) for f in files)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"File trovati: {len(files)} | Dimensione totale: {total_bytes / (1024 * 1024):.2f} MB")

    # 1. Tokenizer BPE
    t0 = time.perf_counter()
    tok_path = out_dir / "tokenizer.json"
    if args.tokenizer:
        tokenizer = Tokenizer.from_file(args.tokenizer)
        tokenizer.save(str(tok_path))
        print(f"Tokenizer caricato da '{args.tokenizer}' (vocab: {tokenizer.get_vocab_size()})")
    else:
        print(f"Training tokenizer BPE (vocab_size={args.vocab_size})...")
        tokenizer = train_bpe_tokenizer(files, args.vocab_size, args.tokenizer_sample_mb)
        tokenizer.save(str(tok_path))
        print(
            f"Tokenizer salvato in '{tok_path}' "
            f"(vocab effettivo: {tokenizer.get_vocab_size()}) in {time.perf_counter() - t0:.1f}s"
        )

    # 2. Codifica in streaming su train.bin e val.bin (uint16)
    t1 = time.perf_counter()
    train_path = out_dir / "train.bin"
    val_path = out_dir / "val.bin"
    eot_id = tokenizer.token_to_id("<|endoftext|>")

    train_tokens = 0
    val_tokens = 0

    if total_bytes <= CHUNK_BYTES:
        # File piccolo: codifica in un colpo e split esatto sui token
        all_ids: list[int] = []
        for idx, path in enumerate(files):
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                all_ids.extend(tokenizer.encode(f.read()).ids)
            if len(files) > 1 and eot_id is not None and idx < len(files) - 1:
                all_ids.append(eot_id)

        arr = np.array(all_ids, dtype=np.uint16)
        val_ratio = max(args.val_ratio, 0.1) if len(arr) < 20_000 else args.val_ratio
        split = int(len(arr) * (1.0 - val_ratio))
        arr[:split].tofile(train_path)
        arr[split:].tofile(val_path)
        train_tokens, val_tokens = split, len(arr) - split
    else:
        # File grande (centinaia di MB / molti GB): streaming puro su disco
        split_byte = int(total_bytes * (1.0 - args.val_ratio))
        bytes_seen = 0
        with open(train_path, "wb") as f_train, open(val_path, "wb") as f_val:
            for file_idx, path in enumerate(files):
                with open(path, "r", encoding="utf-8", errors="replace") as f_in:
                    while True:
                        chunk = f_in.read(CHUNK_BYTES)
                        if not chunk:
                            break
                        rest = f_in.readline()
                        if rest:
                            chunk += rest

                        arr = encode_parallel(tokenizer, chunk)
                        chunk_bytes = len(chunk.encode("utf-8"))

                        if bytes_seen + chunk_bytes <= split_byte:
                            arr.tofile(f_train)
                            train_tokens += len(arr)
                        elif bytes_seen >= split_byte:
                            arr.tofile(f_val)
                            val_tokens += len(arr)
                        else:
                            # Questo blocco attraversa il punto di split: dividiamo i token in proporzione
                            frac = (split_byte - bytes_seen) / max(1, chunk_bytes)
                            cut = int(len(arr) * frac)
                            arr[:cut].tofile(f_train)
                            arr[cut:].tofile(f_val)
                            train_tokens += cut
                            val_tokens += len(arr) - cut

                        bytes_seen += chunk_bytes
                        pct = min(100.0, 100.0 * bytes_seen / total_bytes)
                        print(
                            f"\rCodifica: {pct:5.1f}% | train: {train_tokens:,} tok | val: {val_tokens:,} tok",
                            end="",
                            flush=True,
                        )
                if len(files) > 1 and eot_id is not None and file_idx < len(files) - 1:
                    sep = np.array([eot_id], dtype=np.uint16)
                    if bytes_seen < split_byte:
                        sep.tofile(f_train)
                        train_tokens += 1
                    else:
                        sep.tofile(f_val)
                        val_tokens += 1
        print()

    elapsed = time.perf_counter() - t1
    compression = total_bytes / max(1, train_tokens + val_tokens)
    print("-" * 60)
    print(f"Completato in {elapsed:.1f}s (compressione: {compression:.2f} byte/token)")
    print(f"  train.bin: {train_tokens:,} token ({train_path.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"  val.bin:   {val_tokens:,} token ({val_path.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
