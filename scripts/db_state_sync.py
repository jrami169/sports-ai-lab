"""Empaquetado y restauración segura de SQLite + RAG Store para persistencia en GitHub Actions ($0).

Flujo en la nube (sin servidor y sin tarjeta):
- Antes de ejecutar el pipeline diario: `unpack` restaura `sports_ai_lab.db.gz` (y `rag_store.tar.gz`)
  descargados del Release móvil `db-latest` y valida integridad con `PRAGMA quick_check`.
- Al terminar el pipeline diario: `pack` ejecuta `PRAGMA wal_checkpoint(TRUNCATE)`, valida integridad
  y comprime `sports_ai_lab.db` (~12 MB) para subirlo de vuelta al Release `db-latest`.
"""

from __future__ import annotations

import argparse
import gzip
import os
import shutil
import sqlite3
import tarfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "db" / "sports_ai_lab.db"
DEFAULT_RAG_DIR = PROJECT_ROOT / "data" / "rag_store"
DEFAULT_OUT_DIR = PROJECT_ROOT / "output" / "cloud_state"


def _verify_sqlite(db_path: Path) -> dict[str, int]:
    """Ejecuta PRAGMA quick_check y retorna conteos básicos de tablas clave."""
    conn = sqlite3.connect(str(db_path))
    try:
        chk = conn.execute("PRAGMA quick_check").fetchone()
        if not chk or chk[0] != "ok":
            raise RuntimeError(f"SQLite integrity check failed: {chk}")
        counts: dict[str, int] = {}
        existing_tables = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        for tbl in ("events", "predictions", "paper_picks", "eval_metrics", "event_stats"):
            if tbl in existing_tables:
                counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
        return counts
    finally:
        conn.close()


def pack_state(
    db_path: Path = DEFAULT_DB_PATH,
    rag_dir: Path = DEFAULT_RAG_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, str]:
    """Consolida WAL, verifica integridad y genera archivos comprimidos para GitHub Release."""
    if not db_path.exists():
        raise FileNotFoundError(f"No existe la base SQLite en {db_path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot consistente con sqlite3.backup + wal_checkpoint(TRUNCATE) para evitar lecturas parciales
    snap_db = out_dir / f".{db_path.name}.{os.getpid()}.snap.tmp"
    src_conn = sqlite3.connect(str(db_path))
    dst_conn = sqlite3.connect(str(snap_db))
    try:
        chk = src_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if chk and int(chk[0]) != 0:
            raise RuntimeError(f"PRAGMA wal_checkpoint(TRUNCATE) reportó bloqueos activos: {chk}")
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()

    try:
        counts = _verify_sqlite(snap_db)
        db_gz = out_dir / "sports_ai_lab.db.gz"
        tmp_gz = out_dir / f".sports_ai_lab.db.{os.getpid()}.tmp.gz"
        with snap_db.open("rb") as f_in, gzip.open(tmp_gz, "wb", compresslevel=6) as f_out:
            shutil.copyfileobj(f_in, f_out)
        os.replace(tmp_gz, db_gz)
    finally:
        if snap_db.exists():
            snap_db.unlink()

    result = {
        "db_gz": str(db_gz),
        "db_gz_mb": f"{db_gz.stat().st_size / 1e6:.2f}",
        "counts": str(counts),
    }

    # Empaquetar RAG store si contiene archivos
    if rag_dir.exists() and any(p.name != ".gitkeep" for p in rag_dir.iterdir()):
        rag_tar = out_dir / "rag_store.tar.gz"
        tmp_tar = out_dir / f".rag_store.{os.getpid()}.tmp.tar.gz"
        with tarfile.open(tmp_tar, "w:gz") as tar:
            for item in rag_dir.iterdir():
                if item.name != ".gitkeep":
                    tar.add(item, arcname=item.name)
        os.replace(tmp_tar, rag_tar)
        result["rag_tar"] = str(rag_tar)
        result["rag_tar_mb"] = f"{rag_tar.stat().st_size / 1e6:.2f}"

    return result


def unpack_state(
    in_dir: Path = DEFAULT_OUT_DIR,
    db_path: Path = DEFAULT_DB_PATH,
    rag_dir: Path = DEFAULT_RAG_DIR,
) -> dict[str, str]:
    """Descomprime el estado descargado de GitHub Release y verifica integridad SQLite."""
    db_gz = in_dir / "sports_ai_lab.db.gz"
    if not db_gz.exists():
        raise FileNotFoundError(f"No se encontró {db_gz} para restaurar.")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    # Limpiar posibles archivos WAL/SHM huérfanos antes de restaurar
    for suffix in ("-wal", "-shm"):
        side = Path(str(db_path) + suffix)
        if side.exists():
            side.unlink()

    with gzip.open(db_gz, "rb") as f_in, db_path.open("wb") as f_out:
        shutil.copyfileobj(f_in, f_out)

    counts = _verify_sqlite(db_path)
    result = {"db_path": str(db_path), "counts": str(counts)}

    rag_tar = in_dir / "rag_store.tar.gz"
    if rag_tar.exists():
        rag_dir.mkdir(parents=True, exist_ok=True)
        resolved_root = rag_dir.resolve()
        with tarfile.open(rag_tar, "r:gz") as tar:
            # Validar path traversal, symlinks/hardlinks y dispositivos antes de extraer
            for member in tar.getmembers():
                if member.issym() or member.islnk() or member.isdev() or not (member.isfile() or member.isdir()):
                    raise RuntimeError(f"Tipo de entrada tar no permitido: {member.name}")
                if member.name.startswith("/") or ".." in Path(member.name).parts:
                    raise RuntimeError(f"Ruta insegura en tar: {member.name}")
                target_path = (resolved_root / member.name).resolve()
                if not target_path.is_relative_to(resolved_root):
                    raise RuntimeError(f"Escape fuera de rag_dir bloqueado: {member.name}")
            tar.extractall(path=rag_dir, filter="data")
        result["rag_restored"] = "true"

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Empaqueta o restaura SQLite + RAG para GitHub Actions ($0).")
    parser.add_argument("action", choices=["pack", "unpack"])
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--rag-dir", type=Path, default=DEFAULT_RAG_DIR)
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    if args.action == "pack":
        res = pack_state(args.db_path, args.rag_dir, args.state_dir)
        print("=== DB STATE PACKED ===", res)
    else:
        res = unpack_state(args.state_dir, args.db_path, args.rag_dir)
        print("=== DB STATE UNPACKED ===", res)


if __name__ == "__main__":
    main()
