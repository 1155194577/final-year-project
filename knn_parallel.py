"""Build a pseudo-parallel corpus with kNN-VC: one male speaker cloned into one female voice.

kNN-VC replaces every WavLM frame of the source clip with a weighted average of
the nearest frames from the reference speaker's matching set, so the output keeps
the source sentence but speaks it in the reference voice. Converting every clip
of a male speaker (174) with a female speaker's (84) bank therefore yields
parallel pairs:

    (174 says sentence S,        84's cloned voice says sentence S)

``train_mapping.py`` consumes these pairs and learns a frame-level mapping in
SpeechTokenizer code space that maps 174's own features toward 84.

    .venv/bin/python knn_parallel.py
    .venv/bin/python knn_parallel.py --source-speaker 174 --target-speaker 84 --refs 5
"""

import argparse
import json
import os
from pathlib import Path

import soundfile as sf

from knn_vc_run import DATA, ROOT, load16k, load_models

OUT = ROOT / "data" / "knn_parallel"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-speaker", default="174", help="male speaker to convert")
    parser.add_argument("--target-speaker", default="84", help="female voice to clone into")
    parser.add_argument("--refs", type=int, default=5, help="target clips in the matching set")
    parser.add_argument("--topk", type=int, default=4)
    parser.add_argument("--clips", type=int, default=0, help="source clips to convert (0 = all)")
    parser.add_argument("--data-dir", default=os.environ.get("DATA"),
                        help="dataset root (defaults to $DATA or repo data dir)")
    parser.add_argument("--force", action="store_true", help="re-generate cached wav files")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else DATA
    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))["files"]
    src_all = [e for e in meta if str(e["speaker_id"]) == args.source_speaker]
    refs_all = [e for e in meta if str(e["speaker_id"]) == args.target_speaker]
    if not src_all or not refs_all:
        raise SystemExit(f"speaker {args.source_speaker} or {args.target_speaker} not in metadata")
    src = src_all if args.clips == 0 else src_all[: args.clips]
    refs = refs_all[: args.refs]
    print(f"source  : speaker {args.source_speaker} ({src_all[0]['gender']}), {len(src)} clips")
    print(f"target  : speaker {args.target_speaker} ({refs_all[0]['gender']}), "
          f"{len(refs)} reference clips")

    run_dir = OUT / f"{args.source_speaker}_to_{args.target_speaker}"
    run_dir.mkdir(parents=True, exist_ok=True)

    needs_convert = args.force or any(
        not (run_dir / f"{entry['id']}.wav").exists() for entry in src)
    model = bank = None
    if needs_convert:
        model = load_models(args.device)
        print("building matching set from target speaker ...")
        bank = model.get_matching_set(
            [load16k(data_dir / r["file"]) for r in refs], vad_trigger_level=7)
        print(f"matching set: {tuple(bank.shape)}")

    pairs = []
    for i, entry in enumerate(src):
        out_path = run_dir / f"{entry['id']}.wav"
        if out_path.exists() and not args.force:
            print(f"[{i + 1}/{len(src)}] cached {entry['id']}")
        else:
            query = model.get_features(load16k(data_dir / entry["file"]), vad_trigger_level=7)
            out = model.match(query, bank, topk=args.topk, tgt_loudness_db=-16)
            out = out.cpu().numpy()
            sf.write(out_path, out, 16000)
            print(f"[{i + 1}/{len(src)}] {entry['id']} -> {out_path.name} ({len(out)/16000:.2f}s)")
        pairs.append({
            "id": entry["id"],
            "source_speaker": str(args.source_speaker),
            "target_speaker": str(args.target_speaker),
            "source_file": str((data_dir / entry["file"]).resolve()),
            "converted_file": str(out_path.resolve()),
            "gender": entry["gender"],
            "data_root": str(data_dir.resolve()),
            "text": entry.get("text", ""),
        })

    manifest = run_dir / "pairs.json"
    manifest.write_text(json.dumps(pairs, indent=2), encoding="utf-8")
    print(f"\nwrote {len(pairs)} parallel pairs -> {manifest}")


if __name__ == "__main__":
    main()
