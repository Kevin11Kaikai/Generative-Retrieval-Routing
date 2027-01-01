"""Run the existing Sentence-T5 and full warm-start RQ-VAE recipe per domain."""
import argparse
import gc
from types import SimpleNamespace
import numpy as np
import torch
from src.common import seed_all
from src.models.beauty_tokenizer import fit
from .io import ROOT, DATA, OUT, CKPT, NAMES, require, load, write, sha, digest

MODEL = "sentence-transformers/sentence-t5-base"
REVISION = "fc5d4628481afbbaaacd7af6bb07cf9d3865f781"


def encode(names):
    from sentence_transformers import SentenceTransformer
    folder = ROOT/"models/sentence-t5-base"
    if not (folder/"model.safetensors").exists():
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL, revision=REVISION, local_dir=str(folder),
                          ignore_patterns=["*.bin", "*.h5", "*.msgpack", "onnx/*", "openvino/*"])
    require(sha(folder/"model.safetensors") == "bb38b5739d7360837bd928e9483f975594cb849ccc22c03e089daf3f336e3adc",
            "Sentence-T5 encoder changed")
    require(sha(folder/"2_Dense/model.safetensors") == "0a6d7cd055587034fc62b37fb66ec1b525b5ff4ce6964c3aef9c4d3388fa7aaf",
            "Sentence-T5 projection changed")
    seed_all()
    encoder = SentenceTransformer(str(folder), device="cuda", local_files_only=True)
    encoder.max_seq_length = 128
    for name in names:
        data = load(DATA/name/"catalog.json")
        features = encoder.encode(data["texts"], batch_size=128, show_progress_bar=False,
                                  convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        require(features.shape == (len(data["asins"]),768) and np.isfinite(features).all(), "Sentence-T5 shape")
        np.testing.assert_allclose(np.linalg.norm(features,axis=1), 1, atol=1e-5)
        np.save(DATA/name/"sentence_t5_features.npy",features)
        print("Encoded", name,features.shape, flush=True)


def run(name, warm=True, seed=2024):
    folder = DATA/name
    variant = "" if warm and seed == 2024 else ("warm" if warm else "cold")+f"_{seed}"
    work = folder/variant
    if variant:
        work.mkdir(exist_ok=True)
        np.save(work/"sentence_t5_features.npy",np.load(folder/"sentence_t5_features.npy"))
    result = OUT/name/variant
    fit(SimpleNamespace(epochs=1000,warmstart=warm), work, CKPT/name/variant, result, result/"rqvae.json", seed=seed)
    ids = np.load(work/"semantic_ids.npy")
    code = np.load(work/"rq_raw_ids.npy")
    require(len(np.unique(ids,axis=0)) == len(ids), "Disambiguation")
    require(np.all(ids[:,:3] == code+[2,258,514]), "SID offset")
    manifest = dict(model=MODEL,revision=REVISION,items=len(ids),seed=seed,warm=warm,
                    max_length=128,embedding=sha(work/"sentence_t5_features.npy"),codes=digest(ids),
                    max_id=int(ids.max()),vocab_size=max(1026,1+int(ids.max())),
                    selection=load(result/"rq_selected.json"))
    write(result/"tokenizer.json",manifest)
    print("Finished",name,manifest,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domains",nargs="+",choices=NAMES)
    parser.add_argument("--skip-encode",action="store_true")
    parser.add_argument("--cold",action="store_true")
    parser.add_argument("--seed",type=int,default=2024)
    args = parser.parse_args()
    if not args.skip_encode:
        encode(args.domains)
    gc.collect()
    torch.cuda.empty_cache()
    for domain in args.domains:
        run(domain, not args.cold, args.seed)
