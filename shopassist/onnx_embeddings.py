"""CPU-only MiniLM for the hosted catalog search."""

from huggingface_hub import hf_hub_download
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from shopassist.rag import EMBEDDER, EMBEDDER_REVISION


class OnnxMiniLM:
    def __init__(self, filename="onnx/model.onnx"):
        self.index_version = f"onnx:{EMBEDDER_REVISION}:{filename}"
        tokenizer_file = hf_hub_download(EMBEDDER, "tokenizer.json", revision=EMBEDDER_REVISION)
        self.tokenizer = Tokenizer.from_file(tokenizer_file)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self.tokenizer.enable_truncation(max_length=256)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        model_file = hf_hub_download(EMBEDDER, filename, revision=EMBEDDER_REVISION)
        self.session = ort.InferenceSession(model_file, sess_options=options, providers=["CPUExecutionProvider"])

    def __call__(self, texts):
        tokens = self.tokenizer.encode_batch(texts)
        mask = np.asarray([item.attention_mask for item in tokens], dtype=np.int64)
        token_embeddings = self.session.run(["last_hidden_state"], {
            "input_ids": np.asarray([item.ids for item in tokens], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.asarray([item.type_ids for item in tokens], dtype=np.int64),
        })[0]
        pooled = (token_embeddings * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True).clip(min=1)
        return (pooled / np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-12)).tolist()
