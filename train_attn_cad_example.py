import math
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


# ============================================================
# Configuration
# ============================================================

@dataclass
class Config:
    train_csv: str = "/mnt/data/attn_cad_reconstructed/attn_cad_reconstructed_train.csv"
    val_csv: str = "/mnt/data/attn_cad_reconstructed/attn_cad_reconstructed_validation.csv"
    test_csv: str = "/mnt/data/attn_cad_reconstructed/attn_cad_reconstructed_test.csv"
    batch_size: int = 32
    epochs: int = 8
    learning_rate: float = 3e-4
    weight_decay: float = 1e-5
    max_source_len: int = 96
    max_target_len: int = 80
    d_model: int = 192
    nhead: int = 6
    num_encoder_layers: int = 3
    num_decoder_layers: int = 3
    dim_feedforward: int = 384
    dropout: float = 0.1
    style_dim: int = 64
    cultural_dim: int = 64
    random_seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    save_path: str = "/mnt/data/attn_cad_reconstructed/attn_cad_example_model.pt"


CFG = Config()


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(CFG.random_seed)


# ============================================================
# Data loading and prompt construction
# ============================================================

FEATURE_COLUMNS = [
    "domain",
    "craft_subcategory",
    "craft_type",
    "material_property",
    "stylistic_feature",
    "functional_scenario",
    "core_terminology_1",
    "core_terminology_2",
    "style_label",
    "design_feature_label",
    "source_type",
    "cultural_type",
]

TARGET_COLUMN = "raw_text_fragment"

CATEGORICAL_META_COLUMNS = [
    "domain",
    "craft_subcategory",
    "craft_type",
    "material_property",
    "stylistic_feature",
    "functional_scenario",
    "style_label",
    "source_type",
    "cultural_type",
]



def build_source_text(row: pd.Series) -> str:
    return (
        f"domain={row['domain']} ; "
        f"craft_subcategory={row['craft_subcategory']} ; "
        f"craft_type={row['craft_type']} ; "
        f"material_property={row['material_property']} ; "
        f"stylistic_feature={row['stylistic_feature']} ; "
        f"functional_scenario={row['functional_scenario']} ; "
        f"core_terminology_1={row['core_terminology_1']} ; "
        f"core_terminology_2={row['core_terminology_2']} ; "
        f"style_label={row['style_label']} ; "
        f"design_feature_label={row['design_feature_label']} ; "
        f"source_type={row['source_type']} ; "
        f"cultural_type={row['cultural_type']}"
    )


class CharTokenizer:
    def __init__(self, texts: List[str], min_freq: int = 1):
        self.pad_token = "<pad>"
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        self.unk_token = "<unk>"

        freq: Dict[str, int] = {}
        for text in texts:
            for ch in text:
                freq[ch] = freq.get(ch, 0) + 1

        vocab = [self.pad_token, self.bos_token, self.eos_token, self.unk_token]
        for ch, count in sorted(freq.items(), key=lambda x: (-x[1], x[0])):
            if count >= min_freq and ch not in vocab:
                vocab.append(ch)

        self.stoi = {token: idx for idx, token in enumerate(vocab)}
        self.itos = {idx: token for token, idx in self.stoi.items()}

        self.pad_id = self.stoi[self.pad_token]
        self.bos_id = self.stoi[self.bos_token]
        self.eos_id = self.stoi[self.eos_token]
        self.unk_id = self.stoi[self.unk_token]

    def __len__(self) -> int:
        return len(self.stoi)

    def encode(self, text: str, max_len: int, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        ids = []
        if add_bos:
            ids.append(self.bos_id)
        ids.extend(self.stoi.get(ch, self.unk_id) for ch in text)
        if add_eos:
            ids.append(self.eos_id)
        ids = ids[:max_len]
        if len(ids) < max_len:
            ids.extend([self.pad_id] * (max_len - len(ids)))
        return ids

    def decode(self, ids: List[int]) -> str:
        chars = []
        for idx in ids:
            token = self.itos.get(int(idx), self.unk_token)
            if token in {self.pad_token, self.bos_token}:
                continue
            if token == self.eos_token:
                break
            chars.append(token)
        return "".join(chars)


class LabelEncoder:
    def __init__(self, values: List[str]):
        uniq = sorted(set(str(v) for v in values))
        self.stoi = {v: i for i, v in enumerate(uniq)}
        self.itos = {i: v for v, i in self.stoi.items()}

    def __len__(self) -> int:
        return len(self.stoi)

    def encode(self, value: str) -> int:
        return self.stoi[str(value)]


class AttnCADDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: CharTokenizer,
        meta_encoders: Dict[str, LabelEncoder],
        max_source_len: int,
        max_target_len: int,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.meta_encoders = meta_encoders
        self.max_source_len = max_source_len
        self.max_target_len = max_target_len

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        source_text = build_source_text(row)
        target_text = str(row[TARGET_COLUMN])

        source_ids = self.tokenizer.encode(source_text, self.max_source_len, add_bos=True, add_eos=True)
        target_ids = self.tokenizer.encode(target_text, self.max_target_len, add_bos=True, add_eos=True)

        decoder_input_ids = target_ids[:-1]
        labels = target_ids[1:]

        meta_ids = [self.meta_encoders[col].encode(str(row[col])) for col in CATEGORICAL_META_COLUMNS]

        return {
            "source_ids": torch.tensor(source_ids, dtype=torch.long),
            "decoder_input_ids": torch.tensor(decoder_input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "meta_ids": torch.tensor(meta_ids, dtype=torch.long),
            "sample_id": row["sample_id"],
            "target_text": target_text,
        }


# ============================================================
# Model components
# ============================================================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 512):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class CulturalSemanticAttention(nn.Module):
    """
    Simplified cultural semantic enhancement layer.
    It uses term embeddings from the two core terminology fields and injects
    them into the encoder memory via multi-head attention.
    """

    def __init__(self, d_model: int, cultural_dim: int, nhead: int, dropout: float):
        super().__init__()
        self.term_projector = nn.Linear(cultural_dim, d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, encoder_states: torch.Tensor, term_vectors: torch.Tensor) -> torch.Tensor:
        term_memory = self.term_projector(term_vectors)
        attended, _ = self.attn(query=encoder_states, key=term_memory, value=term_memory)
        return self.norm(encoder_states + self.dropout(attended))


class StyleConstraintModule(nn.Module):
    """
    Simplified multi-scale temporal convolution style module.
    It processes categorical style metadata and produces a conditioning vector.
    """

    def __init__(self, input_dim: int, style_dim: int, d_model: int, dropout: float):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, style_dim, kernel_size=3, padding=1, dilation=1)
        self.conv2 = nn.Conv1d(input_dim, style_dim, kernel_size=3, padding=2, dilation=2)
        self.conv3 = nn.Conv1d(input_dim, style_dim, kernel_size=3, padding=4, dilation=4)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fusion = nn.Linear(style_dim * 3, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, meta_embeddings: torch.Tensor) -> torch.Tensor:
        x = meta_embeddings.transpose(1, 2)
        f1 = self.activation(self.conv1(x)).mean(dim=-1)
        f2 = self.activation(self.conv2(x)).mean(dim=-1)
        f3 = self.activation(self.conv3(x)).mean(dim=-1)
        fused = torch.cat([f1, f2, f3], dim=-1)
        style_vec = self.fusion(self.dropout(fused))
        return self.norm(style_vec)


class TerminologyVerificationLayer(nn.Module):
    """
    A lightweight terminology verification bias layer.
    It encourages the decoder to give slightly higher probability mass to the
    observed cultural terms from the input metadata.
    """

    def __init__(self, vocab_size: int, bias_strength: float = 1.5):
        super().__init__()
        self.vocab_size = vocab_size
        self.bias_strength = bias_strength

    def forward(self, logits: torch.Tensor, term_token_mask: torch.Tensor) -> torch.Tensor:
        return logits + self.bias_strength * term_token_mask.unsqueeze(1)


class AttnCADModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        meta_vocab_sizes: Dict[str, int],
        d_model: int,
        nhead: int,
        num_encoder_layers: int,
        num_decoder_layers: int,
        dim_feedforward: int,
        dropout: float,
        style_dim: int,
        cultural_dim: int,
        pad_id: int,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.d_model = d_model
        self.vocab_size = vocab_size

        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.position_encoding = PositionalEncoding(d_model, dropout=dropout)

        self.meta_embeddings = nn.ModuleDict(
            {
                key: nn.Embedding(size, cultural_dim)
                for key, size in meta_vocab_sizes.items()
            }
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )

        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        self.cultural_attention = CulturalSemanticAttention(
            d_model=d_model,
            cultural_dim=cultural_dim,
            nhead=nhead,
            dropout=dropout,
        )
        self.style_module = StyleConstraintModule(
            input_dim=cultural_dim,
            style_dim=style_dim,
            d_model=d_model,
            dropout=dropout,
        )
        self.output_layer = nn.Linear(d_model, vocab_size)
        self.terminology_verifier = TerminologyVerificationLayer(vocab_size=vocab_size)

    def build_term_token_mask(
        self,
        source_ids: torch.Tensor,
        tokenizer: CharTokenizer,
    ) -> torch.Tensor:
        batch_size = source_ids.size(0)
        mask = torch.zeros(batch_size, tokenizer.__len__(), device=source_ids.device)
        for i in range(batch_size):
            tokens = source_ids[i].tolist()
            for token_id in tokens:
                if token_id not in {tokenizer.pad_id, tokenizer.bos_id, tokenizer.eos_id}:
                    mask[i, token_id] = 1.0
        return mask

    def forward(
        self,
        source_ids: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        meta_ids: torch.Tensor,
        tokenizer: CharTokenizer,
    ) -> torch.Tensor:
        src_padding_mask = source_ids.eq(self.pad_id)
        tgt_padding_mask = decoder_input_ids.eq(self.pad_id)

        src_emb = self.token_embedding(source_ids) * math.sqrt(self.d_model)
        src_emb = self.position_encoding(src_emb)

        memory = self.encoder(src_emb, src_key_padding_mask=src_padding_mask)

        meta_embed_list = []
        for i, key in enumerate(CATEGORICAL_META_COLUMNS):
            meta_embed_list.append(self.meta_embeddings[key](meta_ids[:, i]))
        meta_embeddings = torch.stack(meta_embed_list, dim=1)

        term_vectors = torch.stack(
            [
                self.meta_embeddings["craft_type"](meta_ids[:, CATEGORICAL_META_COLUMNS.index("craft_type")]),
                self.meta_embeddings["style_label"](meta_ids[:, CATEGORICAL_META_COLUMNS.index("style_label")]),
            ],
            dim=1,
        )

        memory = self.cultural_attention(memory, term_vectors)

        style_vector = self.style_module(meta_embeddings)
        memory = memory + style_vector.unsqueeze(1)

        tgt_emb = self.token_embedding(decoder_input_ids) * math.sqrt(self.d_model)
        tgt_emb = self.position_encoding(tgt_emb)

        tgt_len = decoder_input_ids.size(1)
        causal_mask = torch.triu(
            torch.ones(tgt_len, tgt_len, device=decoder_input_ids.device), diagonal=1
        ).bool()

        decoded = self.decoder(
            tgt=tgt_emb,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=src_padding_mask,
        )

        logits = self.output_layer(decoded)
        term_token_mask = self.build_term_token_mask(source_ids, tokenizer)
        logits = self.terminology_verifier(logits, term_token_mask)
        return logits

    @torch.no_grad()
    def generate(
        self,
        source_ids: torch.Tensor,
        meta_ids: torch.Tensor,
        tokenizer: CharTokenizer,
        max_new_tokens: int = 80,
    ) -> torch.Tensor:
        batch_size = source_ids.size(0)
        generated = torch.full(
            (batch_size, 1), tokenizer.bos_id, dtype=torch.long, device=source_ids.device
        )

        for _ in range(max_new_tokens - 1):
            logits = self.forward(source_ids, generated, meta_ids, tokenizer)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
            if torch.all(next_token.squeeze(1) == tokenizer.eos_id):
                break
        return generated


# ============================================================
# Metrics
# ============================================================

def compute_token_accuracy(logits: torch.Tensor, labels: torch.Tensor, pad_id: int) -> float:
    preds = logits.argmax(dim=-1)
    mask = labels.ne(pad_id)
    correct = (preds.eq(labels) & mask).sum().item()
    total = mask.sum().item()
    return correct / max(total, 1)


def lcs_length(a: str, b: str) -> int:
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[-1][-1]


def rouge_l_score(pred: str, ref: str) -> float:
    if not pred or not ref:
        return 0.0
    lcs = lcs_length(pred, ref)
    precision = lcs / len(pred)
    recall = lcs / len(ref)
    if precision + recall == 0:
        return 0.0
    return (2 * precision * recall) / (precision + recall)


def simple_bleu_n(pred: str, ref: str, n: int = 3) -> float:
    if len(pred) < n or len(ref) < n:
        return 0.0
    pred_ngrams = [pred[i : i + n] for i in range(len(pred) - n + 1)]
    ref_ngrams = [ref[i : i + n] for i in range(len(ref) - n + 1)]
    ref_count: Dict[str, int] = {}
    for ng in ref_ngrams:
        ref_count[ng] = ref_count.get(ng, 0) + 1
    match = 0
    used: Dict[str, int] = {}
    for ng in pred_ngrams:
        used[ng] = used.get(ng, 0) + 1
        if used[ng] <= ref_count.get(ng, 0):
            match += 1
    precision = match / max(len(pred_ngrams), 1)
    bp = min(1.0, math.exp(1 - len(ref) / max(len(pred), 1)))
    return bp * precision


def terminology_accuracy(pred: str, row: pd.Series) -> float:
    terms = [str(row["core_terminology_1"]), str(row["core_terminology_2"])]
    present = sum(1 for t in terms if t in pred)
    return present / len(terms)


def style_match(pred: str, row: pd.Series) -> float:
    hits = 0
    candidates = [str(row["style_label"]), str(row["stylistic_feature"]), str(row["craft_type"])]
    for item in candidates:
        if item in pred:
            hits += 1
    return hits / len(candidates)


# ============================================================
# Training and evaluation
# ============================================================

def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    return {
        "source_ids": torch.stack([x["source_ids"] for x in batch]),
        "decoder_input_ids": torch.stack([x["decoder_input_ids"] for x in batch]),
        "labels": torch.stack([x["labels"] for x in batch]),
        "meta_ids": torch.stack([x["meta_ids"] for x in batch]),
        "sample_id": [x["sample_id"] for x in batch],
        "target_text": [x["target_text"] for x in batch],
    }


def run_epoch(
    model: AttnCADModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    tokenizer: CharTokenizer,
    device: str,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_acc = 0.0

    for batch in loader:
        source_ids = batch["source_ids"].to(device)
        decoder_input_ids = batch["decoder_input_ids"].to(device)
        labels = batch["labels"].to(device)
        meta_ids = batch["meta_ids"].to(device)

        optimizer.zero_grad()
        logits = model(source_ids, decoder_input_ids, meta_ids, tokenizer)
        loss = criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        total_acc += compute_token_accuracy(logits, labels, tokenizer.pad_id)

    return total_loss / len(loader), total_acc / len(loader)


@torch.no_grad()
def evaluate_loss(
    model: AttnCADModel,
    loader: DataLoader,
    criterion: nn.Module,
    tokenizer: CharTokenizer,
    device: str,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_acc = 0.0

    for batch in loader:
        source_ids = batch["source_ids"].to(device)
        decoder_input_ids = batch["decoder_input_ids"].to(device)
        labels = batch["labels"].to(device)
        meta_ids = batch["meta_ids"].to(device)

        logits = model(source_ids, decoder_input_ids, meta_ids, tokenizer)
        loss = criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))

        total_loss += loss.item()
        total_acc += compute_token_accuracy(logits, labels, tokenizer.pad_id)

    return total_loss / len(loader), total_acc / len(loader)


@torch.no_grad()
def evaluate_generation(
    model: AttnCADModel,
    loader: DataLoader,
    tokenizer: CharTokenizer,
    df_reference: pd.DataFrame,
    device: str,
    max_examples: int = 5,
) -> Dict[str, float]:
    model.eval()

    sample_index = {row["sample_id"]: row for _, row in df_reference.iterrows()}

    bleu_scores = []
    rouge_scores = []
    term_scores = []
    style_scores = []
    examples = []

    for batch in loader:
        source_ids = batch["source_ids"].to(device)
        meta_ids = batch["meta_ids"].to(device)
        generated_ids = model.generate(source_ids, meta_ids, tokenizer, max_new_tokens=CFG.max_target_len)

        for sid, target, pred_ids in zip(batch["sample_id"], batch["target_text"], generated_ids):
            pred = tokenizer.decode(pred_ids.tolist())
            row = sample_index[sid]
            bleu_scores.append(simple_bleu_n(pred, target, n=3))
            rouge_scores.append(rouge_l_score(pred, target))
            term_scores.append(terminology_accuracy(pred, row))
            style_scores.append(style_match(pred, row))
            if len(examples) < max_examples:
                examples.append((sid, pred, target))

    print("\n===== Generation Examples =====")
    for sid, pred, target in examples:
        print(f"Sample ID: {sid}")
        print(f"Prediction: {pred}")
        print(f"Reference : {target}")
        print("-" * 80)

    return {
        "bleu_3": float(np.mean(bleu_scores)) if bleu_scores else 0.0,
        "rouge_l": float(np.mean(rouge_scores)) if rouge_scores else 0.0,
        "term_accuracy": float(np.mean(term_scores)) if term_scores else 0.0,
        "style_match": float(np.mean(style_scores)) if style_scores else 0.0,
    }


# ============================================================
# Main
# ============================================================

def main() -> None:
    print("Running simplified Attn-CAD training example...")
    print(f"Device: {CFG.device}")

    train_df = pd.read_csv(CFG.train_csv)
    val_df = pd.read_csv(CFG.val_csv)
    test_df = pd.read_csv(CFG.test_csv)

    print(f"Train size: {len(train_df)}")
    print(f"Validation size: {len(val_df)}")
    print(f"Test size: {len(test_df)}")

    all_source_texts = [build_source_text(row) for _, row in pd.concat([train_df, val_df, test_df]).iterrows()]
    all_target_texts = pd.concat([train_df, val_df, test_df])[TARGET_COLUMN].astype(str).tolist()
    tokenizer = CharTokenizer(all_source_texts + all_target_texts, min_freq=1)

    meta_encoders = {
        col: LabelEncoder(pd.concat([train_df, val_df, test_df])[col].astype(str).tolist())
        for col in CATEGORICAL_META_COLUMNS
    }

    train_dataset = AttnCADDataset(train_df, tokenizer, meta_encoders, CFG.max_source_len, CFG.max_target_len)
    val_dataset = AttnCADDataset(val_df, tokenizer, meta_encoders, CFG.max_source_len, CFG.max_target_len)
    test_dataset = AttnCADDataset(test_df, tokenizer, meta_encoders, CFG.max_source_len, CFG.max_target_len)

    train_loader = DataLoader(train_dataset, batch_size=CFG.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=CFG.batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=CFG.batch_size, shuffle=False, collate_fn=collate_fn)

    meta_vocab_sizes = {key: len(enc) for key, enc in meta_encoders.items()}

    model = AttnCADModel(
        vocab_size=len(tokenizer),
        meta_vocab_sizes=meta_vocab_sizes,
        d_model=CFG.d_model,
        nhead=CFG.nhead,
        num_encoder_layers=CFG.num_encoder_layers,
        num_decoder_layers=CFG.num_decoder_layers,
        dim_feedforward=CFG.dim_feedforward,
        dropout=CFG.dropout,
        style_dim=CFG.style_dim,
        cultural_dim=CFG.cultural_dim,
        pad_id=tokenizer.pad_id,
    ).to(CFG.device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CFG.learning_rate,
        weight_decay=CFG.weight_decay,
    )
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)

    best_val_loss = float("inf")

    for epoch in range(1, CFG.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, optimizer, criterion, tokenizer, CFG.device)
        val_loss, val_acc = evaluate_loss(model, val_loader, criterion, tokenizer, CFG.device)

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss: {train_loss:.4f} | Train Token Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Token Acc: {val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": CFG.__dict__,
                    "vocab_size": len(tokenizer),
                    "meta_vocab_sizes": meta_vocab_sizes,
                    "tokenizer_stoi": tokenizer.stoi,
                    "meta_encoders": {k: v.stoi for k, v in meta_encoders.items()},
                },
                CFG.save_path,
            )
            print(f"Saved best model to: {CFG.save_path}")

    checkpoint = torch.load(CFG.save_path, map_location=CFG.device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss, test_acc = evaluate_loss(model, test_loader, criterion, tokenizer, CFG.device)
    test_metrics = evaluate_generation(model, test_loader, tokenizer, test_df, CFG.device)

    print("\n===== Final Test Results =====")
    print(f"Test Loss           : {test_loss:.4f}")
    print(f"Test Token Accuracy : {test_acc:.4f}")
    print(f"BLEU-3              : {test_metrics['bleu_3']:.4f}")
    print(f"ROUGE-L             : {test_metrics['rouge_l']:.4f}")
    print(f"Term Accuracy       : {test_metrics['term_accuracy']:.4f}")
    print(f"Style Match         : {test_metrics['style_match']:.4f}")


if __name__ == "__main__":
    main()
