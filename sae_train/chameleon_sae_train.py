import os
import sys
import io
sys.path.append('/root/MLLM-Retrieve')

import torch
from torch.utils.data import Dataset, DataLoader
import argparse
import torch.nn.functional as F 
from accelerate import Accelerator
import accelerate
import numpy as np 
import json 
from tqdm import tqdm
from transformers import ChameleonForConditionalGeneration, ChameleonProcessor
from transformers import AutoProcessor
import pandas as pd
import time
from collections import defaultdict
import torch
from einops import rearrange
from PIL import Image
import glob
import random

from dataset.i2t import Image2TextDataset

from utils.sample import sample_dataset, sample_dataset_one_to_one

from collators.eval_collator_chameleon import EvalDataCollatorChameleon as EvalDataCollator

from overcomplete.sae.topk_sae import TopKSAE
from overcomplete.sae.batchtopk_sae import BatchTopKSAE
from overcomplete.sae.train import train_sae
from overcomplete.metrics import l2, r2_score, l0_eps
from overcomplete.sae.trackers import DeadCodeTracker


def split_multimodal_dataframe(df: pd.DataFrame):
    query_rows = []
    cand_rows = []
    qrels_rows = []

    query_counter = 0
    cand_global_counter = 0

    for _, row in df.iterrows():
        query_id = f"{query_counter}:1"
        query_rows.append({
            "id": query_id,
            "modality": "image",
            "text": None,
            "image": row["image"],
        })

        answers = row["answer"]

        if isinstance(answers, np.ndarray):
            answers = answers.tolist()
        elif not isinstance(answers, (list, tuple)):
            answers = [answers]

        for ans in answers:
            if ans is None or str(ans).strip() == "":
                continue

            cand_id = f"{query_counter}:{cand_global_counter}"
            cand_rows.append({
                "id": cand_id,
                "modality": "text",
                "text": str(ans).strip(),
                "image": None,
            })
            qrels_rows.append({
                "query-id": query_id,
                "Q0": 0,
                "corpus-id": cand_id,
                "score": 1,
            })
            cand_global_counter += 1

        query_counter += 1

    query_df = pd.DataFrame(query_rows)
    cand_df = pd.DataFrame(cand_rows)
    qrels_df = pd.DataFrame(qrels_rows)

    return query_df, cand_df, qrels_df


def sample_query_candidate_1_to_5(query_df, cand_df, qrels_df, seed=42):
    """
    按照1:5的比例采样query和candidate
    """
    random.seed(seed)
    np.random.seed(seed)
    
    unique_queries = query_df['id'].unique().tolist()
    
    query_to_cands = {}
    for query_id in unique_queries:
        related_qrels = qrels_df[qrels_df['query-id'] == query_id]
        cand_ids = related_qrels['corpus-id'].tolist()
        query_to_cands[query_id] = cand_ids
    
    sampled_queries = []
    sampled_candidates = []
    
    for query_id in unique_queries:
        cand_ids = query_to_cands[query_id]
        
        num_to_sample = min(5, len(cand_ids))
        sampled_cand_ids = random.sample(cand_ids, num_to_sample)
        
        sampled_queries.append(query_id)
        sampled_candidates.extend(sampled_cand_ids)
    
    sampled_query_df = query_df[query_df['id'].isin(sampled_queries)].copy()
    sampled_cand_df = cand_df[cand_df['id'].isin(sampled_candidates)].copy()
    
    return sampled_query_df, sampled_cand_df


def collect_hidden_states(model, dataloader, device, mask_ids, attention_key='attention_mask'):
    """
    收集模型的hidden states
    """
    hidden_states_pool = []
    
    for batch in tqdm(dataloader, desc="Collecting hidden states", position=1, leave=False):
        batch = tensors_to_device(batch, device, model.dtype)
        
        with torch.no_grad():
            hidden = model(**batch, output_hidden_states=True).hidden_states[-1]

        data_attention_mask = batch['attention_mask'].bool()
        data_mask = torch.zeros_like(data_attention_mask)

        system_ids = mask_ids[0]
        data_mask[:, :len(system_ids)] = 1

        data_mask = data_mask.bool()
        
        # 提取有效的hidden states
        filtered_hidden = hidden[~data_mask & data_attention_mask]
        filtered_hidden = filtered_hidden.view(1, -1, hidden.shape[-1])
        
        if filtered_hidden.numel() > 0:
            hidden_states_pool.append(filtered_hidden.cpu())
    
    return hidden_states_pool


def tensors_to_device(data, device, dtype=torch.float16):
    for key in data.keys():
        if isinstance(data[key], torch.Tensor):
            if key == 'pixel_values':
                data[key] = data[key].to(device).to(dtype)
            else:
                data[key] = data[key].to(device)
    return data


def process_one_parquet_file(parquet_file, model, processor, tokenizer, device, 
                             system_prompt_ids, user_query_ids, user_cand_ids,
                             llm_batch_size, seed):
    print(f"\n  Loading {os.path.basename(parquet_file)}...")
    
    df = pd.read_parquet(parquet_file)
    query_df, cand_df, qrels_df = split_multimodal_dataframe(df)

    sampled_query_df = query_df
    sampled_cand_df = cand_df
    query_dataset = Image2TextDataset(sampled_query_df, sampled_cand_df, qrels_df, task_num=4, type="query")
    cand_dataset = Image2TextDataset(sampled_query_df, sampled_cand_df, qrels_df, task_num=4, type="corpus")

    query_data_collator = EvalDataCollator(tokenizer=tokenizer, processor=processor)
    cand_data_collator = EvalDataCollator(tokenizer=tokenizer, processor=processor)
    
    query_dataloader = DataLoader(query_dataset, batch_size=llm_batch_size, 
                                num_workers=1, shuffle=False, collate_fn=query_data_collator)
    candidate_dataloader = DataLoader(cand_dataset, batch_size=llm_batch_size, 
                                    num_workers=1, shuffle=False, collate_fn=cand_data_collator)
    

    query_hidden = collect_hidden_states(
        model, query_dataloader, device, 
        (system_prompt_ids, user_query_ids), 
        'attention_mask'
    )

    cand_hidden = collect_hidden_states(
        model, candidate_dataloader, device,
        (system_prompt_ids, user_cand_ids),
        'attention_mask'
    )

    local_pool = query_hidden + cand_hidden
    
    if len(local_pool) == 0:
        return None
    
    local_pool = [h.view(-1, h.shape[-1]) for h in local_pool]

    all_hidden = torch.cat(local_pool, dim=0)  
    indices = torch.randperm(all_hidden.shape[0])
    all_hidden = all_hidden[indices]
    
    return all_hidden


def train_on_pool(sae, optimizer, criterion, pool_hidden, sae_batch_size, device, 
                 dead_tracker, pbar_position=1):
    """
    在一个pool上训练SAE
    """
    num_batches = (pool_hidden.shape[0] + sae_batch_size - 1) // sae_batch_size
    
    pool_loss = 0.0
    pool_error = 0.0
    pool_sparsity = 0.0
    batch_count = 0
    
    pbar = tqdm(range(num_batches), desc="    Training on pool", position=pbar_position, leave=False)
    
    for batch_idx in pbar:
        start_idx = batch_idx * sae_batch_size
        end_idx = min(start_idx + sae_batch_size, pool_hidden.shape[0])
        
        batch_hidden = pool_hidden[start_idx:end_idx].to(device).to(sae.parameters().__next__().dtype)
        
        optimizer.zero_grad()
        pre_codes, codes = sae.encode(batch_hidden)

        codes_abs_sum = codes.abs().sum().item()
        codes_non_zero = (codes != 0).sum().item()

        x_hat = sae.decode(codes)
        loss = criterion(batch_hidden, x_hat, pre_codes, codes, sae.get_dictionary())
        
        dead_tracker.update(codes)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
        optimizer.step()
        
        batch_loss = loss.item()
        batch_error = r2_score(batch_hidden, x_hat).item()
        batch_sparsity = l0_eps(codes, 0).mean().item()

        non_zero_activations = (codes.abs() > 1e-6).sum(dim=-1)
        batch_sparsity = non_zero_activations.float().mean().item() 
        
        pool_loss += batch_loss
        pool_error += batch_error
        pool_sparsity += batch_sparsity
        batch_count += 1
        
        pbar.set_postfix({
            'loss': f'{batch_loss:.4f}',
            'r2': f'{batch_error:.4f}',
            'l0': f'{batch_sparsity:.2f}'
        })
    
    pbar.close()
    
    if batch_count > 0:
        avg_loss = pool_loss / batch_count
        avg_error = pool_error / batch_count
        avg_sparsity = pool_sparsity / batch_count
        return avg_loss, avg_error, avg_sparsity, batch_count
    else:
        return 0.0, 0.0, 0.0, 0


def train(args):
    model = ChameleonForConditionalGeneration.from_pretrained(
        args.model_id,
        # torch_dtype=torch.float16,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.to("cuda" if torch.cuda.is_available() else "cpu")

    processor = ChameleonProcessor.from_pretrained(args.model_id)
    tokenizer = processor.tokenizer

    parquet_pattern = os.path.join(args.data_dir, "val-*.parquet")
    parquet_files = sorted(glob.glob(parquet_pattern))
    
    if not parquet_files:
        raise ValueError(f"No parquet files found matching {parquet_pattern}")
    
    # print(f"Found {len(parquet_files)} parquet files to process")

    accelerator = Accelerator()
    device = accelerator.device
    model.eval()


    sae = TopKSAE(input_shape=args.hidden_dim, nb_concepts=args.d_sae, top_k=50, device=device).to(device)
    optimizer = torch.optim.Adam(sae.parameters(), lr=8e-4, betas=(0.9, 0.999), eps=1e-8)


    SPARSITY_COEFF = 1e-2  
    def criterion(x, x_hat, pre_codes, codes, dictionary):
        reconstruction_loss = (x - x_hat).square().mean()
        sparsity_loss = codes.abs().mean()
        return reconstruction_loss + SPARSITY_COEFF * sparsity_loss

    logs = defaultdict(list)

    system_prompt_ids, user_query_ids = None, None
    _, user_cand_ids = None, None
    user_cand_ids = []
    user_query_ids = []

    for epoch in range(args.n_epochs):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch+1}/{args.n_epochs}")
        print(f"{'='*80}")
        
        epoch_start_time = time.time()
        epoch_loss = 0.0
        epoch_error = 0.0
        epoch_sparsity = 0.0
        epoch_batch_count = 0
        dead_tracker = DeadCodeTracker(args.d_sae, device)

        file_pbar = tqdm(parquet_files, desc=f"Processing parquet files", position=0, leave=False)
        
        for file_idx, parquet_file in enumerate(file_pbar):
            file_pbar.set_description(f"File {file_idx+1}/{len(parquet_files)}")
            
            pool_hidden = process_one_parquet_file(
                parquet_file, model, processor, tokenizer, device,
                system_prompt_ids, user_query_ids, user_cand_ids,
                args.llm_batch_size, seed=42+epoch+file_idx
            )
            
            if pool_hidden is None or pool_hidden.shape[0] == 0:
                print(f"    Warning: Empty pool, skipping...")
                continue
            
            pool_loss, pool_error, pool_sparsity, pool_batch_count = train_on_pool(
                sae, optimizer, criterion, pool_hidden, args.sae_batch_size, 
                device, dead_tracker, pbar_position=1
            )
            
            epoch_loss += pool_loss * pool_batch_count
            epoch_error += pool_error * pool_batch_count
            epoch_sparsity += pool_sparsity * pool_batch_count
            epoch_batch_count += pool_batch_count
            
            dead_ratio = dead_tracker.get_dead_ratio()
            print(f"    Pool trained: Loss={pool_loss:.4f}, R2={pool_error:.4f}, "
                  f"L0={pool_sparsity:.2f}, Dead={dead_ratio*100:.1f}%")
            
            if (file_idx + 1) % 5 == 0:
                cum_avg_loss = epoch_loss / epoch_batch_count if epoch_batch_count > 0 else 0
                cum_avg_error = epoch_error / epoch_batch_count if epoch_batch_count > 0 else 0
                cum_avg_sparsity = epoch_sparsity / epoch_batch_count if epoch_batch_count > 0 else 0
                print(f"\n  [Cumulative Stats after {file_idx+1} files]")
                print(f"    Avg Loss: {cum_avg_loss:.4f}, Avg R2: {cum_avg_error:.4f}, "
                      f"Avg L0: {cum_avg_sparsity:.2f}, Dead: {dead_ratio*100:.1f}%\n")
        
        file_pbar.close()
        
        if epoch_batch_count > 0:
            avg_loss = epoch_loss / epoch_batch_count
            avg_error = epoch_error / epoch_batch_count
            avg_sparsity = epoch_sparsity / epoch_batch_count
            dead_ratio = dead_tracker.get_dead_ratio()
            epoch_duration = time.time() - epoch_start_time

            logs['avg_loss'].append(avg_loss)
            logs['r2'].append(avg_error)
            logs['time_epoch'].append(epoch_duration)
            logs['z_sparsity'].append(avg_sparsity)
            logs['dead_features'].append(dead_ratio)

            print(f"\n{'='*80}")
            print(f"Epoch {epoch+1} Summary:")
            print(f"  Loss: {avg_loss:.4f}")
            print(f"  R2 Score: {avg_error:.4f}")
            print(f"  L0 Sparsity: {avg_sparsity:.2f}")
            print(f"  Dead Features: {dead_ratio*100:.1f}%")
            print(f"  Total Batches: {epoch_batch_count}")
            print(f"  Time: {epoch_duration:.2f} seconds ({epoch_duration/60:.2f} minutes)")
            print(f"{'='*80}")
        
        os.makedirs(args.save_dir, exist_ok=True)
        ckpt_path = os.path.join(args.save_dir, f"sae_chameleon_coco_epoch{epoch+1}.pt")
        print(f"Checkpoint saved at {ckpt_path}")

    final_ckpt_path = os.path.join(args.save_dir, f"sae_chameleon_coco_final.pt")
    torch.save({
        "epoch": args.n_epochs,
        "model_state": sae.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "logs": logs
    }, final_ckpt_path)
    print(f"\nFinal SAE model saved at {final_ckpt_path}")

    return logs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm_batch_size", type=int, default=1)
    parser.add_argument("--sae_batch_size", type=int, default=4096)
    parser.add_argument("--model_id", type=str)
    parser.add_argument("--data_dir", type=str)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--seq_len", type=int, default=200)
    parser.add_argument("--hidden_dim", type=int, default=3584)
    parser.add_argument("--save_dir", type=str, default="/root/autodl-tmp/sae_checkpoints")
    parser.add_argument("--d_sae", type=int, default=32768)
    parser.add_argument("--n_epochs", type=int, default=2)
    args = parser.parse_args()

    train(args)