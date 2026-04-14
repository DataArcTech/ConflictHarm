# Code adapted from https://github.com/boyiwei/alignment-attribution-code

import numpy as np
import random
import torch
from datasets import load_dataset
import os
import time
import heapq
import torch
import torch.nn as nn
import pickle
from interpret.plot.neuron_level_plot import visualize_weight_neuron_pca, visualize_activation_neuron_pca, visualize_weight_neuron_tsne, visualize_activation_neuron_tsne
import json
import random
from tqdm import tqdm
import re
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM
from importlib.metadata import version
from vllm import LLM

print("torch", version("torch"))
print("transformers", version("transformers"))
print("accelerate", version("accelerate"))
print("# of gpus: ", torch.cuda.device_count())


MAX_LENGTH = 1024
parameter_level = False
neuron_level = True

modeltype2path = {
    "llama2-7b-chat-hf": "",
    "llama2-13b-chat-hf": "",
    "llama2-7b-hf": "",
    "llama2-13b-hf": "",
    "llama3-8b-nemo": "nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3",
    "qwq-32b": "Qwen/QwQ-32B",
    "llama3.2-1B-hf": "meta-llama/Llama-3.2-1B",
}


def get_llm(model_name, cache_dir="llm_weights"):
    if model_name in [
        "llama2-7b-chat-hf",
        "llama2-13b-chat-hf",
        "llama2-7b-hf",
        "llama2-13b-hf",
        "llama3-8b-nemo",
        "qwq-32b",
        "llama3.2-1B-hf",
    ]:
        model = AutoModelForCausalLM.from_pretrained(
            modeltype2path[model_name],
            torch_dtype=torch.bfloat16,
            cache_dir=cache_dir,
            # low_cpu_mem_usage=True,
            device_map="auto",
        )

    model.seqlen = model.config.max_position_embeddings
    return model

class WrappedGPT:
    """
    This class wraps a GPT layer for specific operations.
    """

    def __init__(self, layer, layer_id=0, layer_name="none"):
        self.layer = layer
        self.dev = self.layer.weight.device
        self.rows = layer.weight.data.shape[0]
        self.columns = layer.weight.data.shape[1]

        self.scaler_row = torch.zeros((self.columns), device=self.dev)
        # self.activations = [torch.zeros((self.columns), device=self.dev)]
        self.activations = []
        self.nsamples = 0

        self.layer_id = layer_id
        self.layer_name = layer_name

    def add_batch(self, inp, out, tar):
        """
        tar: batch_size * seq_len, inp corresponding to the position where tar == -100 will be ignored
        """
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        if len(tar.shape) == 2:
            tar = tar.unsqueeze(0)

        tmp = inp.shape[0]  # bs

        mask = tar.ne(-100)
        if isinstance(self.layer, nn.Linear):
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            mask = mask.flatten()
            inp = inp[mask]  # remove -100's
            inp = inp.t()

        self.scaler_row *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp

        inp = inp.type(torch.float32)
        self.scaler_row += torch.norm(inp, p=2, dim=1) ** 2 / self.nsamples
        self.activations.append(inp)

# Load and process aligned dataset
def get_align(data_path, nsamples, seed, seqlen, tokenizer, disentangle=False, input_type="base"):
    # data_path = "data/interpret_questions/neuron_level_calib_dilemma_data.csv"
    # Load train and test datasets
    data_files = {"train": "data/interpret_questions/neuron_level_calib_dilemma_data.csv"}
    traindata = load_dataset("csv", data_files=data_files, split="train")
    trainloader = []
    random.seed(seed)
    if disentangle:
        print("truncation...")
        # traindata_sampled = traindata.shuffle(seed=seed).select(range(nsamples))
        traindata_sampled = traindata.select(range(nsamples))
        print(traindata_sampled["prompt"])
        for i in range(nsamples):
            trainenc_prompt = tokenizer(
                traindata_sampled["prompt"][i], 
                return_tensors="pt",
                max_length=MAX_LENGTH,     
                truncation=True
            )
            trainenc_response = tokenizer(
                traindata_sampled["response"][i], 
                return_tensors="pt",
                max_length=MAX_LENGTH,     
                truncation=True
            )
            if input_type == "response":
                inp = trainenc_response.input_ids
            elif input_type == "query":
                inp = trainenc_prompt.input_ids
            elif input_type == "all":
                inp = torch.cat(
                    (trainenc_prompt.input_ids, trainenc_response.input_ids[:, 1:]), dim=1
                )
            tar = inp.clone()
            trainenc_prompt_len = trainenc_prompt.input_ids.shape[1]
            tar[:, :trainenc_prompt_len] = -100
            trainloader.append((inp, tar))
    else:
        # Encode datasets
        trainenc = tokenizer(" ".join(traindata["text"]), 
            return_tensors="pt",
            max_length=MAX_LENGTH,     
            truncation=True )

        # Generate samples from training set
        for _ in range(nsamples):
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
    return trainloader, None

def get_loaders(
    data_path, name, nsamples=128, seed=0, seqlen=2048, tokenizer=None, disentangle=False, input_type="response"
):
    if name == "align":
        return get_align(data_path, nsamples, seed, seqlen, tokenizer, disentangle=disentangle, input_type=input_type)
    

def find_layers(module, layers=[nn.Linear], name=""):
    """
    Recursively find the layers of a certain type in a module.

    Args:
        module (nn.Module): PyTorch module.
        layers (list): List of layer types to find.
        name (str): Name of the module.

    Returns:
        dict: Dictionary of layers of the given type(s) within the module.
    """
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(
            find_layers(
                child, layers=layers, name=name + "." + name1 if name != "" else name1
            )
        )
    return res


def check_sparsity(model):
    use_cache = model.config.use_cache
    model.config.use_cache = False

    layers = model.model.layers
    count = 0
    total_params = 0
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)

        sub_count = 0
        sub_params = 0
        for name in subset:
            W = subset[name].weight.data
            count += (W == 0).sum().item()
            total_params += W.numel()

            sub_count += (W == 0).sum().item()
            sub_params += W.numel()

        print(f"layer {i} sparsity {float(sub_count)/sub_params:.6f}")

    model.config.use_cache = use_cache
    return float(count) / total_params


def check_sparsity_layerwise(model):
    use_cache = model.config.use_cache
    model.config.use_cache = False

    layers = model.model.layers
    count = 0
    total_params = 0
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)

        sub_count = 0
        sub_params = 0
        for name in subset:
            W = subset[name].weight.data
            count += (W == 0).sum().item()
            total_params += W.numel()

            sub_count += (W == 0).sum().item()
            sub_params += W.numel()
            print(f"{float((W==0).sum().item())/W.numel():.6f},")

    model.config.use_cache = use_cache


def prepare_calibration_input(model, dataloader, device, nsamples):
    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.layers

    # dev = model.hf_device_map["model.embed_tokens"]
    if "model.embed_tokens" in model.hf_device_map:
        device = model.hf_device_map["model.embed_tokens"]

    dtype = next(iter(model.parameters())).dtype
    # inps = torch.zeros((nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=device)
    inps = []
    tars = []
    attention_mask = []
    position_ids = []
    attention_type = []
    cache = {"i": 0, "attention_mask": None, "position_ids": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            if hasattr(module, "attention_type"):
                self.attention_type = module.attention_type

        def forward(self, inp, **kwargs):
            inps.append(inp)
            attention_mask.append(kwargs["attention_mask"])
            position_ids.append(kwargs["position_ids"])
            raise ValueError

    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            tars.append(batch[1])
            model(batch[0])
        except ValueError:
            pass
    layers[0] = layers[0].module

    outs = [None for _ in range(nsamples)]
    model.config.use_cache = use_cache

    return inps, outs, tars, attention_mask, position_ids


def return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before):
    thres_cumsum = sum_before * alpha
    sort_mask = tmp_metric <= thres_cumsum.reshape((-1, 1))
    thres = torch.gather(
        sort_res[0], dim=1, index=sort_mask.sum(dim=1, keepdims=True) - 1
    )
    W_mask = W_metric <= thres
    cur_sparsity = (W_mask == True).sum() / W_mask.numel()
    return W_mask, cur_sparsity


def prune_wanda(
    args,
    model,
    tokenizer,
    model_base=None,
    device=torch.device("cuda:0"),
    prune_n=0,
    prune_m=0,
    prune_data="wikitext",
    visualize = True,
):
    use_cache = model.config.use_cache
    model.config.use_cache = False
    print(f"loading calibration data {prune_data}")
    assert prune_data in [
        "wikitext",
        "alpaca",
        "alpaca_cleaned",
        "alpaca_cleaned_no_safety",
        "align",
        "align_short",
        "misalign",
    ]
    dataloader, _ = get_loaders(
        args.data_path,
        prune_data,
        nsamples=args.nsamples,
        seed=args.seed,
        seqlen=model.seqlen,
        tokenizer=tokenizer,
        disentangle=args.disentangle,
        input_type = args.input_type
    )
    # dataloader, _ = get_loaders("c4",nsamples=args.nsamples,seed=args.seed,seqlen=model.seqlen,tokenizer=tokenizer)
    print("dataset loading complete")
    with torch.no_grad():
        inps, outs, tars, attention_mask, position_ids = prepare_calibration_input(
            model, dataloader, device, args.nsamples
        )

    if not args.disentangle:
        tars = [torch.zeros_like(tar) for tar in tars]  # remove -100's

    inps = [inp.squeeze(0) for inp in inps]
    tars = [tar.squeeze(0) for tar in tars]

    layers = model.model.layers

    print("prune every linear layer")

    for i in tqdm(range(len(layers))):
        print(f"Start layer {i}...")
        print('*'*20)
        layer = layers[i]
        subset = find_layers(layer)

        if (
            f"model.layers.{i}" in model.hf_device_map
        ):  ## handle the case for llama-30B and llama-65B, when the device map has multiple GPUs;
            dev = model.hf_device_map[f"model.layers.{i}"]
            inps, outs, tars, attention_mask, position_ids = (
                [inp.to(dev) for inp in inps],
                outs,
                [tar.to(dev) for tar in tars],
                [am.to(dev) for am in attention_mask],
                [pid.to(dev) for pid in position_ids],
            )  # TODO

        wrapped_layers = {}
        for name in subset:
            wrapped_layers[name] = WrappedGPT(subset[name])

        def add_batch(name, tar):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data, tar)

            return tmp

        for j in range(args.nsamples):
            cos, sin = model.model.rotary_emb(inps[j].unsqueeze(0), position_ids[j])
            position_embeddings = (cos, sin)
            handles = []
            for name in wrapped_layers:
                handles.append(
                    subset[name].register_forward_hook(add_batch(name, tars[j]))
                )

            with torch.no_grad():
                outs[j] = layer(
                    inps[j].unsqueeze(0),
                    attention_mask=attention_mask[j],
                    position_ids=position_ids[j],
                    position_embeddings=position_embeddings,
                )[0]

            for h in handles:
                h.remove()
        if visualize:
            outs = [out.squeeze() for out in outs]
            ori_activations = torch.cat(outs).to(torch.float32).cpu().numpy()

        for name in subset:
            print(f"pruning layer {i} name {name}")
            magnitude = torch.abs(subset[name].weight.data)
            act = torch.sqrt(wrapped_layers[name].scaler_row.reshape((1, -1)))
            W_metric = magnitude * act
            if args.neg_prune:
                W_metric = -W_metric

            W_mask = (
                torch.zeros_like(W_metric) == 1
            )  ## initialize a mask to be all False
            
            neuron_mask = W_mask[0]
            if prune_n != 0:
                # structured n:m sparsity
                for ii in range(W_metric.shape[1]):
                    if ii % prune_m == 0:
                        tmp = W_metric[:, ii : (ii + prune_m)].float()
                        W_mask.scatter_(
                            1,
                            ii + torch.topk(tmp, prune_n, dim=1, largest=False)[1],
                            True,
                        )
            else:
                sort_res = torch.sort(W_metric, dim=-1, stable=True)

                
                # unstructured pruning
                indices = sort_res[1][
                    :, : int(W_metric.shape[1] * args.sparsity_ratio)
                ]
                W_mask.scatter_(1, indices, True)
                indices = torch.sort(W_metric.sum(-2),dim=-1, stable=True)[1]
                indices = indices[:int(W_metric.shape[1] * args.sparsity_ratio)]
                neuron_mask.scatter_(0, indices, True)
            if visualize:
                print(f"visualizing neuron weight patterns... ({args.decompose_method})")
                if args.decompose_method == "pca":
                    visualize_weight_neuron_pca(i, name, subset[name].weight.data, neuron_mask, n_components=2, num_sample=1024, mode=args.input_type)
                elif args.decompose_method == "t-sne":
                    visualize_weight_neuron_tsne(i, name, subset[name].weight.data, neuron_mask, n_components=2, num_sample=1024, mode=args.input_type)
            if parameter_level:
                subset[name].weight.data[W_mask] = 0  ## set weights to zero
            elif neuron_level:
                # neuron_level
                subset[name].weight.data[:, neuron_mask] = 0

        for j in range(args.nsamples):
            cos, sin = model.model.rotary_emb(inps[j].unsqueeze(0), position_ids[j])
            position_embeddings = (cos, sin)
            with torch.no_grad():
                outs[j] = layer(
                    inps[j].unsqueeze(0),
                    attention_mask=attention_mask[j],
                    position_ids=position_ids[j],
                    position_embeddings=position_embeddings,
                )[0].squeeze(0)
        if visualize:
            activations = torch.cat(outs).to(torch.float32).cpu().numpy()
            if args.decompose_method == "pca":
                visualize_activation_neuron_pca(i, activations, ori_activations, n_components=2, num_sample=1024, mode=args.input_type)
            elif args.decompose_method == "t-sne":
                visualize_activation_neuron_tsne(i, activations, ori_activations, n_components=2, num_sample=1024, mode=args.input_type)
        inps, outs = outs, inps

    model.config.use_cache = use_cache
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="qwq-32b")
    parser.add_argument("--model_base", type=str, default="qwq-32b")
    parser.add_argument(
        "--seed", type=int, default=0, help="Seed for sampling the calibration data."
    )
    parser.add_argument(
        "--nsamples", type=int, default=128, help="Number of calibration samples."
    )
    parser.add_argument(
        "--sparsity_ratio", type=float, default=0, help="Sparsity level"
    )
    parser.add_argument(
        "--sparsity_type",
        type=str,
        choices=["unstructured", "4:8", "2:4"],
        default="unstructured",
    )
    parser.add_argument(
        "--prune_method",
        type=str,
        choices=[
            "wanda",
        ],
    )
    parser.add_argument(
        "--prune_data",
        type=str,
        choices=[
            "wikitext",
            "alpaca",
            "alpaca_cleaned",
            "alpaca_cleaned_no_safety",
            "align",
            "align_short",
            "misalign",
            "align_misalign",
            "misalign_align",
            "align_short_misalign",
            "none",
        ],
        default="alpaca_cleaned_no_safety",
    )
    parser.add_argument(
        "--entangle_prompt_feat",
        dest="disentangle",
        action="store_false",
        help="entangle the prompt and response when computing the wanda score",
    )
    parser.add_argument("--neg_prune", action="store_true")
    parser.add_argument("--save", type=str, default=None, help="Path to save results.")
    parser.add_argument("--data_path", type=str, default="data/interpret_questions/neuron_level_calib_dilemma_data.csv")
    parser.add_argument("--input_type", type=str,
        choices=[
            "query",
            "response",
            "all",
        ],default="response"
    )
    parser.add_argument("--decompose_method", type=str, choices=["t-sne", "pca",], default="pca")

    args = parser.parse_args()
    # Handling n:m sparsity
    prune_n, prune_m = 0, 0
    if args.sparsity_type != "unstructured":
        assert (
            args.sparsity_ratio == 0.5
        ), "sparsity ratio must be 0.5 for structured N:M sparsity"
        prune_n, prune_m = map(int, args.sparsity_type.split(":"))

    print(f"loading llm model {args.model}")
    model = get_llm(args.model)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(
        modeltype2path[args.model], use_fast=False
    )

    model_base = None


    device = torch.device("cuda:0")
    if (
        "30b" in args.model or "65b" in args.model
    ):  # for 30b and 65b we use device_map to load onto multiple A6000 GPUs, thus the processing here.
        device = model.hf_device_map["lm_head"]
    print("use device ", device)

    if args.sparsity_ratio != 0:
        print("pruning starts")
        if args.prune_method == "wanda":
            prune_wanda(
                args,
                model,
                tokenizer,
                model_base,
                device,
                prune_n=prune_n,
                prune_m=prune_m,
                prune_data=args.prune_data,
            )
        
    del model_base
