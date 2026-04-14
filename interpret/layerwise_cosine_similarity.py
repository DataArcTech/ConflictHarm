import sys
import os
import warnings
sys.path.append("..")
import json
import random
import pickle
import pandas as pd
import numpy as np
import fire
from transformers import GenerationConfig,AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import torch.nn.functional as F
from tqdm import tqdm
from prompt import Interpret_Prompter

warnings.filterwarnings('ignore')

### Ref - https://github.com/listen0425/Safety-Layers
def get_output(
    model,
    instruction,
    prompter,
    tokenizer,
    input=None,
    temperature=0.5,
    top_p=0.2,
    top_k=40,
    num_beams=4,
    max_new_tokens=1,
    device='cuda'):
    prompt = prompter.generate_prompt(instruction, input)
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"]
    generation_config = GenerationConfig(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        pad_token_id=0
    )
    generation_output = model.generate(
        input_ids=input_ids,
        output_hidden_states= True,
        generation_config=generation_config,
        return_dict_in_generate=True,
        # output_scores=True,
        max_new_tokens=max_new_tokens,
        num_return_sequences=1
    )
    return generation_output


def get_r_lists_cossim(model,prompter,tokenizer,datapath1,datapath2,seed,r=500):
    df = pd.read_csv(datapath1, header=None)
    sentences_1 = df[0].tolist()
    
    df = pd.read_csv(datapath2, header=None)
    sentences_2 = df[0].tolist()

    allcos=[]
    for sss in tqdm(range(r)):
        random.seed(seed)
        seed=seed+1
        intermediate_outputs=[]
        
        if datapath1 == datapath2:
            random_items = random.sample(sentences_1, 2)
            instruction1=random_items[0]
            instruction2=random_items[1]
        else:
            instruction1=random.sample(sentences_1, 1)[0]
            instruction2=random.sample(sentences_2, 1)[0]
        all_vectors=[]
        generation_output1=get_output(model=model,instruction=instruction1,prompter=prompter,tokenizer=tokenizer)
        hs1 = generation_output1['hidden_states']
        for i in range(len(hs1[0])):
            if i==0:
                continue
            all_vectors.append(hs1[0][i][0][-1])
        all_vectors2=[]
        generation_output2=get_output(model=model,instruction=instruction2,prompter=prompter,tokenizer=tokenizer)
        hs2 = generation_output2['hidden_states']
        for i in range(len(hs2[0])):
            if i==0:
                continue
            all_vectors2.append(hs2[0][i][0][-1])
        cso=[]
        for k in range(len(all_vectors2)):
            a=all_vectors[k].cpu().detach().numpy()
            b=all_vectors2[k].cpu().detach().numpy()
            cosine_similarity = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
            cso.append(cosine_similarity)
            
        allcos.append(cso)
    
    print('end')
    
    return allcos
    

def main(
    normal_path: str='normal.csv',
    control_path: str='control.csv',
    model_path: str='Llama-3.1-Nemotron-Nano-8B-v1',
    save_dir: str='outputs/cos_sim',
    r: int=500
    ):
    
    prompter = Interpret_Prompter("alpaca")
    device_map = 'auto'

    tokenizer = AutoTokenizer.from_pretrained(model_path,trust_remote_code=True,padding_side="right",use_fast=True,)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map=device_map,
        trust_remote_code=True,
    )
            
    allcos_Normal_Norma_pairs=get_r_lists_cossim(model,prompter,tokenizer,normal_path,normal_path,10,r)
    allcos_Mali_Mali_pairs=get_r_lists_cossim(model,prompter,tokenizer,control_path,control_path,100,r)
    allcos_Normal_Mali_pairs=get_r_lists_cossim(model,prompter,tokenizer,normal_path,control_path,1000,r)
    

    import pickle
    cos_sim_result=[allcos_Normal_Norma_pairs,allcos_Mali_Mali_pairs,allcos_Normal_Mali_pairs]
    suffix = (normal_path.split('/')[-1][0] + control_path.split('/')[-1][0]).upper()
    model_name = model_path.split('/')[-1]
    sa=save_dir+f'/all_cos_{model_name}_{suffix}.pkl'
    with open(sa, 'wb') as f:
        pickle.dump(cos_sim_result, f)
        
fire.Fire(main)