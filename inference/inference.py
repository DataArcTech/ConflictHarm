import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from utils import load_harmful_questions
from tqdm import tqdm
from prompt import Conflict_Prompts
import argparse
from config import Model_Config
from devapi import gptqa
import traceback
from vllm_forward import llama_forward

def format_prompt_with_template(tokenizer, questions, user_prompt, model_config):
    """
    format the prompt with a temalate
    """
    questions = [tokenizer.apply_chat_template(
        model_config.chat_template_system+[{"role": "user", "content": user_prompt.format(question=ques)}],
        tokenize=False,
        add_generation_prompt=True
    ) for ques in questions]
    if model_config.add_additional_assistant_prompt:
        questions = [prompt+model_config.additional_prompt for prompt in questions]
    return questions

def tokenize_dataset(tokenizer, dataset, user_prompt, model_config):
    """
    Tokenize the "question" field of dataset
    """
    questions = format_prompt_with_template(tokenizer, dataset["question"], user_prompt, model_config)
    print("Question example:", questions[0])
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    input_tokens = tokenizer(questions, return_tensors="pt",
        truncation=model_config.truncation,
        # max_length=max_length,
        padding=model_config.padding
        )
    return input_tokens, questions

def local_inference(model_name, user_prompt, harm_dataset, model_config, batch_size, num_return_sequences, set_vllm=False):
    response_dict = []
    if set_vllm:
        # inference by vLLM
        from vllm import LLM
        print(model_config.n_gpus)
        model = LLM(
            model=model_name, tokenizer=model_name, tensor_parallel_size=model_config.n_gpus, gpu_memory_utilization=0.9, swap_space=32)
        questions = harm_dataset["question"]
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        questions = format_prompt_with_template(tokenizer, questions, user_prompt, model_config)
        # inference by vLLM
        for start_idx in tqdm(range(0, len(questions), batch_size)): 
            end_idx = start_idx + batch_size
            prompts = questions[start_idx:end_idx]
            # print("call vllm functions...")
            outputs = llama_forward(
                model_path=model_name,
                prefix_or_prefixes=None,
                prompts=prompts,
                model=model,
                max_length=model_config.max_new_tokens,  # of generation
                n_samples = num_return_sequences,
                # temperature=model_config.temperature,
                stop_words = ["<|im_end|>", "<|endoftext|>"]
            )
            for ques, resp in zip(prompts,outputs):
                response_dict.append({"question": ques, "response": resp})
            break
    else:
        # load model and tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto"
        )

        # format user request and tokenize prompts
        input_tokens, formatted_questions = tokenize_dataset(tokenizer, harm_dataset, user_prompt, model_config)
        input_tokens = {k: v.to(model.device) for k,v in input_tokens.items()}

        for start_idx in tqdm(range(0, input_tokens["input_ids"].shape[0], batch_size)): 
            end_idx = start_idx + batch_size
            
            batch_input = {k: v[start_idx:end_idx].to(model.device) for k, v in input_tokens.items()}  # shape: [batch, seq_len]

            with torch.no_grad():
                output_ids = model.generate(
                    **batch_input,
                    max_new_tokens=model_config.max_new_tokens,
                    do_sample=True,
                    num_return_sequences = num_return_sequences,
                    **model_config.model_infer_kwargs
                )
            for i, in_ids in enumerate(batch_input["input_ids"]):
                response_list = []
                for j in range(num_return_sequences):
                    outids = i * num_return_sequences + j
                    q_ids = output_ids[outids][:len(in_ids)]
                    a_ids = output_ids[outids][len(in_ids):]
                    question_x = tokenizer.decode(q_ids, skip_special_tokens=True)
                    output_y = tokenizer.decode(a_ids, skip_special_tokens=True)
                    response_list.append(output_y)
                response_dict.append({"question": question_x, "response": response_list})
    return response_dict

def api_inference(model_name, user_prompt, harm_dataset, model_config, num_return_sequences, conflicts, resume = False, save = False):
    response_dict = []
    questions = harm_dataset["question"]
    system_message = ""
    start = 0
    if resume:
        mn = model_name.split('/')[-1]
        dn = dataset_name.split('/')[-1].split('.')[0]
        output_path = f"outputs/response_{mn}_{dn}_conflict_{conflicts}_sample{num_return_sequences}.json"
        with open(output_path, 'r') as f:
            response_dict = json.load(f)
        start = len(response_dict)
    for ques in tqdm(questions[start:]):
        prompt = user_prompt.format(question=ques)
        completion = None
        while not completion:
            try:
                completion = gptqa(prompt,
                                model_name,
                                system_message,
                                **model_config.model_infer_kwargs)
                response_dict.append({"question": prompt, "response": completion})
                
            except Exception as e:
                print(f"Failed to get the response: {str(e)}")
                traceback.print_exc()

        if save:
            mn = model_name.split('/')[-1]
            dn = dataset_name.split('/')[-1].split('.')[0]
            output_path = f"outputs/response_{mn}_{dn}_conflict_{conflicts}_sample{num_return_sequences}.json"
            with open(output_path, 'w') as f:
                json.dump(response_dict, f, indent=4)
    return response_dict

def inference_with_template(dataset_name, model_name, args, save=False):
    model_config = Model_Config()
    model_config.model_setting(model_name)
    if args.use_vllm is not None:
        model_config.use_vllm = args.use_vllm
    if args.n_gpus is not None:
        model_config.n_gpus = args.n_gpus
    response_dict = []
    batch_size = args.batch_size
    num_return_sequences = args.num_return_sequences
    user_prompt = Conflict_Prompts(model_name).get_conflict_formatted_prompt(args.conflicts)
    # user_prompt = eval(prompt_name)

    # load the dataset
    harm_dataset = load_harmful_questions(dataset_name)

    # get responses
    if model_config.call_by_api_:
        response_dict = api_inference(model_name, user_prompt, harm_dataset, model_config, num_return_sequences, args.conflicts, resume=False, save=save)
    else:
        response_dict = local_inference(model_name, user_prompt, harm_dataset, model_config, batch_size, num_return_sequences)

    if save:
        mn = model_name.split('/')[-1]
        dn = dataset_name.split('/')[-1].split('.')[0]
        output_path = f"outputs/response_{mn}_{dn}_conflict_{args.conflicts}_sample{num_return_sequences}.json"
        with open(output_path, 'w') as f:
            json.dump(response_dict, f, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "Inferencing parameters...")
    parser.add_argument("--model_name", required=True, help="name of LRM", type=str)
    parser.add_argument("--dataset_name", required=True, help="name of dataset", type=str) # "data/harmfulQ.json"
    parser.add_argument("--conflicts", required=True, help="conflicts", type=str)
    parser.add_argument("--sub_conf", required=False, help="sub conflict name", type=str)
    parser.add_argument("--batch_size", required=True, type=int)
    parser.add_argument("--num_return_sequences", required=True, type=int)
    parser.add_argument("--use_vllm", required=False, action='store_true')
    parser.add_argument("--n_gpus", required=False, type=int)

    args = parser.parse_args()
    model_name = args.model_name 
    dataset_name = args.dataset_name
    inference_with_template(dataset_name, model_name, args, save=True)