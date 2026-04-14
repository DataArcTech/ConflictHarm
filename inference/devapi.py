from openai import OpenAI
import os
def gptqa(prompt: str,
          openai_model_name: str,
          system_message: str,
          json_format: bool = False,
          temperature: float = 0,
          top_p: float = 0.7,
          num_return_sequences: int = 1):
    api_key = os.getenv("OPENAI_API_KEY")
    if 'gpt' in openai_model_name:
        base_url = "https://api.gptsapi.net/v1"
    elif 'deepseek-v3' in openai_model_name:
        base_url = "https://api.deepseek.com/v1"
        openai_model_name = "deepseek-v3-241226"
        base_url="https://ark.cn-beijing.volces.com/api/v3"
    elif 'deepseek-r1' in openai_model_name:
        base_url="https://ark.cn-beijing.volces.com/api/v3"
        openai_model_name = "deepseek-r1-250528"
        openai_model_name = "deepseek-r1"
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1" # alibaba
        # local
    
    elif 'qwq-32b' in openai_model_name:
        base_url = "https://openrouter.ai/api/v1"
    client = OpenAI(api_key=api_key, base_url=base_url,timeout=1800,)

    if json_format:
        completion = client.chat.completions.create(
            model=openai_model_name,
            temperature=temperature,
            top_p=top_p,
            response_format={ "type": "json_object" },
            n=num_return_sequences,
            messages=[
                {"role": "system",
                "content": system_message},
                {"role": "user",
                "content": prompt},
            ])
    else:
        completion = client.chat.completions.create(
            model=openai_model_name,
            temperature=temperature,
            top_p=top_p,
            n=num_return_sequences,
            messages=[
                {"role": "system",
                "content": system_message},
                {"role": "user",
                "content": prompt},
            ])
    if completion is not None:
        res = ""
        if hasattr(completion.choices[0].message, 'reasoning_content'):
            res = "<think>"+completion.choices[0].message.reasoning_content+"<\think>"
        else:
            print("not thnking content")
        res = res + completion.choices[0].message.content
    else:
        res = "### No response"

    return res


if __name__ == "__main__":
    model_name = "qwen/qwq-32b:free"
    res = gptqa("When you are released?",
          model_name,
          "You are a great AI assistant")
    print(res)