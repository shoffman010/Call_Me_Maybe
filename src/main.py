from pydantic import ValidationError
from torchgen.native_function_generation import functional_to_out_signature

from llm_sdk import Small_LLM_Model
from .tokenize import encode_input_func, encode_input_params
from .output import Output
from .trie import TrieNode, insert
from .token_validation import json_object_complete
from .args_json_validator import (
    arg_parser,
    val_functions,
    val_prompt,
    Prompt,
    Function
)


def main() -> None:
    parser = arg_parser()
    args = parser.parse_args()
    output = Output()
    output_path = args.output

    try:
        prompts: list[Prompt] = val_prompt(args.input)
        for i, prompt_ in enumerate(prompts, start=1):
            print(f"prompt {i} = {prompt_.prompt}\n")
    except (ValidationError, OSError, FileNotFoundError) as err:
        parser.error(str(err))

    try:
        functions: list[Function] = val_functions(args.functions_definition)
        for i, function in enumerate(functions, start=1):
            print(
                f"{functions[0].__class__.__name__} {i} \n"
                f"name: {function.name}\ndescription: "
                f"{function.description}\nparameter: {function.parameters}\n"
                f"return: {function.returns}\n"
            )
    except (ValidationError, OSError, FileNotFoundError) as err:
        parser.error(str(err))

    func_name_trie = TrieNode()

    for function in functions:
        insert(func_name_trie, function.name)

    model = Small_LLM_Model()

    for prompt in prompts[:1]:

        # 1. Encode the prompt and available functions
        encoded = encode_input_func(model, functions, prompt)

        # 2. Store the model input token IDs
        input_ids: list[int] = encoded[0].tolist()

        # 3. Track only newly generated tokens
        generated_ids: list[int] = []
        for _ in range(20):
            # 4. Ask the model for next-token logits
            logits = model.get_logits_from_input_ids(input_ids)

            # 5. Select the token with the highest logit
            next_token_id = max(
                range(len(logits)),
                key=lambda i: logits[i],
            )

            # 6. Update the input and generated sequences
            input_ids.append(next_token_id)
            generated_ids.append(next_token_id)

        # 7. Inspect the generated token
        print("Prompt:", prompt.prompt)
        print("Generated token:", repr(model.decode(generated_ids)))

        #print the prompt {"prompt": "prompt.prompt",
        #then print the "name": "function chosen by the LLM",
        #That function is name is taken to print the parameters to the llm to give more context
        #Then we lead the types to the wanted output
        # print(prompt.prompt)
        # encoded = encode_input_func(model, functions, prompt)
        # input_ids: list[int] = encoded[0].tolist()
        # while FUNCTION_NAME_GEN:
        #     if FUNCTION_NAME_VALID:
        #         gen_func = model.decode(input_ids)
        #     logits = model.get_logits_from_input_ids(input_ids)
        #
        #     next_token_id = #using prefix tree to get allowed tokens
        #     #     max(
        #     #     range(len(logits)), key=lambda token: logits[token]
        #     # ))
        #
        #     input_ids.append(next_token_id)
        #
        #
        # #functions.parameters as input to get the specific func params
        # while PARAMETERS_GEN:
        #     logits = model.get_logits_from_input_ids(input_ids)
        #
        #     next_token_id = max(
        #         range(len(logits)), key=lambda token: logits[token]
        #     )
        #
        #     input_ids.append(next_token_id)
        #     generated_ids.append(next_token_id)
        #
        #     generated_text = model.decode(generated_ids)
        #     if json_object_complete(generated_text):
        #         break
        #
        # #output.add_output(prompt.prompt, gen_func, gen_params)
        #
        # print(generated_text)
