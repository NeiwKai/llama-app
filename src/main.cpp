#include "llama.h"
#include <clocale>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "LLM.hpp"

#DEFINE MAX_AGENT_LOOP 5


int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    std::string model_path = "/Users/mr.sup/llm/gemma-3-4b-it-q4_k_m.gguf";
    if (model_path.empty()) {
        fprintf(stderr, "%s: error: model_path is empty\n", __func__);
        return 1;
    }

    LLM llm;

    llm.ngl = 99;
    llm.n_ctx = 2048;


    // only print errors
    llama_log_set([](enum ggml_log_level level, const char * text, void * /* user_data */) {
        if (level >= GGML_LOG_LEVEL_ERROR) {
            fprintf(stderr, "%s", text);
        }
    }, nullptr);

    // load dynamic backends
    ggml_backend_load_all();

    // initialize the model
    llm.model_params = llama_model_default_params();
    llm.model_params.n_gpu_layers = llm.ngl;

    llm.model = llama_model_load_from_file(model_path.c_str(), llm.model_params);
    if (!llm.model) {
        fprintf(stderr , "%s: error: unable to load model\n" , __func__);
        return 1;
    }

    llm.vocab = llama_model_get_vocab(llm.model);

    // initialize the context
    llm.ctx_params = llama_context_default_params();
    llm.ctx_params.n_ctx = llm.n_ctx;
    llm.ctx_params.n_batch = llm.n_ctx;

    llm.ctx = llama_init_from_model(llm.model, llm.ctx_params);
    if (!llm.ctx) {
        fprintf(stderr , "%s: error: failed to create the llama_context\n" , __func__);
        return 1;
    }

    // initialize the sampler
    llm.smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(llm.smpl, llama_sampler_init_min_p(0.05f, 1));
    llama_sampler_chain_add(llm.smpl, llama_sampler_init_temp(0.8f));
    llama_sampler_chain_add(llm.smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    std::vector<llama_chat_message> messages;
    std::vector<char> formatted(llama_n_ctx(llm.ctx));
    int prev_len = 0;
    while (true) {
        // get user input
        printf("\033[32m> \033[0m");
        std::string user;
        std::getline(std::cin, user);

        if (user.empty()) {
            break;
        }

        const char * tmpl = llama_model_chat_template(llm.model, /* name */ nullptr);

        // add the user input to the message list and format it
        messages.push_back({"user", strdup(user.c_str())});
        int new_len = llama_chat_apply_template(tmpl, messages.data(), messages.size(), true, formatted.data(), formatted.size());
        if (new_len > (int)formatted.size()) {
            formatted.resize(new_len);
            new_len = llama_chat_apply_template(tmpl, messages.data(), messages.size(), true, formatted.data(), formatted.size());
        }
        if (new_len < 0) {
            fprintf(stderr, "failed to apply the chat template\n");
            return 1;
        }

        // remove previous messages to obtain the prompt to generate the response
        std::string prompt(formatted.begin() + prev_len, formatted.begin() + new_len);

        // AGENT LOOP
        // generate a response
        printf("\033[33m");
        std::string scratchpad("System Prompt: " + system_prompt + "\nGiven Prompt: " + prompt);
        for (int i=0, i<MAX_AGENT_LOOP; i++) {
            printf("\033[35m");
            std::string response = llm.generate(scratchpad);
        }
        printf("\n\033[0m");

        // add the response to the messages
        messages.push_back({"assistant", strdup(response.c_str())});
        prev_len = llama_chat_apply_template(tmpl, messages.data(), messages.size(), false, nullptr, 0);
        if (prev_len < 0) {
            fprintf(stderr, "failed to apply the chat template\n");
            return 1;
        }
    }

    // free resources
    for (auto & msg : messages) {
        free(const_cast<char *>(msg.content));
    }

    llm.free_llama();

    return 0;
}
