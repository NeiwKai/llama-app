#include "llama.h"
#include "LLM.hpp"
#include <string>
#include <vector>
#include <cstdio>

std::string LLM::generate(const std::string &prompt) {
    std::string response;

    llama_memory_clear(llama_get_memory(this->ctx), true);

    const bool is_first = true;

    // tokenize the prompt
    const int n_prompt_tokens = -llama_tokenize(this->vocab, prompt.c_str(), prompt.size(), NULL, 0, is_first, true);
    std::vector<llama_token> prompt_tokens(n_prompt_tokens);
    if (llama_tokenize(this->vocab, prompt.c_str(), prompt.size(), prompt_tokens.data(), prompt_tokens.size(), is_first, true) < 0) {
        GGML_ABORT("failed to tokenize the prompt\n");
    }

    // prepare a batch for the prompt
    llama_batch batch = llama_batch_get_one(prompt_tokens.data(), prompt_tokens.size());
    llama_token new_token_id;
    while (true) {
        // check if we have enough space in the context to evaluate this batch
        int n_ctx = llama_n_ctx(this->ctx);
        int n_ctx_used = llama_memory_seq_pos_max(llama_get_memory(this->ctx), 0) + 1;
        if (n_ctx_used + batch.n_tokens > n_ctx) {
            printf("\033[0m\n");
            fprintf(stderr, "context size exceeded\n");
            exit(0);
        }

        int ret = llama_decode(this->ctx, batch);
        if (ret != 0) {
            GGML_ABORT("failed to decode, ret = %d\n", ret);
        }

        // sample the next token
        new_token_id = llama_sampler_sample(this->smpl, this->ctx, -1);
        
        // is it an end of generation?
        if (llama_vocab_is_eog(this->vocab, new_token_id)) {
            break;
        }

        // convert the token to a string, print it and add it to the response
        char buf[256];
        int n = llama_token_to_piece(this->vocab, new_token_id, buf, sizeof(buf), 0, true);
        if (n < 0) {
            GGML_ABORT("failed to convert token to piece\n");
        }
        std::string piece(buf, n);
        /*
        printf("%s", piece.c_str());
        fflush(stdout);
        */
        response += piece;

        // Stop Detection
        if (response.find("\nObservation:") != std::string::npos)
            break;
        /*
        if (response.find("\nFinal Answer:") != std::string::npos)
            break;
        */

        if (response.find("\nUser:") != std::string::npos)
            break;

        // prepare the next batch with the sampled token
        batch = llama_batch_get_one(&new_token_id, 1);
    }

    return response;
}

void LLM::free_llama() {
    llama_sampler_free(this->smpl);
    llama_free(this->ctx);
    llama_model_free(this->model);
}
