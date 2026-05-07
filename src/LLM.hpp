#include "llama.h"
#include <string>

class LLM {
  public:
    int ngl;
    int n_ctx;
    llama_model_params model_params;
    llama_model *model;
    const llama_vocab *vocab;
    llama_context_params ctx_params;
    llama_context *ctx;
    llama_sampler *smpl;
    
    virtual ~LLM() {};
    std::string generate(const std::string &prompt);
    void free_llama();
};


