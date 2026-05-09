#include "llama.h"
#include <clocale>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <regex>
#include <unordered_map>
#include <functional>
#include "nlohmann/json.hpp"

using json = nlohmann::json;

#define DEBUG true

#include "LLM.hpp"
#include "Tool.hpp"

std::string read_file_as_string(std::string path);
std::string run_agent(LLM &llm, std::string system_prompt, std::string prompt, int max_steps);

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    std::string model_path = "./llm/gemma-3-4b-it-q4_k_m.gguf";
    if (model_path.empty()) {
        fprintf(stderr, "%s: error: model_path is empty\n", __func__);
        return 1;
    }

    std::string system_prompt = read_file_as_string("../src/SYSTEM.txt");
    if (system_prompt == "1") {
        return 1;
    }

    LLM llm;

    llm.ngl = 99;
    llm.n_ctx = 10000;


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
    int max_steps = 5;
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
        std::string response = run_agent(llm, system_prompt, prompt, max_steps);
        printf("\033[33m");

        std::string answer = response;

        size_t pos = response.rfind("Final Answer:");

        if (pos != std::string::npos) {
            answer = response.substr(
                pos + std::string("Final Answer:").length()
            );

            // trim whitespace
            answer.erase(0, answer.find_first_not_of(" \n\r\t"));
            answer.erase(answer.find_last_not_of(" \n\r\t") + 1);
        }

        std::cout << "\n" << answer << "\n";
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

std::string read_file_as_string(std::string path) {
    std::string result = "";
    std::ifstream file(path);
    if (!file.is_open()) {
        std::cout << "Failed to open file\n";
        result = "1";
        return result;
    }
    std::stringstream buffer;
    buffer << file.rdbuf();

    result = buffer.str();
    return result;
}


std::string run_agent(LLM &llm, std::string system_prompt, std::string prompt, int max_steps) {
    std::string scratchpad(
        system_prompt + 
        "\n\nUser: " + prompt + "\n"
    );
    
    printf("\033[35m");
    for (int i=0; i<max_steps; i++) {
        if (DEBUG) {
            printf("\n--- Step %d ---\n", i+1);
        }
        
        std::string response = llm.generate(scratchpad);
        if (DEBUG) {
            printf("\033[31m");
            std::cout << "\n[RAW RESPONSE]\n";
            std::cout << response << "\n";
            printf("\033[35m");
        }

       
        // Check for final answer
        size_t pos = response.find("Final Answer:");
        if (pos != std::string::npos) {
            std::string result = response.substr(pos + std::string("Final Answer:").length());
            result.erase(0, result.find_first_not_of("\n\r\t"));
            result.erase(result.find_last_not_of("\n\r\t") + 1);
            
            return response;
        }

        // Extract Thought
        std::regex thought_regex(R"(Thought:\s*(.*))");
        std::smatch thought_match;

        std::string thought = "";

        if (std::regex_search(response, thought_match, thought_regex)) {
            thought = thought_match[1];
            if (DEBUG) {std::cout << "Thought: " << thought << "\n";}
        }
        
        // Parse action
        if (response.find("Action:") != std::string::npos &&
            response.find("Action Input:") != std::string::npos
        ) {
            try {
                // Parse tool name
                std::regex action_regex(R"(Action:\s*(\w*))");
                std::smatch action_match;

                if (!std::regex_search(response,action_match, action_regex)) {
                    throw std::runtime_error("No action found!");
                }
                std::string tool_name = action_match[1];
                if (DEBUG) {
                    std::cout << "Action: " << tool_name << "\n";
                }

                // Extract JSON block
                std::regex json_regex(R"(\{[\s\S]*?\})");
                std::smatch json_match;

                if (!std::regex_search(response, json_match, json_regex)) {
                    throw std::runtime_error("No JSON found");
                }
                std::string json_str = json_match[0];
                if (DEBUG) {
                    std::cout << "Action Input: " << json_str << "\n";
                }

                // Parse JSON
                json args = json::parse(json_str);

                // Tool map
                std::unordered_map<
                    std::string,
                    std::function<std::string(const json&)>
                > tool_map = {
                    {"add_numbers", add_numbers},
                    {"browser", browser}
                };

                // Invoke tool
                std::string result = tool_map.at(tool_name)(args);

                if (DEBUG) {
                    std::cout << "\nObservation: " << result << "\n";
                }

                // Update scratchpad
                scratchpad +=
                    "\nThought: " + thought +
                    "\nAction: " + tool_name +
                    "\nAction Input: " + json_str +
                    "\nObservation: " + result + "\n";
            } catch (const std::exception &e) {
                std::cout << "Failed tool execution: " << e.what() << "\n";
                return response;
            }
        }
    }
    return "Max step reaches";
}









