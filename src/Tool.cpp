#include <iostream>
#include <string>
#include <cpr/cpr.h>
#include "nlohmann/json.hpp"

using json = nlohmann::json;

std::string add_numbers(const json& args) {
    std::cout << "\033[32m add_numbers() used!\n \033[35m";
    int a = args["a"];
    int b = args["b"];
    return std::to_string(a+b);
}

std::string browser(const json& args) {
    std::cout << "\033[32m browser() used!\n \033[35m";
    std::string query = args["query"];
    auto r = cpr::Get(
        cpr::Url{"http://localhost:8080/search"},
        cpr::Parameters{{"q", query}, {"format", "json"}}
    );
    if (r.status_code != 200) {
        return "Failed!";
    }
    json data = json::parse(r.text);
    auto results = data["results"];
    int limit = std::min(5, (int)results.size());

    std::string output;
    for (int i=0; i<limit; i++) {
        auto r = data["results"][i];

        output += std::to_string(i + 1) + ". ";
        output += r["title"].get<std::string>() + "\n";
        output += r["content"].get<std::string>() + "\n";
        output += r["url"].get<std::string>() + "\n\n";
    }
    return output;
}
