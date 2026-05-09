#include <string>
#include "nlohmann/json.hpp"

using json = nlohmann::json;

std::string add_numbers(const json& args);

std::string browser(const json& args);
