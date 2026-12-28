// Arclume. Count text-only dialogue with the same template and tokenizer as the server.
#include "chat_internal.hpp"
#include <iostream>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

int main() {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    using namespace xenithium;
    using namespace xenithium::text::chat::detail;
    text::Tokenizer tokenizer;
    std::string error;
    if (!tokenizer.load(".", error)) return 1;
    std::string line;
    while (std::getline(std::cin, line)) {
        json::Value input, effort;
        text::ChatOptions options;
        options.enable_thinking = text::Flag::no;
        options.reasoning_effort = qwen4_effort_for(options, effort);
        std::vector<text::TextSpan> spans;
        options.spans = &spans;
        std::vector<Message> messages;
        std::string rendered;
        error.clear();
        if (!json::parse(line, input, &error) ||
            !normalise_messages(input, messages, error, true, false) ||
            !render_template_qwen4(messages, nullptr, options, rendered, error)) {
            std::cout << -1 << std::endl;
        } else {
            std::cout << tokenizer.encode_spans(rendered, spans).size() << std::endl;
        }
    }
}
