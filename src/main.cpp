// SPDX-License-Identifier: Apache-2.0
#include "bench.hpp"
#include "cuda/backend.hpp"
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <string_view>
#include <unistd.h>

int main(int argc, char** argv) {
    bool json = false;
    for (int i = 1; i < argc; ++i) json |= std::string_view(argv[i]) == "--json";
    try {
        tb::Report report;
        report.options = tb::parse(argc, argv);
        if (report.options.help) {
            std::cout << tb::usage;
            return 0;
        }
        const auto now = std::time(nullptr);
        char ts[32];
        std::strftime(ts, sizeof ts, "%FT%TZ", std::gmtime(&now));
        report.timestamp = ts;
        tb::cuda::Backend{}.run(report);
        if (json) tb::print_json(std::cout, report);
        else tb::print_table(std::cout, report, isatty(STDOUT_FILENO) && !std::getenv("NO_COLOR"));
        return report.failed() ? 1 : 0;
    } catch (const std::exception& e) {
        if (json) tb::print_error(std::cout, e.what());
        else std::cerr << "tensor-bench: " << e.what() << '\n';
        return dynamic_cast<const std::invalid_argument*>(&e) ? 2 : 1;
    }
}
