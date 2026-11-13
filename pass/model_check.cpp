// model_check.cpp - print the C++ model's pick for every shape in a file.
//
// Usage: model-check scripts/shapes.txt
// Each input line: M K N [anything]   ('#' starts a comment)
// Output line:     M K N Mt Nt Kt     (0 0 0 if no candidate passes)
//
// scripts/check_model_port.sh compares this with scripts/model.py --picks.

#include "TileSizeModel.h"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " shapes.txt\n";
    return 2;
  }
  std::ifstream in(argv[1]);
  if (!in) {
    std::cerr << "cannot open " << argv[1] << "\n";
    return 2;
  }
  tilesel::MachineModel m;
  std::string line;
  while (std::getline(in, line)) {
    line = line.substr(0, line.find('#'));
    std::istringstream ss(line);
    long long M, K, N;
    if (!(ss >> M >> K >> N))
      continue;
    auto t = tilesel::selectTile(M, K, N, m);
    std::printf("%lld %lld %lld %lld %lld %lld\n", M, K, N,
                t ? (long long)t->mt : 0LL, t ? (long long)t->nt : 0LL,
                t ? (long long)t->kt : 0LL);
  }
  return 0;
}
