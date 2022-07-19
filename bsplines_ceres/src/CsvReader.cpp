
#include "bsplines_ceres/CsvReader.h"
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

namespace vio {
bool CsvReader::getNextObservation() {
  std::string tempStr;
  if (!stream_.eof()) {
    getline(stream_, tempStr);
    if (stream_.fail()) {
      return false;
    }
    std::stringstream line_str(tempStr);
    std::cout << "pattern before " << *pattern_ << std::endl;
    line_str >> (*pattern_);
    return true;
  } else {
    return false;
  }
}

CsvReader::CsvReader(const std::string file,
                     std::shared_ptr<LinePattern> pattern, int headerLines)
    : stream_(file.c_str()), pattern_(pattern) {
  if (!stream_.is_open()) {
    std::cerr << "Cannot open file: " << file << "." << std::endl;
  } else {
    for (int i = 0; i < headerLines; ++i) {
      std::string tempStr;
      getline(stream_, tempStr);
    }
  }
  std::cout << "pattern " << *pattern << std::endl;
}

CsvReader::~CsvReader() {}

}  // namespace vio
