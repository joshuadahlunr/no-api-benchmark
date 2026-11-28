#include "tests.h"

#include <cstring>
#include <stdexcept>

namespace nab::nga {

std::vector<uint32_t> specialize(std::span<const unsigned char> spirv, uint32_t value) {
	std::vector<uint32_t> words(spirv.size() / 4);
	std::memcpy(words.data(), spirv.data(), words.size() * 4);
	constexpr uint32_t kOpDecorate = 71, kOpSpecConstant = 50, kDecorationSpecId = 1;
	// The result id decorated SpecId 0, then the OpSpecConstant defining it
	uint32_t id = 0;
	for(size_t i = 5; i < words.size(); i += words[i] >> 16)
		if((words[i] & 0xffff) == kOpDecorate && words[i + 2] == kDecorationSpecId && words[i + 3] == 0) id = words[i + 1];
	if(!id) throw std::runtime_error("specialize: no SpecId 0 in the module");
	for(size_t i = 5; i < words.size(); i += words[i] >> 16)
		if((words[i] & 0xffff) == kOpSpecConstant && words[i + 2] == id) {
			words[i + 3] = value;
			return words;
		}
	throw std::runtime_error("specialize: SpecId 0 is not an OpSpecConstant");
}

}  // namespace nab::nga
