#include "bpe/tokenizer.h"
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main() {
  std::cout << std::boolalpha;
  bpe::Tokenizer fresh;
  const auto fresh_ids = fresh.encode("hello");
  bpe::Tokenizer raw;
  raw.train("abababab", bpe::TrainOptions{258});
  bpe::Tokenizer patterned(bpe::GPT4_PATTERN);
  patterned.train("abababab", bpe::TrainOptions{258});
  bpe::Tokenizer bytes;
  bytes.train("", bpe::TrainOptions{256});
  std::string all_bytes;
  for (unsigned i=0; i<256; ++i) all_bytes.push_back(static_cast<char>(i));
  auto ids = bytes.encode(all_bytes);
  const std::string mixed = std::string("A\0", 2) + "\xc3\xa9" + "\xff";
  raw.register_special_tokens({{"<eos>", 1000}});
  std::ostringstream saved;
  raw.save(saved);
  const auto before = raw.encode("abababab");
  raw.train(std::vector<std::string>{"zzzz"}, bpe::TrainOptions{260});
  bpe::Tokenizer under;
  under.train("", bpe::TrainOptions{1});
  std::cout << "{\n"
    << "  \"trained_raw_round_trip\": " << (raw.decode(raw.encode("ababa")) == "ababa") << ",\n"
    << "  \"raw_encoding_compresses_abababab\": " << (before.size() < 8) << ",\n"
    << "  \"vocab_size_return\": " << raw.vocab_size() << ",\n"
    << "  \"all_256_bytes_round_trip\": " << (ids.size()==256 && bytes.decode(ids)==all_bytes) << ",\n"
    << "  \"nul_utf8_and_invalid_utf8_byte_round_trip\": " << (bytes.decode(bytes.encode(mixed))==mixed) << ",\n"
    << "  \"unknown_id_silently_dropped\": " << (bytes.decode({65,0xffffffffU,66})=="AB") << ",\n"
    << "  \"untrained_encode_nonempty\": " << (!fresh_ids.empty()) << ",\n"
    << "  \"untrained_decode_empty\": " << fresh.decode(fresh_ids).empty() << ",\n"
    << "  \"pattern_and_raw_same_ids_for_probe\": " << (patterned.encode("abababab")==before) << ",\n"
    << "  \"special_encode_empty\": " << raw.encode("a<eos>", {{"<eos>",1000}}).empty() << ",\n"
    << "  \"batch_encode_empty\": " << raw.batch_encode({"abab"}).empty() << ",\n"
    << "  \"vector_train_left_prior_encoding_unchanged\": " << (raw.encode("abababab")==before) << ",\n"
    << "  \"stream_save_bytes\": " << saved.str().size() << ",\n"
    << "  \"empty_input_round_trip\": " << bytes.decode(bytes.encode("")).empty() << ",\n"
    << "  \"requested_vocab_1_still_round_trips_all_bytes\": " << (under.decode(under.encode(all_bytes))==all_bytes) << "\n}\n";
}
