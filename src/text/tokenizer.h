#pragma once

#include "text/byte_span.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ninfer::text {

struct EncodeOptions {
    bool parse_added_tokens = true;
    std::size_t max_tokens  = std::numeric_limits<std::size_t>::max();
};

struct DecodeOptions {
    bool skip_special_tokens = false;
    std::vector<int> stop_token_ids;
};

struct AddedToken {
    int id = -1;
    std::string content;
    bool single_word = false;
    bool lstrip      = false;
    bool rstrip      = false;
    bool normalized  = false;
    bool special     = false;
};

struct DecodedTokenView {
    std::string_view bytes;
    bool special = false;
};

struct TokenizerResources {
    std::string_view tokenizer_json;
    std::string_view tokenizer_config_json;
    // Preserve added-token encoding while exposing model framing to byte decoders.
    std::span<const std::string_view> visible_added_tokens = {};
};

struct BpeMergeRule {
    int rank   = 0;
    int result = -1;
};

struct BpeMergeEntry {
    std::uint64_t key = 0;
    int rank          = 0;
    int result        = -1;
};

enum class BpeSplit : std::uint8_t { LetterMarkDigit1, LetterDigit3, O200k };

struct BpePipeline {
    bool normalize_nfc = false;
    BpeSplit split     = BpeSplit::LetterMarkDigit1;
    bool ignore_merges = false;
};

struct TokenBytesHash {
    using is_transparent = void;

    std::size_t operator()(std::string_view bytes) const noexcept {
        return std::hash<std::string_view>{}(bytes);
    }
};

using TokenBytesMap = std::unordered_map<std::string, int, TokenBytesHash, std::equal_to<>>;

// Merge table of the BPE encoder, open addressed with linear probing.
//
// Every adjacent symbol pair of every word is looked up here, and the lookup dominates
// Tokenizer::encode, so the table is stored flat: one power-of-two array of 16-byte entries
// instead of a bucket array plus one heap node per rule. A hit reads a single cache line
// rather than following a pointer chase, and the whole structure is smaller than the
// equivalent std::unordered_map even at a load factor below one half.
//
// The invariant that makes an empty slot recognisable is result < 0. Token ids come from
// parse_token_id, which rejects anything negative, so a stored rule always has result >= 0.
class BpeMergeTable {
public:
    // Sizes the table for rule_count rules. Capacity is the smallest power of two above
    // twice that count, so at least half of the slots stay empty and every probe chain ends.
    void reset(std::size_t rule_count) {
        std::size_t capacity = 1;
        while (capacity < rule_count * 2U) { capacity <<= 1U; }
        slots_.assign(capacity, BpeMergeEntry{});
        mask_ = capacity - 1U;
    }

    // Returns false when the key is already present, which is how the loader detects a
    // duplicate pair in model.merges.
    bool insert(std::uint64_t key, BpeMergeRule rule) {
        std::uint64_t index = mix(key) & mask_;
        while (slots_[index].result >= 0) {
            if (slots_[index].key == key) { return false; }
            index = (index + 1U) & mask_;
        }
        slots_[index] = BpeMergeEntry{.key = key, .rank = rule.rank, .result = rule.result};
        return true;
    }

    [[nodiscard]] const BpeMergeEntry* find(std::uint64_t key) const noexcept {
        std::uint64_t index = mix(key) & mask_;
        while (true) {
            const BpeMergeEntry& entry = slots_[index];
            if (entry.result < 0) { return nullptr; }
            if (entry.key == key) { return &entry; }
            index = (index + 1U) & mask_;
        }
    }

private:
    // splitmix64 finalizer. A key is two token ids packed into one word, so its low bits
    // alone would cluster badly across a power-of-two slot count.
    static std::uint64_t mix(std::uint64_t key) noexcept {
        key += 0x9e3779b97f4a7c15ULL;
        key = (key ^ (key >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        key = (key ^ (key >> 27U)) * 0x94d049bb133111ebULL;
        return key ^ (key >> 31U);
    }

    // One empty slot by default, so find() on a default-constructed table terminates.
    std::vector<BpeMergeEntry> slots_ = std::vector<BpeMergeEntry>(1);
    std::uint64_t mask_               = 0;
};

struct TokenBoundaryResult {
    // exact_frontier is present when the byte marker is also a boundary in the complete token
    // stream. stable_frontier retains only a normalization- and pre-tokenization-complete prefix.
    std::optional<std::size_t> exact_frontier;
    std::size_t stable_frontier = 0;
};

struct BoundaryEncodedText {
    std::vector<int> input_ids;
    std::vector<TokenBoundaryResult> boundaries;
};

class Tokenizer {
public:
    explicit Tokenizer(TokenizerResources resources);
    Tokenizer(const Tokenizer& other);
    Tokenizer(Tokenizer&& other) noexcept;
    Tokenizer& operator=(const Tokenizer& other);
    Tokenizer& operator=(Tokenizer&& other) noexcept;

    std::vector<int> encode(std::string_view text, EncodeOptions options = {}) const;
    // Literal spans suppress added-token recognition without splitting normalization/BPE runs.
    // A request whose text extends an earlier one is answered from that encode plus an encode of
    // the tail alone. The seam is a boundary of the cached encode whose surrounding window
    // re-encodes to the cached ids, which is what proves the splice splits the ordinary/added-token
    // sequence without changing it; anything unproven is a full encode. ADR-0010 has the argument.
    BoundaryEncodedText
    encode_with_boundaries(std::string_view text, std::span<const std::size_t> byte_boundaries,
                           EncodeOptions options                         = {},
                           std::span<const text::ByteSpan> literal_spans = {}) const;
    std::string decode(std::span<const int> ids, DecodeOptions options = {}) const;
    [[nodiscard]] DecodedTokenView decoded_token(int id) const;
    [[nodiscard]] std::string_view decode_token_bytes(int id,
                                                      bool skip_special_tokens = false) const;

    [[nodiscard]] std::size_t vocab_size() const noexcept { return decoded_token_bytes_.size(); }

    [[nodiscard]] bool is_special_token(int id) const noexcept;
    [[nodiscard]] bool is_valid_token(int id) const noexcept;
    [[nodiscard]] bool has_exact_token_domain(std::size_t size) const noexcept;

    // How many encodes were answered from the cache instead of the whole text. Counted rather than
    // logged because the runtime layer cannot log, and a splice that silently stopped firing would
    // otherwise be invisible.
    [[nodiscard]] std::size_t encode_cache_splices() const noexcept {
        return encode_cache_splices_.load();
    }

    // A splice that threw and fell back to a full encode. Expected to stay zero; non-zero means the
    // splice is rejecting a case it should handle, which a fallback would otherwise hide.
    [[nodiscard]] std::size_t encode_cache_fallbacks() const noexcept {
        return encode_cache_fallbacks_.load();
    }

private:
    BoundaryEncodedText encode_with_boundaries_uncached(
        std::string_view text, std::span<const std::size_t> byte_boundaries, EncodeOptions options,
        std::span<const text::ByteSpan> literal_spans) const;
    [[nodiscard]] std::optional<BoundaryEncodedText>
    splice_from_cache(std::string_view text, std::span<const std::size_t> byte_boundaries,
                      EncodeOptions options, std::span<const text::ByteSpan> literal_spans) const;
    void remember_encode(std::string_view text, std::span<const std::size_t> byte_boundaries,
                         EncodeOptions options, std::span<const text::ByteSpan> literal_spans,
                         const BoundaryEncodedText& encoded) const;

    // The previous complete encodes, most recent first. One entry would serve a single agent loop;
    // a few survive an interleaved session without making eviction a policy question.
    struct EncodeCacheEntry {
        std::string text;
        EncodeOptions options;
        std::vector<std::size_t> boundaries;
        std::vector<text::ByteSpan> literal_spans;
        std::vector<int> input_ids;
        std::vector<TokenBoundaryResult> results;
    };

    static constexpr std::size_t kEncodeCacheEntries = 4;
    // prepare() runs on httplib worker threads, so a miss on contention is a full encode rather
    // than a correctness question.
    mutable std::shared_mutex encode_cache_mutex_;
    mutable std::vector<EncodeCacheEntry> encode_cache_;
    mutable std::atomic<std::size_t> encode_cache_splices_   = 0;
    mutable std::atomic<std::size_t> encode_cache_fallbacks_ = 0;

    std::vector<std::string> decoded_token_bytes_;
    std::vector<bool> valid_token_ids_;
    std::vector<bool> special_token_ids_;
    BpePipeline pipeline_;
    TokenBytesMap whole_token_ids_;
    BpeMergeTable bpe_merge_rules_;
    std::array<int, 256> byte_token_ids_{};
    std::vector<AddedToken> added_tokens_;
    std::array<std::vector<std::size_t>, 256> added_token_candidates_;
};

} // namespace ninfer::text
